from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .content import chunk_pages, pdf_pages
from .model import MIN_EVIDENCE_SIMILARITY, GeneratedAnswer, ModelUnavailable, Ollama, vector_literal
from .store import Hit, Store

Collection = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]
Mode = Literal["keyword", "vector", "hybrid"]
WEB = Path(__file__).with_name("web")


@dataclass(frozen=True)
class Settings:
    database: str
    ollama_url: str
    embedding_model: str
    chat_model: str
    answer_strategy: str = "verified"
    min_evidence_similarity: float = MIN_EVIDENCE_SIMILARITY

    def __post_init__(self):
        if self.answer_strategy not in {"ranked", "verified", "chat", "shortlist", "fallback"}:
            raise ValueError("DOCQA_ANSWER_STRATEGY must be ranked, verified, chat, shortlist, or fallback")
        if not -1 <= self.min_evidence_similarity <= 1:
            raise ValueError("DOCQA_MIN_EVIDENCE_SIMILARITY must be between -1 and 1")

    @classmethod
    def from_environment(cls):
        return cls(
            os.getenv("DOCQA_DATABASE_URL", "postgresql://docqa:docqa-demo@localhost:5432/docqa"),
            os.getenv("DOCQA_OLLAMA_URL", "http://localhost:11434"),
            os.getenv("DOCQA_EMBEDDING_MODEL", "all-minilm:22m"),
            os.getenv("DOCQA_CHAT_MODEL", "qwen2.5:3b"),
            os.getenv("DOCQA_ANSWER_STRATEGY", "verified"),
            float(os.getenv("DOCQA_MIN_EVIDENCE_SIMILARITY", str(MIN_EVIDENCE_SIMILARITY))),
        )


class Document(BaseModel):
    collection: Collection = "demo"
    title: Title
    text: Annotated[str, Field(min_length=1, max_length=100_000)]


class Search(BaseModel):
    collection: Collection = "demo"
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    mode: Mode = "hybrid"
    k: Annotated[int, Field(ge=1, le=10)] = 5
    document_id: UUID | None = None


def cited_answer(proposal: GeneratedAnswer | None, hits: list[Hit]) -> dict:
    if not proposal or not proposal.claims:
        return {"abstained": True, "answer": "", "claims": []}
    claims = []
    for claim in proposal.claims:
        position = claim.source - 1
        if not 0 <= position < len(hits):
            return {"abstained": True, "answer": "", "claims": []}
        hit = hits[position]
        quote = " ".join(claim.quote.split())
        if len(quote) < 8 or quote not in " ".join(hit.body.split()) or not claim.statement.strip():
            return {"abstained": True, "answer": "", "claims": []}
        claims.append({
            "statement": claim.statement.strip(),
            "citation": {
                "source": claim.source, "title": hit.title, "page": hit.page,
                "chunk_id": hit.id, "quote": quote,
            },
        })
    return {
        "abstained": False,
        "answer": " ".join(f"{c['statement']} [{c['citation']['source']}]" for c in claims),
        "claims": claims,
    }


def create_app(settings: Settings | None = None, model: Ollama | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()
    store = Store(settings.database)
    model = model or Ollama(settings.ollama_url, settings.embedding_model, settings.chat_model)

    @asynccontextmanager
    async def lifespan(_):
        await run_in_threadpool(store.initialize)
        yield

    api = FastAPI(title="Document Q&A with Citations", version="0.7.0", lifespan=lifespan)
    api.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @api.get("/", include_in_schema=False)
    def workspace():
        return FileResponse(WEB / "index.html")

    @api.exception_handler(ModelUnavailable)
    async def model_unavailable(_, error):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @api.get("/health")
    def health():
        return {"status": "ready", "embedding_model": settings.embedding_model,
                "chat_model": settings.chat_model, "answer_strategy": settings.answer_strategy,
                "min_evidence_similarity": settings.min_evidence_similarity if settings.answer_strategy != "chat" else None}

    def index(collection, title, pages):
        passages = chunk_pages(pages)
        if not passages:
            raise HTTPException(422, "No extractable text. Scanned PDFs need OCR before upload.")
        fingerprint = hashlib.sha256(json.dumps(pages, ensure_ascii=False).encode()).hexdigest()
        vectors = []
        for start in range(0, len(passages), 24):
            vectors.extend(model.embed([passage.body for passage in passages[start:start + 24]]))
        identifier, created = store.ingest(collection, title, fingerprint, settings.embedding_model, passages, vectors)
        return {"document_id": identifier, "created": created, "chunks": len(passages)}

    @api.post("/documents")
    def ingest(document: Document):
        return index(document.collection, document.title, [document.text])

    @api.get("/documents")
    def documents(collection: Collection = "demo"):
        return {"documents": store.list_documents(collection, settings.embedding_model)}

    @api.delete("/documents/{document_id:uuid}", status_code=204, response_class=Response,
                responses={404: {"description": "Document not found in this collection"}})
    def delete_document(document_id: UUID, collection: Collection = "demo"):
        if not store.delete_document(collection, settings.embedding_model, document_id):
            raise HTTPException(404, "Document not found")
        return Response(status_code=204)

    @api.get("/passages/{chunk_id}")
    def passage(chunk_id: int, collection: Collection = "demo"):
        if not 1 <= chunk_id <= 2**63 - 1:
            raise HTTPException(404, "Passage not found")
        result = store.passage(collection, settings.embedding_model, chunk_id)
        if result is None:
            raise HTTPException(404, "Passage not found")
        return result

    @api.post("/documents/pdf", openapi_extra={"requestBody": {
        "required": True, "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}},
    }})
    async def ingest_pdf(request: Request, title: Annotated[Title, Query()], collection: Collection = "demo"):
        if request.headers.get("content-type", "").split(";")[0].lower() != "application/pdf":
            raise HTTPException(415, "Expected application/pdf")
        body = bytearray()
        async for piece in request.stream():
            body.extend(piece)
            if len(body) > 5 * 1024 * 1024:
                raise HTTPException(413, "PDF exceeds the 5 MiB upload limit")
        try:
            pages = await run_in_threadpool(pdf_pages, bytes(body))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return await run_in_threadpool(index, collection, title, pages)

    def retrieve(request: Search):
        query = None if request.mode == "keyword" else model.embeddings([request.question])[0]
        embedding = None if query is None else vector_literal(query)
        hits = store.search(request.collection, settings.embedding_model, request.question,
                            embedding, request.mode, request.k, document_id=request.document_id)
        return hits, query

    @api.post("/search")
    def search(request: Search):
        hits, _ = retrieve(request)
        return {"mode": request.mode, "results": [asdict(hit) for hit in hits]}

    @api.post("/ask")
    def ask(request: Search):
        hits, query = retrieve(request)
        passages = [hit.body for hit in hits]
        similarity = None
        if settings.answer_strategy in {"shortlist", "fallback"}:
            proposal, similarity = model.answer_from_shortlist(
                request.question, passages, settings.min_evidence_similarity, query,
                verify_first=settings.answer_strategy == "fallback",
            )
        elif settings.answer_strategy in {"ranked", "verified"}:
            proposal, similarity = model.rank_evidence(
                request.question, passages, settings.min_evidence_similarity, query,
            )
            if settings.answer_strategy == "verified" and proposal and proposal.claims:
                proposal = model.verify_evidence(request.question, proposal)
        else:
            proposal = model.generate(request.question, passages) if passages else None
        return {"mode": request.mode, "evidence_similarity": similarity, **cited_answer(proposal, hits)}

    return api


app = create_app()
