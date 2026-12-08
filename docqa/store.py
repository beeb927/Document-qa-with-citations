from dataclasses import dataclass, replace
from pathlib import Path
import re
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row

from .content import Passage


@dataclass(frozen=True)
class Hit:
    id: int
    title: str
    page: int
    start_offset: int
    body: str
    score: float


class Store:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def initialize(self):
        schema = Path(__file__).with_name("schema.sql").read_text()
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            db.execute(schema)

    def ingest(self, collection: str, title: str, fingerprint: str, model: str,
               chunks: list[Passage], vectors: list[str]) -> tuple[str, bool]:
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            identity = (collection, title, fingerprint, model)
            while True:
                inserted = db.execute("""
                    INSERT INTO documents(id, collection, title, fingerprint, embedding_model)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (collection, title, fingerprint, embedding_model) DO NOTHING
                    RETURNING id
                    """, (uuid4(), *identity)).fetchone()
                if inserted:
                    break
                existing = db.execute("""
                    SELECT id FROM documents
                    WHERE collection = %s AND title = %s AND fingerprint = %s AND embedding_model = %s
                    FOR KEY SHARE
                    """, identity).fetchone()
                if existing:
                    return str(existing[0]), False
                # Removal can commit between the conflicting insert and the lookup.
            key = inserted[0]
            with db.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO chunks(document_id, page, start_offset, body, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """, [(key, p.page, p.start, p.body, v) for p, v in zip(chunks, vectors, strict=True)])
            return str(key), True

    def list_documents(self, collection: str, model: str) -> list[dict]:
        with psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row) as db:
            return list(db.execute("""
                SELECT d.id AS document_id, d.title, count(c.id) AS chunks
                FROM documents d JOIN chunks c ON c.document_id = d.id
                WHERE d.collection = %s AND d.embedding_model = %s
                GROUP BY d.id ORDER BY lower(d.title), d.id
                """, (collection, model)))

    def delete_document(self, collection: str, model: str, document_id: UUID) -> bool:
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            result = db.execute("""
                DELETE FROM documents
                WHERE id = %s AND collection = %s AND embedding_model = %s
                """, (document_id, collection, model))
            return result.rowcount == 1

    def passage(self, collection: str, model: str, chunk_id: int) -> dict | None:
        with psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row) as db:
            return db.execute("""
                SELECT c.id AS chunk_id, d.title, c.page, c.start_offset, c.body
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE d.collection = %s AND d.embedding_model = %s AND c.id = %s
                """, (collection, model, chunk_id)).fetchone()

    def search(self, collection: str, model: str, query: str, vector: str | None, mode: str,
               limit: int, *, document_id: UUID | None = None) -> list[Hit]:
        scope = {"collection": collection, "model": model, "document_id": document_id}
        with psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row) as db:
            if mode == "keyword":
                return self._keyword(db, scope, query, limit)
            if vector is None:
                raise ValueError("Vector retrieval requires an embedding")
            if mode == "vector":
                return self._vector(db, scope, vector, limit)
            pool = max(12, limit)
            lexical = self._keyword(db, scope, query, pool)
            semantic = self._vector(db, scope, vector, pool)
            return fuse(lexical, semantic, limit)

    def _keyword(self, db, scope, query, limit):
        terms = re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE)[:50]
        if not terms:
            return []
        return [Hit(**row) for row in db.execute("""
            WITH query AS (SELECT websearch_to_tsquery('english', %(query)s) AS terms)
            SELECT c.id, d.title, c.page, c.start_offset, c.body, ts_rank_cd(c.keywords, query.terms) AS score
            FROM chunks c JOIN documents d ON d.id = c.document_id CROSS JOIN query
            WHERE d.collection = %(collection)s AND d.embedding_model = %(model)s
              AND (%(document_id)s::uuid IS NULL OR c.document_id = %(document_id)s)
              AND c.keywords @@ query.terms
            ORDER BY score DESC, c.id ASC LIMIT %(limit)s
            """, scope | {"query": " OR ".join(terms), "limit": limit})]

    def _vector(self, db, scope, vector, limit):
        return [Hit(**row) for row in db.execute("""
            SELECT c.id, d.title, c.page, c.start_offset, c.body, 1 - (c.embedding <=> %(vector)s::vector) AS score
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.collection = %(collection)s AND d.embedding_model = %(model)s
              AND (%(document_id)s::uuid IS NULL OR c.document_id = %(document_id)s)
            ORDER BY score DESC, c.id ASC LIMIT %(limit)s
            """, scope | {"vector": vector, "limit": limit})]


def fuse(lexical: list[Hit], semantic: list[Hit], limit: int) -> list[Hit]:
    hits = {}
    scores = {}
    for ranking in (lexical, semantic):
        for rank, hit in enumerate(ranking, 1):
            hits[hit.id] = hit
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (60 + rank)
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [replace(hits[key], score=scores[key]) for key in order[:limit]]
