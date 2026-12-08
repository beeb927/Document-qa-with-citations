"""Exercise the bundled workspace, citations, and indexed document lifecycle."""
import argparse
from uuid import uuid4

import httpx


def validate(api):
    collection = "pdf-smoke-" + uuid4().hex
    with httpx.Client(base_url=api, timeout=180, trust_env=False) as client:
        homepage = client.get("/").raise_for_status()
        assert 'src="/assets/workspace.js"' in homepage.text
        assert client.get("/assets/workspace.js").raise_for_status().content
        bundle = client.get("/assets/archive-guide.pdf").raise_for_status()
        assert bundle.content.startswith(b"%PDF-")

        def upload():
            response = client.post("/documents/pdf", params={"title": "Building Access", "collection": collection},
                                   content=bundle.content, headers={"Content-Type": "application/pdf"})
            return response.raise_for_status().json()

        first, again = upload(), upload()
        assert first["created"] and not again["created"]
        assert first["document_id"] == again["document_id"]
        assert first["chunks"] == 2
        listing = client.get("/documents", params={"collection": collection}).raise_for_status().json()
        assert listing["documents"] == [{
            "document_id": first["document_id"], "title": "Building Access", "chunks": 2,
        }]
        question = {"collection": collection, "question": "Which color permit is needed for weekend archive access?", "k": 2}
        answer = client.post("/ask", json=question).raise_for_status().json()
        citation = next((c["citation"] for c in answer["claims"]
                         if c["citation"]["page"] == 2 and "blue" in c["citation"]["quote"]), None)
        assert citation is not None, answer
        path = f'/passages/{citation["chunk_id"]}'
        source = client.get(path, params={"collection": collection}).raise_for_status().json()
        assert source["page"] == 2 and citation["quote"] in " ".join(source["body"].split())
        foreign = question | {"collection": collection + "-empty"}
        assert client.post("/search", json=foreign).raise_for_status().json()["results"] == []
        assert client.get("/documents", params={"collection": foreign["collection"]}).json()["documents"] == []
        assert client.get(path, params={"collection": foreign["collection"]}).status_code == 404

        green_passage = "Weekend access for the archive requires a green access permit."
        retained = client.post("/documents", json={
            "collection": collection, "title": "Building Access",
            "text": green_passage,
        }).raise_for_status().json()
        scoped = question | {"document_id": retained["document_id"], "k": 1}
        for mode in ("keyword", "vector", "hybrid"):
            hits = client.post("/search", json=scoped | {"mode": mode}).raise_for_status().json()["results"]
            assert [hit["body"] for hit in hits] == [green_passage]
        answer = client.post("/ask", json=scoped).raise_for_status().json()
        assert [claim["citation"]["quote"] for claim in answer["claims"]] == [green_passage], answer
        foreign_scope = scoped | {"collection": foreign["collection"]}
        assert client.post("/search", json=foreign_scope).raise_for_status().json()["results"] == []
        assert client.post("/ask", json=foreign_scope).raise_for_status().json()["abstained"]
        document_path = f'/documents/{first["document_id"]}'
        params = {"collection": collection}
        assert client.delete(document_path, params={"collection": foreign["collection"]}).status_code == 404
        assert client.get(path, params=params).status_code == 200
        removed = client.delete(document_path, params=params)
        assert removed.status_code == 204 and not removed.content
        assert client.delete(document_path, params=params).status_code == 404
        assert client.get(path, params=params).status_code == 404
        listing = client.get("/documents", params=params).raise_for_status().json()["documents"]
        assert [row["document_id"] for row in listing] == [retained["document_id"]]
        for mode in ("keyword", "vector", "hybrid"):
            hits = client.post("/search", json=question | {"mode": mode}).raise_for_status().json()["results"]
            assert [hit["body"] for hit in hits] == [green_passage]
        deleted_scope = question | {"document_id": first["document_id"]}
        assert client.post("/search", json=deleted_scope).raise_for_status().json()["results"] == []
        assert client.post("/ask", json=deleted_scope).raise_for_status().json()["abstained"]
        assert client.delete(f'/documents/{retained["document_id"]}', params=params).status_code == 204
        assert client.post("/ask", json=question).raise_for_status().json()["abstained"]
        restored = upload()
        assert restored["created"] and restored["document_id"] != first["document_id"]
        assert client.delete(f'/documents/{restored["document_id"]}', params=params).status_code == 204
        print("PASS: PDF lifecycle, page 2 citation, document filtering in all retrieval modes, and re-indexing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    validate(parser.parse_args().api)
