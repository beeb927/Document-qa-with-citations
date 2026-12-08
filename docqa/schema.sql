CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    collection TEXT NOT NULL,
    title TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    UNIQUE (collection, title, fingerprint, embedding_model)
);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    start_offset INTEGER NOT NULL,
    body TEXT NOT NULL,
    keywords tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
    embedding vector(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS chunks_keywords ON chunks USING gin(keywords);
