CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb (
  id            BIGSERIAL PRIMARY KEY,
  name          TEXT NOT NULL,
  strict        BOOLEAN NOT NULL DEFAULT FALSE,
  chunk_size    INT NOT NULL DEFAULT 500,
  chunk_overlap INT NOT NULL DEFAULT 50,
  top_k         INT NOT NULL DEFAULT 5,
  min_score     REAL NOT NULL DEFAULT 0.6,
  max_hops      INT NOT NULL DEFAULT 3,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document (
  id            BIGSERIAL PRIMARY KEY,
  kb_id         BIGINT NOT NULL REFERENCES kb(id) ON DELETE CASCADE,
  title         TEXT NOT NULL,
  content       TEXT NOT NULL,
  embed_status  TEXT NOT NULL DEFAULT 'pending',
  graph_status  TEXT NOT NULL DEFAULT 'pending',
  error         TEXT,
  retry_count   INT NOT NULL DEFAULT 0,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunk (
  id            BIGSERIAL PRIMARY KEY,
  doc_id        BIGINT NOT NULL REFERENCES document(id) ON DELETE CASCADE,
  kb_id         BIGINT NOT NULL,
  content       TEXT NOT NULL,
  token_count   INT NOT NULL,
  embedding     vector(512) NOT NULL,
  hit_count     INT NOT NULL DEFAULT 0,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunk_kb_idx ON chunk (kb_id);
CREATE INDEX IF NOT EXISTS chunk_doc_idx ON chunk (doc_id);
CREATE INDEX IF NOT EXISTS chunk_embedding_idx ON chunk
  USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS conversation (
  id            BIGSERIAL PRIMARY KEY,
  user_id       TEXT NOT NULL,
  kb_id         BIGINT REFERENCES kb(id) ON DELETE SET NULL,
  title         TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversation_user_idx ON conversation (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS message (
  id              BIGSERIAL PRIMARY KEY,
  conversation_id BIGINT NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
  role            TEXT NOT NULL CHECK (role IN ('user','assistant')),
  content         TEXT NOT NULL,
  token_count     INT NOT NULL DEFAULT 0,
  status          TEXT NOT NULL DEFAULT 'done',
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS message_conv_idx ON message (conversation_id, id);

CREATE TABLE IF NOT EXISTS memory (
  id                BIGSERIAL PRIMARY KEY,
  user_id           TEXT NOT NULL,
  type              TEXT NOT NULL DEFAULT 'fact',
  content           TEXT NOT NULL,
  content_hash      TEXT NOT NULL,
  importance        SMALLINT NOT NULL DEFAULT 3,
  source_message_id BIGINT REFERENCES message(id) ON DELETE SET NULL,
  embedding         vector(512) NOT NULL,
  status            TEXT NOT NULL DEFAULT 'active',
  event_time        TIMESTAMPTZ,
  created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (user_id, content_hash)
);
CREATE INDEX IF NOT EXISTS memory_user_idx ON memory (user_id, status, type);
CREATE INDEX IF NOT EXISTS memory_embedding_idx ON memory
  USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS retrieval_ref (
  id          BIGSERIAL PRIMARY KEY,
  message_id  BIGINT NOT NULL REFERENCES message(id) ON DELETE CASCADE,
  source_type TEXT NOT NULL CHECK (source_type IN ('vector','graph','memory')),
  ref_id      TEXT NOT NULL,
  score       REAL,
  meta        JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ref_message_idx ON retrieval_ref (message_id);
