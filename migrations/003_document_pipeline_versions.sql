ALTER TABLE document ADD COLUMN IF NOT EXISTS parse_version INT NOT NULL DEFAULT 1;
ALTER TABLE document ADD COLUMN IF NOT EXISTS active_index_version INT NOT NULL DEFAULT 0;
ALTER TABLE document ADD COLUMN IF NOT EXISTS pipeline_status TEXT NOT NULL DEFAULT 'UPLOADED';
ALTER TABLE document ADD COLUMN IF NOT EXISTS pipeline_stage TEXT;
ALTER TABLE document ADD COLUMN IF NOT EXISTS stage_progress JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE document ADD COLUMN IF NOT EXISTS stage_attempts JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE document ADD COLUMN IF NOT EXISTS stage_errors JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE document ADD COLUMN IF NOT EXISTS warnings JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE document ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE chunk ADD COLUMN IF NOT EXISTS uid TEXT;
ALTER TABLE chunk ADD COLUMN IF NOT EXISTS index_version INT NOT NULL DEFAULT 1;
ALTER TABLE chunk ADD COLUMN IF NOT EXISTS meta JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS chunk_doc_version_idx ON chunk (doc_id, index_version);
CREATE INDEX IF NOT EXISTS chunk_kb_version_idx ON chunk (kb_id, index_version);

UPDATE document
SET pipeline_status = CASE
        WHEN embed_status = 'done' AND graph_status = 'failed' THEN 'COMPLETED_WITH_WARNINGS'
        WHEN embed_status = 'failed' OR graph_status = 'failed' THEN 'FAILED'
        WHEN embed_status = 'running' OR graph_status = 'running' THEN 'INDEXING'
        WHEN embed_status = 'done' AND graph_status = 'done' THEN 'COMPLETED'
        ELSE 'UPLOADED'
    END,
    parse_version = 1,
    active_index_version = CASE WHEN embed_status = 'done' THEN 1 ELSE 0 END;

UPDATE chunk SET index_version = 1 WHERE index_version IS NULL;
