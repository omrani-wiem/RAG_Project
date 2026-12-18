-- Schéma du moteur hybride : documents, chunks (BM25 + dense), symboles, graphe bitemporel.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

-- ---------------------------------------------------------------- documents
CREATE TABLE documents (
    id           BIGSERIAL PRIMARY KEY,
    external_id  TEXT UNIQUE NOT NULL,
    source_type  TEXT NOT NULL CHECK (source_type IN ('code', 'doc', 'meeting')),
    lang         TEXT NOT NULL CHECK (lang IN ('fr', 'en', 'ar', 'code')),
    title        TEXT NOT NULL,
    uri          TEXT,
    acl_groups   TEXT[] NOT NULL DEFAULT '{}',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------------- chunks
-- acl_groups est dénormalisé depuis documents pour que la RLS soit évaluée
-- sur la table interrogée par les index (HNSW / GIN), avant la fusion.
CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord          INT NOT NULL,
    content      TEXT NOT NULL,
    n_tokens     INT NOT NULL,
    lang         TEXT NOT NULL,
    source_type  TEXT NOT NULL,
    acl_groups   TEXT[] NOT NULL DEFAULT '{}',
    tsv          TSVECTOR,
    embedding    VECTOR(1536),
    UNIQUE (document_id, ord)
);

-- tsvector selon la langue (french / english / arabic / simple pour le code)
CREATE OR REPLACE FUNCTION chunks_tsv_trigger() RETURNS trigger AS $$
BEGIN
    NEW.tsv := to_tsvector(
        CASE NEW.lang
            WHEN 'fr' THEN 'french'::regconfig
            WHEN 'en' THEN 'english'::regconfig
            WHEN 'ar' THEN 'arabic'::regconfig
            ELSE 'simple'::regconfig
        END,
        NEW.content);
    RETURN NEW;
END $$ LANGUAGE plpgsql;

CREATE TRIGGER chunks_tsv BEFORE INSERT OR UPDATE OF content, lang ON chunks
    FOR EACH ROW EXECUTE FUNCTION chunks_tsv_trigger();

CREATE INDEX chunks_tsv_gin   ON chunks USING gin (tsv);
CREATE INDEX chunks_acl_gin   ON chunks USING gin (acl_groups);
CREATE INDEX chunks_src_idx   ON chunks (source_type);
CREATE INDEX chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);

-- ------------------------------------------------------- symboles de code (AST)
CREATE TABLE symbols (
    id        BIGSERIAL PRIMARY KEY,
    chunk_id  BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    name      TEXT NOT NULL,
    qualname  TEXT NOT NULL,
    kind      TEXT NOT NULL CHECK (kind IN ('function', 'class', 'method', 'variable', 'module')),
    path      TEXT
);
CREATE INDEX symbols_name_trgm ON symbols USING gin (name gin_trgm_ops);
CREATE INDEX symbols_qualname_trgm ON symbols USING gin (qualname gin_trgm_ops);

-- --------------------------------------------- graphe de connaissances bitemporel
-- valid_from/valid_to : temps de validité métier
-- recorded_at/superseded_at : temps de transaction (historique des corrections)
CREATE TABLE entities (
    id    BIGSERIAL PRIMARY KEY,
    name  TEXT NOT NULL,
    type  TEXT NOT NULL,
    UNIQUE (name, type)
);
CREATE INDEX entities_name_trgm ON entities USING gin (name gin_trgm_ops);

CREATE TABLE relations (
    id             BIGSERIAL PRIMARY KEY,
    src_id         BIGINT NOT NULL REFERENCES entities(id),
    dst_id         BIGINT NOT NULL REFERENCES entities(id),
    rel            TEXT NOT NULL,
    valid_from     TIMESTAMPTZ NOT NULL DEFAULT '-infinity',
    valid_to       TIMESTAMPTZ NOT NULL DEFAULT 'infinity',
    recorded_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    superseded_at  TIMESTAMPTZ NOT NULL DEFAULT 'infinity'
);
CREATE INDEX relations_src_idx ON relations (src_id) WHERE superseded_at = 'infinity';
CREATE INDEX relations_dst_idx ON relations (dst_id) WHERE superseded_at = 'infinity';

CREATE TABLE entity_mentions (
    entity_id  BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    chunk_id   BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    PRIMARY KEY (entity_id, chunk_id)
);
CREATE INDEX entity_mentions_chunk_idx ON entity_mentions (chunk_id);
