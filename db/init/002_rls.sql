-- Row-Level Security : chaque requête de recherche s'exécute sous le rôle
-- rag_reader avec la variable de session app.user_groups (liste CSV).
-- La politique est évaluée par le planificateur AVANT la fusion des canaux.

CREATE ROLE rag_reader NOLOGIN;
GRANT rag_reader TO rag;
GRANT USAGE ON SCHEMA public TO rag_reader;
GRANT SELECT ON documents, chunks, symbols, entities, relations, entity_mentions TO rag_reader;

CREATE OR REPLACE FUNCTION app_user_groups() RETURNS TEXT[]
    LANGUAGE sql STABLE AS
$$ SELECT string_to_array(coalesce(current_setting('app.user_groups', true), ''), ',') $$;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks    ENABLE ROW LEVEL SECURITY;
ALTER TABLE symbols   ENABLE ROW LEVEL SECURITY;
ALTER TABLE entity_mentions ENABLE ROW LEVEL SECURITY;

CREATE POLICY documents_acl ON documents FOR SELECT TO rag_reader
    USING (acl_groups && app_user_groups());

CREATE POLICY chunks_acl ON chunks FOR SELECT TO rag_reader
    USING (acl_groups && app_user_groups());

CREATE POLICY symbols_acl ON symbols FOR SELECT TO rag_reader
    USING (EXISTS (SELECT 1 FROM chunks c WHERE c.id = symbols.chunk_id));

CREATE POLICY mentions_acl ON entity_mentions FOR SELECT TO rag_reader
    USING (EXISTS (SELECT 1 FROM chunks c WHERE c.id = entity_mentions.chunk_id));
