"""Milvus acceleration for the same observable concepts as offline retrieval.

Rebuild with python -m src.agents.issue_vectors. PostgreSQL determines eligibility
and revision on each request. No free text or conclusions are stored in this index.
"""
import json
from contextlib import closing

from src.agents.issue_retrieval import VECTOR_DIM, document_vector, query_vector
from src.core.config import get_settings
from src.core.scope import get_business_line
from src.infra.pg_scope import apply_scope

COLLECTION = "issue_knowledge_v1"


def _collection(*, create=False):
    from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

    cfg = get_settings()
    alias = "issue_history"
    if not connections.has_connection(alias):
        connections.connect(alias=alias, host=cfg.MILVUS_HOST, port=cfg.MILVUS_PORT, timeout=2)
    if not utility.has_collection(COLLECTION, using=alias, timeout=2):
        if not create:
            return None
        fields = [
            FieldSchema(name="issue_id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="entity_version", dtype=DataType.INT64),
            FieldSchema(name="revision", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM),
        ]
        table = Collection(COLLECTION, schema=CollectionSchema(fields), using=alias)
        table.create_index("embedding", {"metric_type": "COSINE", "index_type": "FLAT", "params": {}})
    else:
        table = Collection(COLLECTION, using=alias)
    table.load(timeout=10 if create else 2)
    return table


def index_issues(issue_ids: list[int] | None = None) -> int:
    import psycopg2
    from psycopg2.extras import RealDictCursor

    if issue_ids == []:
        return 0
    if issue_ids and any(type(i) is not int or i <= 0 for i in issue_ids):
        raise ValueError("工单 ID 必须为正整数")
    cfg = get_settings()
    scope = get_business_line()
    if scope and scope not in cfg.business_lines:
        raise ValueError("未知业务线")
    with closing(psycopg2.connect(host=cfg.DB_HOST, port=cfg.DB_PORT, dbname=cfg.DB_NAME,
                                  user=cfg.DB_USER, password=cfg.DB_PASSWORD, connect_timeout=5)) as conn:
        apply_scope(conn)
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('ai_issue_knowledge.index'))")
            vectors = []
            for line in [scope] if scope else sorted(cfg.business_lines):
                if not scope:
                    cur.execute("SELECT set_config('app.business_line', %s, true)", (line,))
                cur.execute("""
                    SELECT k.issue_id, i.entity_version, k.revision, i.title, i.description,
                           i.model_code, i.sw_version, i.dtc_snapshot, k.features
                    FROM alm_issues i JOIN ai_issue_knowledge k
                    ON k.issue_id=i.id AND k.issue_version=i.entity_version
                    WHERE i.business_line=%s AND i.status IN ('closed','verified')
                    AND (%s::bigint[] IS NULL OR i.id=ANY(%s::bigint[]))
                """, (line, issue_ids, issue_ids))
                for row in cur:
                    vectors.append({k: row[k] for k in ("issue_id", "entity_version", "revision")}
                                   | {"embedding": document_vector(row)})
            if vectors:
                table = _collection(create=True)
                for start in range(0, len(vectors), 512):
                    table.upsert(vectors[start:start + 512], timeout=20)
                table.flush(timeout=30)
            return len(vectors)


def vector_scores(documents, query, features):
    vector = query_vector(query, features)
    if not documents or not any(vector):
        return None
    table = _collection()
    if table is None:
        return None
    allowed = {int(doc["issue_id"]): doc for doc in documents}
    scores = {}
    ids = list(allowed)
    for start in range(0, len(ids), 2048):
        batch = ids[start:start + 2048]
        hits = table.search(
            data=[vector], anns_field="embedding", param={"metric_type": "COSINE", "params": {}},
            limit=len(batch), expr="issue_id in " + json.dumps(batch),
            output_fields=["entity_version", "revision"], timeout=2, consistency_level="Strong",
        )[0]
        for hit in hits:
            doc = allowed.get(hit.id)
            if doc and all(hit.entity.get(k) == doc[k] for k in ("entity_version", "revision")):
                scores[doc["issue_no"]] = float(hit.distance)
    # Never bias ranking against a just-approved case if upsert is lagging.
    return scores if len(scores) == len(allowed) else None


if __name__ == "__main__":
    print(json.dumps({"indexed": index_issues(), "dimension": VECTOR_DIM}))
