"""Reconcile reviewed issue chains from PostgreSQL into an isolated Neo4j subgraph.

python scripts/project_issue_graph.py [--issue-id 42 --issue-id 73]
With no IDs, rebuild all configured lines. A request-scoped invocation stays
within that line. Run again after a failed delivery, a revocation or a source edit.
"""

import argparse
import hashlib
import hmac
import json
import sys
from contextlib import closing
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.issue_corpus import SCENARIOS, extract_resolution

# A graph reader has no ALM row permissions. Only fixed, public fixture labels
# can be displayed. For human resolutions, the caller must authorize a PG lookup
# by issue_id and re-check both issue_version and revision before reading text.
_PUBLIC = {
    "symptom": {s.symptom for s in SCENARIOS},
    "root_cause": {s.cause for s in SCENARIOS},
    "solution": {s.solution for s in SCENARIOS},
}


def projection_batch(rows, line: str, issue_ids: list[int] | None, *, secret: bytes = b"") -> dict:
    """Prepare a bounded replacement set. A missing source retracts its old projection."""
    requested = None if issue_ids is None else set(issue_ids)
    live = []
    for row in rows:
        issue_id = row["issue_id"]
        if row["business_line"] != line or (requested is not None and issue_id not in requested):
            continue
        closure = extract_resolution(row)
        version = row.get("issue_version")
        revision = row.get("revision")
        if (not closure or type(version) is not int or version < 0 or version != row.get("entity_version")
                or type(revision) is not int or revision < 1):
            continue
        item = {"issue_id": issue_id, "issue_version": version, "revision": revision,
                "synthetic": row["synthetic"] is True}
        for field, labels in _PUBLIC.items():
            value = closure[field]
            public = item["synthetic"] and value in labels
            item[field + "_name"] = value if public else None
            # Keyed, line-specific IDs allow concept aggregation without storing free
            # text or a dictionary-testable hash of it. Without a configured key, keep
            # private concepts local to their source row.
            # A labelled fixture must never be a lookup table for a private concept.
            visibility = "fixture" if public else "private"
            prefix = f"issue-graph-v1/{visibility}/{line}/{field}/"
            if secret:
                digest = hmac.digest(secret, (prefix + value).encode(), "sha256")
            else:
                opaque = value if public else f"private/{issue_id}/{revision}"
                digest = hashlib.sha256((prefix + opaque).encode()).digest()
            item[field + "_key"] = digest.hex()
        live.append(item)
    return {"line": line, "ids": issue_ids, "live": [item["issue_id"] for item in live], "rows": live}


_READ = """
SELECT i.id AS issue_id, i.business_line, i.entity_version, i.status,
       k.issue_version, k.revision, k.synthetic, k.features, k.root_cause, k.solution, k.verification
FROM alm_issues i JOIN ai_issue_knowledge k ON k.issue_id = i.id
WHERE i.business_line = %(line)s AND i.status IN ('closed', 'verified')
  AND k.issue_version = i.entity_version
  AND (%(ids)s::bigint[] IS NULL OR i.id = ANY(%(ids)s::bigint[]))
"""

# Each assertion belongs to one issue. Sharing concept nodes would let an
# unrestricted traversal pair an unrelated issue's solution with this cause.
# Use the scoped concept_key for aggregation, never for access control.
_CONSTRAINT = """
CREATE CONSTRAINT issue_history_identity IF NOT EXISTS FOR (n:IssueHistoryNode)
REQUIRE (n.business_line, n.issue_id, n.kind) IS UNIQUE
"""
_RETIRE = """
MATCH (n:IssueHistoryNode {business_line: $line})
WHERE ($ids IS NULL OR n.issue_id IN $ids) AND NOT (n.issue_id IN $live)
DETACH DELETE n
"""
_UPSERT = """
UNWIND $rows AS row
MERGE (i:IssueHistoryNode:IssueHistory {business_line:$line, issue_id:row.issue_id, kind:'issue'})
SET i.issue_version = row.issue_version, i.revision = row.revision, i.synthetic = row.synthetic
MERGE (p:IssueHistoryNode:IssueSymptom {business_line:$line, issue_id:row.issue_id, kind:'symptom'})
SET p.name = row.symptom_name, p.concept_key = row.symptom_key
MERGE (c:IssueHistoryNode:IssueRootCause {business_line:$line, issue_id:row.issue_id, kind:'cause'})
SET c.name = row.root_cause_name, c.concept_key = row.root_cause_key
MERGE (s:IssueHistoryNode:IssueSolution {business_line:$line, issue_id:row.issue_id, kind:'solution'})
SET s.name = row.solution_name, s.concept_key = row.solution_key
MERGE (i)-[:HAS_SYMPTOM]->(p)
MERGE (p)-[:RESOLVED_CAUSE]->(c)
MERGE (c)-[:RESOLVED_BY]->(s)
"""


def _reconcile(tx, batches):
    retired = 0
    for batch in batches:
        summary = tx.run(_RETIRE, line=batch["line"], ids=batch["ids"], live=batch["live"]).consume()
        retired += summary.counters.nodes_deleted
        if batch["rows"]:
            tx.run(_UPSERT, line=batch["line"], rows=batch["rows"]).consume()
    return {"projected": sum(len(b["rows"]) for b in batches), "retired_nodes": retired}


def project_issues(issue_ids: list[int] | None = None) -> dict[str, int]:
    """Synchronous post-commit hook. An empty explicit selection is always a no-op."""
    if issue_ids is not None:
        if not issue_ids:
            return {"projected": 0, "retired_nodes": 0}
        if any(type(i) is not int or i <= 0 for i in issue_ids):
            raise ValueError("工单 ID 必须为正整数")
        issue_ids = sorted(set(issue_ids))
    import psycopg2
    from psycopg2.extras import RealDictCursor

    from src.core.config import get_settings
    from src.core.scope import get_business_line
    from src.infra.neo4j_client import get_neo4j_driver

    cfg = get_settings()
    scope = get_business_line()
    if scope and scope not in cfg.business_lines:
        raise ValueError("未知业务线")
    lines = [scope] if scope else sorted(cfg.business_lines)
    batches = []
    with closing(psycopg2.connect(host=cfg.DB_HOST, port=cfg.DB_PORT, user=cfg.DB_USER,
                                  password=cfg.DB_PASSWORD, dbname=cfg.DB_NAME)) as conn:
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Hold the lock from the authoritative read until the graph commit.
            # Reordered background jobs therefore cannot replay an old snapshot.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('ai_issue_knowledge.project'))")
            for line in lines:
                cur.execute("SELECT set_config('app.business_line', %s, true)", (line,))
                cur.execute(_READ, {"line": line, "ids": issue_ids})
                batches.append(projection_batch(cur, line, issue_ids, secret=cfg.AUTH_SECRET.encode()))
            with get_neo4j_driver().session() as graph:
                graph.run(_CONSTRAINT).consume()
                return graph.execute_write(_reconcile, batches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue-id", type=int, action="append", help="只同步指定工单数据库 ID，可重复")
    args = parser.parse_args()
    from src.infra.neo4j_client import close_neo4j_driver

    try:
        print(json.dumps(project_issues(args.issue_id)))
    finally:
        close_neo4j_driver()
