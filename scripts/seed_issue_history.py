"""Append the synthetic history to a migrated PostgreSQL database with owner_domains seeded.

Run python scripts/seed_issue_history.py [--dry-run]. Existing issue numbers are
always skipped, including existing fixtures that someone subsequently reviewed.
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.issue_corpus import extract_resolution, generate_history


def seed_values(rows: list[dict], domains: dict[tuple[str, str], int]) -> list[tuple]:
    values = []
    for row in rows:
        domain_id = domains.get((row["business_line"], row["domain_name"]))
        if not domain_id:
            raise ValueError(f"未找到匹配的责任域，请先检查 seed_domains.py 和业务线：{row['domain_name']}")
        if row.get("synthetic") is not True or not row["issue_no"].startswith("SIM-HIST-") or not extract_resolution(row):
            raise ValueError("只能导入带有明确合成标识的闭环工单")
        values.append((
            row["issue_no"], row["title"], row["description"], row["business_line"], row["status"],
            row["model_code"], row["sw_version"], row["dtc_snapshot"], domain_id,
            json.dumps(row["features"], ensure_ascii=False), row["root_cause"], row["solution"], row["verification"],
        ))
    return values


# The only IDs that can enter ai_issue_knowledge come from RETURNING. In particular,
# a colliding non-fixture ALM issue can never gain a fabricated resolution.
_INSERT = """
WITH fixtures(issue_no, title, description, business_line, status, model_code, sw_version,
              dtc_snapshot, domain_id, features, root_cause, solution, verification) AS (VALUES %s),
created AS (
    INSERT INTO alm_issues (issue_no, title, description, source, business_line, severity, status,
                            model_code, sw_version, dtc_snapshot, owner_domain_id, external_ref)
    SELECT issue_no, title, description, 'engineer', business_line, 'normal', status,
           model_code, sw_version, dtc_snapshot, domain_id, 'synthetic:issue-history:v1:' || issue_no
    FROM fixtures
    ON CONFLICT (issue_no) DO NOTHING
    RETURNING id, issue_no, entity_version
)
INSERT INTO ai_issue_knowledge (issue_id, issue_version, features, root_cause, solution, verification, synthetic)
SELECT c.id, c.entity_version, f.features::jsonb, f.root_cause, f.solution, f.verification, TRUE
FROM created c JOIN fixtures f USING (issue_no)
RETURNING issue_id
"""


def seed(*, dry_run: bool = False) -> dict[str, int]:
    rows = generate_history()
    if dry_run:
        return {"generated": len(rows), "inserted": 0}
    import psycopg2
    from psycopg2.extras import execute_values

    from src.core.config import get_settings

    cfg = get_settings()
    with closing(psycopg2.connect(host=cfg.DB_HOST, port=cfg.DB_PORT, user=cfg.DB_USER,
                                  password=cfg.DB_PASSWORD, dbname=cfg.DB_NAME)) as conn:
        with conn, conn.cursor() as cur:
            cur.execute("SELECT business_line, name, id FROM owner_domains")
            domains = {(line, name): domain_id for line, name, domain_id in cur.fetchall()}
            inserted = execute_values(cur, _INSERT, seed_values(rows, domains), page_size=250, fetch=True)
    return {"generated": len(rows), "inserted": len(inserted), "skipped": len(rows) - len(inserted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只生成样例，不连接数据库")
    print(json.dumps(seed(dry_run=parser.parse_args().dry_run)))
