"""Authorized closed-ticket evidence for retrieval and selection of the next question."""
import asyncio
import math
from collections import Counter, defaultdict

from sqlalchemy import select

from src.agents.issue_retrieval import rank_issues
from src.agents.triage.confidence import MAX_ROUNDS
from src.core.config import get_settings
from src.core.logger import logger
from src.core.permissions import build_issue_filters
from src.infra.db import session_scope
from src.modules.alm.issue_knowledge import IssueKnowledge as Knowledge
from src.modules.alm.model import AlmIssue as Issue
from src.utils.dtc import extract_dtc_codes
from src.utils.mask import mask_free_text


def authorized(ctx):
    return bool(ctx and (ctx.role == "admin" or (
        ctx.role == "engineer" and ctx.owner_domain_id and ctx.business_line
    )))


async def load_documents(ctx, *, for_questions=False):
    if not authorized(ctx):
        return []
    columns = [Knowledge.features, Knowledge.root_cause, Knowledge.synthetic]
    if not for_questions:
        columns.extend([
            Issue.id.label("issue_id"), Issue.entity_version, Issue.issue_no,
            Issue.title, Issue.description, Issue.model_code, Issue.sw_version, Issue.dtc_snapshot,
            Issue.status, Issue.business_line, Knowledge.solution, Knowledge.verification, Knowledge.revision,
        ])
    stmt = select(*columns).select_from(Issue).join(Knowledge, Knowledge.issue_id == Issue.id).where(
        *build_issue_filters(ctx), Issue.status.in_(("verified", "closed")),
        Knowledge.issue_version == Issue.entity_version,
    )
    if ctx.business_line:
        stmt = stmt.where(Issue.business_line == ctx.business_line)
    async with session_scope() as db:
        return [dict(row) for row in (await db.execute(stmt)).mappings()]


def known_features(slots, findings=()):
    """Ignore raw messages, withdrawn values, conflicts and unverified report claims."""
    features = {k: ",".join(v["values"]) for k, v in slots.items()
                if v["status"] == "known" and v.get("values")}
    measured = {code for f in findings if f.get("category") == "dtc_code"
                and f.get("adopted") is True and f.get("alignment") == "in_window"
                for code in extract_dtc_codes(str(f.get("quote") or "").upper())}
    if measured and slots.get("dtc_codes", {}).get("status") != "conflict":
        prior = extract_dtc_codes(features.get("dtc_codes", ""))
        features["dtc_codes"] = ",".join(sorted(measured.union(prior)))
    return features


def _semantic_lookup(text):
    try:
        from src.agents.issue_semantics import lookup

        return lookup(text)
    except Exception as exc:
        logger.warning("历史工单语义查询不可用 {}", type(exc).__name__)
        return None


def _rank(docs, query, features):
    scores = None
    if docs and get_settings().ISSUE_VECTOR_ENABLED:
        from src.agents.issue_vectors import vector_scores

        try:
            scores = vector_scores(docs, query, features)
        except Exception as exc:
            logger.warning("历史索引不可用，使用本地余弦计算 {}", type(exc).__name__)
    lookup = _semantic_lookup if docs and getattr(get_settings(), "ISSUE_SEMANTIC_ENABLED", False) else None
    hits = rank_issues(docs, query, features, vector_scores=scores, limit=5, semantic_lookup=lookup)
    if hits and any(m.startswith("语义推测（") for m in hits[0]["matches"]):
        scores = None  # The expanded symptom was ranked with exact local cosine.
    for row in hits:
        row["issue_id"] = str(row["issue_id"])
        # Source text is for ranking only. Never pass raw complaints to an LLM.
        row.pop("description", None)
        row.pop("dtc_snapshot", None)
        row.pop("features", None)
        for key in ("title", "root_cause", "solution", "verification", "model_code", "sw_version"):
            row[key] = mask_free_text(row.get(key))
        for key in ("differences", "matches"):
            row[key] = [mask_free_text(t) for t in row[key]]
    return {"items": hits, "available": len(docs), "synthetic_count": sum(d["synthetic"] for d in docs),
            "vector_source": "milvus" if scores is not None else "local"}


async def search_history(ctx, query="", *, features=None):
    docs = await load_documents(ctx)
    return await asyncio.to_thread(_rank, docs, query, features or {})


async def enrich_case(ctx, view):
    """Augment the outgoing response only. No case, draft or checkpoint mutation."""
    if not view or not authorized(ctx) or view.get("safety_stop") or view.get("phase") == "exited":
        return view
    features = known_features(view.get("slots", {}), view.get("findings") or ())
    if not features.get("symptoms") and not features.get("dtc_codes"):
        return view
    try:
        async with asyncio.timeout(4):
            matches = await search_history(ctx, features=features)
    except Exception as exc:
        logger.warning("历史工单检索暂不可用 {}", type(exc).__name__)
        matches = {"items": [], "unavailable": True}
    return {**view, "issue_history": matches}


def _entropy(rows):
    counts = Counter(row["root_cause"] for row in rows)
    return -sum((n / len(rows)) * math.log2(n / len(rows)) for n in counts.values())


def choose_question(documents, features, slots, asked):
    """Information gain on compatible closed cases, discounted by coverage and observation cost."""
    symptoms = set(features.get("symptoms", "").split(","))
    if "中控屏黑屏" not in symptoms:
        return None
    usable = []
    for row in documents:
        facts = row["features"]
        if facts.get("symptoms") != "中控屏黑屏":
            continue
        if all(set(value.split(",")) <= set(facts.get(key, "").split(","))
               for key, value in features.items() if key != "symptoms"):
            usable.append(row)
    if len(usable) < 4 or len({r["root_cause"] for r in usable}) < 2:
        return None
    best = None
    # Asking the driver is cheaper than arranging a diagnostic scan. Missing
    # annotations do not form a class and cannot generate information gain.
    for field, weight in (("audio_during_blackout", 1), ("recovery", 1),
                          ("onset_context", 1), ("dtc_codes", 0.3)):
        if field in features or field in asked or slots.get(field, {}).get("status") != "missing":
            continue
        groups = defaultdict(list)
        for row in usable:
            if value := row["features"].get(field):
                groups[value].append(row)
        observed = [row for group in groups.values() for row in group]
        if len(observed) < 4 or len(groups) < 2:
            continue
        gain = _entropy(observed) - sum(len(g) * _entropy(g) for g in groups.values()) / len(observed)
        adjusted = gain * weight * len(observed) / len(usable)
        if adjusted > 0.05 and (best is None or adjusted > best[0] + 1e-9):
            best = adjusted, {"slot_id": field, "gain_bits": round(gain, 3), "support": len(observed),
                              "synthetic_count": sum(r["synthetic"] for r in observed)}
    return best[1] if best else None


async def question_basis(ctx, slots, findings, asked, round_no):
    if not authorized(ctx) or round_no >= MAX_ROUNDS or any(
        s["status"] in ("conflict", "uncertain") for s in slots.values()
    ):
        return None
    features = known_features(slots, findings)
    if "中控屏黑屏" not in features.get("symptoms", "").split(","):
        return None
    try:
        async with asyncio.timeout(2):
            docs = await load_documents(ctx, for_questions=True)
            return await asyncio.to_thread(choose_question, docs, features, slots, asked)
    except Exception as exc:
        logger.warning("追问使用默认规则 {}", type(exc).__name__)
        return None
