"""Reproduce history-search ablations locally. Only --capture calls OpenCode Go."""
import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from eval.issue_history_eval import NEGATIVES, cases, metrics
from src.agents import issue_retrieval as rank
from src.agents import issue_semantics as sem
from src.agents.issue_corpus import generate_history
from src.agents.model_provider import bind_model_session, build_embeddings
from src.core.config import get_settings
from src.utils.dtc import extract_dtc_codes

ROOT = Path(__file__).parent
FIXTURE = ROOT / "cases/issue_holdout.json"
BASELINE = ROOT / "issue_holdout_baseline.json"
RECEIPT = ROOT / "issue_semantic_run.json"


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    return sha256(data).hexdigest()


def dataset():
    docs, labels = generate_history(), {}
    for doc in docs:
        doc["issue_no"] = digest(doc["issue_no"].encode())[:20]
        labels[doc["issue_no"]] = doc.pop("scenario_code")
    questions = json.loads(FIXTURE.read_text())
    baseline = json.loads(BASELINE.read_text())
    if baseline["fixture"] != digest(FIXTURE.read_bytes()) or baseline["corpus"] != digest(docs):
        raise ValueError("工单或题集已变化，无法沿用旧基线")
    queries = {q["query"] for q in questions}
    original = {q for _, q, _ in cases()} | set(NEGATIVES)
    originals = original | {d[k] for d in docs for k in ("title", "description")}
    if len(queries) != len(questions) or queries & originals:
        raise ValueError("存在重复题或索引原文")
    if set(baseline["hits"]) != {q["id"] for q in questions} or len(baseline["hits"]) != len(questions):
        raise ValueError("基线不完整或题号重复")
    for q in questions:
        if q["coded"] != bool(extract_dtc_codes(q["query"].upper())):
            raise ValueError(f"故障码分组错误 {q['id']}")
    return questions, docs, labels, baseline


def local_runs(questions, docs, rows):
    local, pending = {}, {}
    for q in questions:
        def collect(text):
            pending[digest(text)] = text

        hits = rank._rank_prepared(docs, rows, q["query"], {}, 5, semantic_lookup=collect)
        local[q["id"]] = [h["issue_no"] for h in hits]
    return local, pending


def capture(path, pending):
    cfg = get_settings()
    if path.exists() or not cfg.OPENCODE_API_KEY:
        raise ValueError("须配置 OpenCode Go 并指定未占用的回执路径")
    bind_model_session("synthetic-issue-holdout-" + digest(FIXTURE.read_bytes()))
    client = build_embeddings(cfg)
    glossary = sem.prototypes(client)
    vectors = client.embed_documents(list(pending.values()), chunk_size=16)
    data = dict(provider="OpenCode Go", model=cfg.EMBEDDING_MODEL, dimension=1024,
                fixture=digest(FIXTURE.read_bytes()), glossary=digest(sem.GLOSSARY),
                results={k: sem.nearest(v, glossary) for k, v in zip(pending, vectors, strict=True)})
    with path.open("x") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return data


def replay(data, pending):
    if (data["fixture"] != digest(FIXTURE.read_bytes()) or data["glossary"] != digest(sem.GLOSSARY)
            or set(data["results"]) != set(pending) or data["model"] != "qwen3-embedding-8b"
            or data["dimension"] != 1024 or data["provider"] != "OpenCode Go"):
        raise ValueError("语义回执与输入不一致，需重新采集")
    return lambda text: sem.accept(text, *data["results"][digest(text)])


def channels(query, ids, rows, vectors):
    source = rank._observe(query, {})
    sparse = rank._bm25(source.terms, rows)
    vector = rank._vector(source.facts)
    dense = [math.sumprod(vector, other) for other in vectors]
    fusion = [0.13 * a + 0.19 * b for a, b in zip(sparse, dense, strict=True)]

    def top(scores):
        # Break ties on opaque IDs, never on scenario order in the generator.
        return [k for _, k in sorted((-round(s, 10), key) for s, key in zip(scores, ids, strict=True) if s > 0)[:5]]

    return {"bm25": top(sparse), "concept_vector": top(dense), "fusion": top(fusion)}


def summarize(questions, hits, labels):
    groups = {k: [] for k in ("all", "with_dtc", "without_dtc", "blackout", "other")}
    negatives, false_hits, misses, errors = 0, [], [], Counter()
    for q in questions:
        found = [labels[k] for k in hits[q["id"]]]
        expected = q["expected"]
        if expected is None:
            negatives += 1
            if found:
                false_hits.append(q["id"])
            continue
        n = found.index(expected) + 1 if expected in found else 0
        groups["all"].append(n)
        groups["with_dtc" if q["coded"] else "without_dtc"].append(n)
        groups["blackout" if expected.startswith("B") else "other"].append(n)
        if not n:
            errors["wrong" if found else "empty"] += 1
            misses.append(q["id"])
    return {"metrics": {k: dict(metrics(v), top1=v.count(1), top5=sum(map(bool, v))) for k, v in groups.items()},
            "negatives": negatives, "false_hits": false_hits, "misses": misses, "errors": dict(errors)}


def evaluate(capture_path=None, receipt_path=RECEIPT):
    questions, docs, labels, baseline = dataset()
    rows = [rank._document(d) for d in docs]
    local, pending = local_runs(questions, docs, rows)
    data = capture(capture_path, pending) if capture_path else json.loads(receipt_path.read_text())
    lookup = replay(data, pending)
    ids = [doc["issue_no"] for doc in docs]
    vectors = [rank._vector(r.facts) for r in rows]
    results = {name: {} for name in ("bm25", "concept_vector", "fusion", "optimized")}
    results.update(before=baseline["hits"], rerank=local)
    for q in questions:
        key, query = q["id"], q["query"]
        for name, matches in channels(query, ids, rows, vectors).items():
            results[name][key] = matches
        results["optimized"][key] = local[key] or [
            h["issue_no"] for h in rank._rank_prepared(docs, rows, query, {}, 5, semantic_lookup=lookup)
        ]
    summaries = {name: summarize(questions, matches, labels) for name, matches in results.items()}
    return dict(synthetic=True, indexed=len(docs), classes=len(set(labels.values())),
                fixture=baseline["fixture"], semantic_queries=len(pending), model=data["model"],
                arms=summaries,
                examples=[dict(id=q["id"], query=q["query"], expected=q["expected"],
                               before=[labels[k] for k in results["before"][q["id"]]],
                               after=[labels[k] for k in results["optimized"][q["id"]]])
                          for q in questions if q["id"] in summaries["optimized"]["misses"]
                          or q["id"] in summaries["optimized"]["false_hits"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--replay", type=Path, default=RECEIPT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.capture, args.replay)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("semantic_queries", report["semantic_queries"])
    for name, arm in report["arms"].items():
        m = arm["metrics"]
        print(name, m["all"], "no_dtc@5", m["without_dtc"]["hit_at_5"],
              "false_hits", len(arm["false_hits"]), arm["errors"])
