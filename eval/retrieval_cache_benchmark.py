"""Compare full local ranking with and without reuse on identical synthetic inputs.

Run from the project root with python -m eval.retrieval_cache_benchmark.
No model calls, database access, elapsed-time assertions or changes to the receipts.
"""
import json
import math
import statistics
from time import perf_counter_ns

from eval import retrieval_compare as evaluation
from src.agents import issue_retrieval as rank


def benchmark():
    questions, docs, _, _ = evaluation.dataset()
    receipt = json.loads(evaluation.RECEIPT.read_text())
    lookup = evaluation.replay(receipt, receipt["results"])
    elapsed = {"fresh": [], "reuse": []}
    rank._parse_fields.cache_clear()
    for i, item in enumerate(questions):
        outputs = {}
        for mode in (("fresh", "reuse") if i % 2 == 0 else ("reuse", "fresh")):
            start = perf_counter_ns()
            if mode == "fresh":
                rows = [rank._document(d) for d in docs]
                hits = rank._rank_prepared(docs, rows, item["query"], {}, 5, semantic_lookup=lookup)
                del rows
            else:
                hits = rank.rank_issues(docs, item["query"], {}, semantic_lookup=lookup)
            elapsed[mode].append((perf_counter_ns() - start) / 1_000_000)
            outputs[mode] = hits
        if outputs["fresh"] != outputs["reuse"]:
            raise ValueError(f"工单、分数或匹配依据有差异，题号 {item['id']}")
    return {
        "synthetic_documents": len(docs),
        "identical_results": len(questions),
        "cache": rank._parse_fields.cache_info()._asdict(),
        "ranking_ms": {
            key: {"p50": round(statistics.median(ms), 2), "p95": round(sorted(ms)[math.ceil(.95 * len(ms)) - 1], 2)}
            for key, ms in elapsed.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
