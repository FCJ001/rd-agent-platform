"""Guards around opt-in semantic recall and the synthetic evaluation fixtures."""
import json
from types import SimpleNamespace

import pytest

from eval import retrieval_compare as evaluation
from src.agents import issue_history, issue_retrieval, issue_semantics
from src.agents.issue_retrieval import rank_issues


def voice():
    return {"issue_id": 1, "issue_no": "A", "title": "语音交互失效", "description": "内部原文不可外发",
            "features": {"symptoms": "语音交互失效"}, "synthetic": False}


@pytest.mark.parametrize("query", [
    "手机黑屏", "仪表盘忽然黑屏", "副驾娱乐屏黑屏", "行车记录仪黑屏", "这次没有触控失灵",
    "升级并未失败", "没有出现充电中断", "本次未见SOC跳变", "空调并没有忽冷忽热",
    "不了解具体情况，不知道当时怎么回事", "报告说语音出问题了", "读到 B1202", "冷车启动",
    "IA-C02 2025.04.2", "根因：系统内部异常",
])
def test_denied_or_ineligible_queries_do_not_call_the_provider(query):
    docs = [voice(), dict(voice(), issue_no="B", title="中控屏黑屏", features={"symptoms": "中控屏黑屏"})]
    assert not rank_issues(docs, query, {}, semantic_lookup=lambda _: pytest.fail("unexpected query"))


def test_semantics_is_advisory_masked_and_limited_to_supplied_rows():
    doc, sent = voice(), []
    def lookup(text):
        sent.append(text)
        return "语音交互失效"

    query = "联系13800138000，喊智能管家一直不理我"
    hit, = rank_issues([doc], query, {}, semantic_lookup=lookup)
    assert hit["matches"] == ["语义推测（语音交互失效）"]
    assert len(sent) == 1 and "13800138000" not in sent[0] and doc["description"] not in sent[0]
    assert not rank_issues([doc], query, {}, semantic_lookup=lambda _: "中控屏黑屏")
    assert not rank_issues([], query, {}, semantic_lookup=lookup)
    assert not rank_issues([doc], query, {"symptoms": "中控屏黑屏"}, semantic_lookup=lookup)
    assert rank_issues([doc], "语音唤醒失败", {}, semantic_lookup=lookup)
    assert len(sent) == 1 and "matches" not in doc


def test_query_gate_rejects_weak_and_ambiguous_suggestions():
    assert not issue_semantics.accept("喊管家", "语音交互失效", 0.68, 0.40)
    assert not issue_semantics.accept("喊管家", "语音交互失效", 0.85, 0.84)
    assert not issue_semantics.accept("还没去路试", "远程控车超时", 0.95, 0.72)
    assert not issue_semantics.accept("手机上显示旧的电量", "远程控车超时", 0.95, 0.72)
    assert issue_semantics.accept("APP开门一直转圈", "远程控车超时", 0.95, 0.72)
    with pytest.raises(ValueError):
        issue_semantics.unit([0] * 1024)


def test_opt_in_and_provider_outage_leave_local_search_usable(monkeypatch):
    flags = SimpleNamespace(ISSUE_VECTOR_ENABLED=False, ISSUE_SEMANTIC_ENABLED=False)
    monkeypatch.setattr(issue_history, "get_settings", lambda: flags)
    calls = []

    def offline(text):
        calls.append(text)
        raise TimeoutError

    monkeypatch.setattr(issue_semantics, "lookup", offline)
    query = "喊智能管家一直不理我"
    assert not issue_history._rank([voice()], query, {})["items"]
    assert calls == []
    flags.ISSUE_SEMANTIC_ENABLED = True
    assert not issue_history._rank([voice()], query, {})["items"]
    assert issue_history._rank([voice()], "语音唤醒失败", {})["items"][0]["issue_no"] == "A"
    assert calls == [query]


def test_holdout_integrity_and_replay():
    questions, docs, labels, baseline = evaluation.dataset()
    assert len(labels) == len(docs) == 1536 and all("scenario_code" not in d for d in docs)
    assert len(questions) == 540 and sum(q["coded"] for q in questions) == 164
    assert len({q["expected"] for q in questions if q["expected"]}) == 26
    report = json.loads((evaluation.ROOT / "retrieval_results.json").read_text())
    assert report["fixture"] == baseline["fixture"]
    assert evaluation.summarize(questions, baseline["hits"], labels) == report["arms"]["before"]
    receipt = json.loads(evaluation.RECEIPT.read_text())
    lookup = evaluation.replay(receipt, receipt["results"])
    with pytest.raises(ValueError):
        evaluation.replay(receipt, {})
    for item in (questions[0], questions[325], questions[-9]):
        query = item["query"]
        rows = [issue_retrieval._document(doc) for doc in docs]
        hits = issue_retrieval._rank_prepared(docs, rows, query, {}, 5, semantic_lookup=lookup)
        assert hits == rank_issues(docs, query, {}, semantic_lookup=lookup)


@pytest.mark.parametrize("text, expected", [
    ("仪表盘行驶中间歇性黑屏", ["cluster"]),
    ("中控正常，后排屏偶发黑屏", []),
    ("仪表盘有画面但中控黑屏", ["console"]),
    ("仪表盘正常，车机行驶中偶发黑屏", ["console"]),
    ("手机连接正常，主屏没画面", ["console"]),
])
def test_blackout_belongs_to_the_display_in_its_clause(text, expected):
    docs = [{"issue_no": "cluster", "title": "仪表黑屏"}, {"issue_no": "console", "title": "中控屏黑屏"}]
    assert [d["issue_no"] for d in rank_issues(docs, text, {})] == expected
