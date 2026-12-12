"""History ranking is offline, limited to supplied tickets and independent of outcomes."""

import math

import pytest

from src.agents import issue_retrieval as retrieval
from src.agents.issue_retrieval import VECTOR_DIM, document_vector, query_vector, rank_issues


def blackout(no, cause, audio="声音连续", recovery="重启恢复", **fields):
    features = {"symptoms": "中控屏黑屏", "recovery": recovery, "onset_context": "行驶中"}
    if audio:
        features["audio_during_blackout"] = audio
    return {
        "issue_no": no, "title": "中控屏黑屏", "description": "", "features": features,
        "root_cause": cause, "solution": "历史处置", "verification": "历史复测", **fields,
    }


def test_semantic_recall_crosses_wording_without_retrieving_other_screen_faults():
    docs = [blackout("A", "显示链路"), {"issue_no": "B", "title": "中控屏触控失灵"}]
    hits = rank_issues(docs, "大屏一片漆黑", {})
    assert [hit["issue_no"] for hit in hits] == ["A"]
    assert "中控屏黑屏" in "".join(hits[0]["matches"])
    assert "score" not in docs[0]


def test_bm25_retrieves_unregistered_terms_and_prefers_specific_wording():
    docs = [
        {"issue_no": "A", "title": "后备厢卡扣松动"},
        {"issue_no": "B", "title": "后备厢卡扣异响"},
        {"issue_no": "C", "title": "冷车启动出现异响"},
    ]
    hits = rank_issues(docs, "后备厢卡扣异响", {})
    assert hits[0]["issue_no"] == "B"
    assert hits[0]["matches"]
    assert "C" not in [hit["issue_no"] for hit in hits]


@pytest.mark.parametrize("audio,opposite", [("声音连续", "声音同步中断"), ("声音同步中断", "声音连续")])
def test_hearing_match_beats_missing_then_contradiction_even_when_title_matches(audio, opposite):
    docs = [
        blackout("A", "一", opposite, title=f"行驶中中控屏黑屏，{audio}"),
        blackout("B", "二", None),
        blackout("C", "三", audio),
    ]
    query = f"行驶中中控屏黑屏，{audio}"
    hits = rank_issues(docs, query, {"symptoms": "中控屏黑屏", "audio_during_blackout": audio})
    assert [hit["issue_no"] for hit in hits] == ["C", "B", "A"]
    assert audio in "".join(hits[0]["matches"])
    assert opposite in "".join(hits[-1]["differences"])


def test_diversity_prevents_clones_from_hiding_other_consistent_causes():
    docs = [
        blackout(f"A{i}", "显示链路", title=f"IA-C0{i} 中控屏黑屏") for i in range(10)
    ] + [
        blackout("B", "主机", "声音同步中断"),
        blackout("C", "唤醒", recovery="自行恢复"),
        blackout("D", "背光", recovery="仍未恢复"),
    ]
    general = rank_issues(docs, "中控屏黑屏", {})
    assert len(general) == 5
    assert len({hit["root_cause"] for hit in general}) == 4
    heard = rank_issues(docs, "黑屏", {"audio_during_blackout": "声音连续"})
    assert {hit["root_cause"] for hit in heard} == {"背光", "显示链路", "唤醒"}
    rebooted = rank_issues(docs, "黑屏", {"recovery": "重启恢复"})
    assert {hit["root_cause"] for hit in rebooted} == {"显示链路", "主机"}
    assert rebooted == rank_issues(docs[::-1], "黑屏", {"recovery": "重启恢复"})


def test_structured_rerank_compares_dtc_context_vehicle_and_version():
    docs = [
        blackout("A", "一", model_code="IA-C02", sw_version="2025.02.30", dtc_snapshot="U0188"),
        blackout("B", "二", model_code="IA-C01", sw_version="2025.02.3", dtc_snapshot="U0184, B1101"),
        blackout("C", "三", model_code="IA-C01", sw_version="2025.02.3", dtc_snapshot="B1101"),
    ]
    docs[2]["features"]["onset_context"] = "冷车启动"
    hits = rank_issues(docs, "IA-C01 2025.02.3 黑屏", {"dtc_codes": "b1101,U0155", "onset_context": "行驶中"})
    assert [hit["issue_no"] for hit in hits] == ["B", "C", "A"]
    for fact in ("B1101", "行驶中", "IA-C01", "2025.02.3"):
        assert fact in "".join(hits[0]["matches"])
    assert "冷车启动" in "".join(hits[1]["differences"])
    for fact in ("U0188", "IA-C02", "2025.02.30"):
        assert fact in "".join(hits[-1]["differences"])


def test_dtc_only_recall_is_exact_and_scan_clear_is_not_a_code():
    docs = [blackout("A", "一", dtc_snapshot="P0A7F"), blackout("B", "二", dtc_snapshot="P0A7F1")]
    assert [h["issue_no"] for h in rank_issues(docs, "故障码 p0a7f", {})] == ["A"]
    assert not rank_issues(docs, "", {"dtc_codes": "已扫描且未发现故障码"})


@pytest.mark.parametrize("query", ["", "行驶中", "重启恢复", "故障问题", "IA-C01 2025.02.3", "刹车片严重磨损"])
def test_no_unrelated_recommendations_for_missing_or_unrelated_symptoms(query):
    docs = [blackout("A", "一", model_code="IA-C01", sw_version="2025.02.3")]
    assert rank_issues(docs, query, {}) == []


def test_outcomes_cannot_change_recall_or_similarity_even_inside_unknown_feature_fields():
    row = {"issue_no": "X", "title": "车门异响", "description": "路试复现"}
    extra = {"root_cause": "中控屏黑屏", "solution": "重启恢复", "verification": "声音连续"}
    amended = {**row, **extra, "features": extra, "description": "路试复现。根因：中控屏黑屏"}
    assert document_vector(row) == document_vector(amended)
    assert not rank_issues([amended], "黑屏", {})
    assert not rank_issues([blackout("A", "一")], "车门异响。处置：中控屏黑屏", extra)


def test_milvus_cosines_match_local_scores_and_cannot_add_rows_or_promote_unrelated_hits():
    docs = [
        blackout("A", "一"), blackout("B", "二", "声音同步中断"),
        {"issue_no": "C", "title": "加速抖动"},
    ]
    query, features = "中控屏黑屏", {"audio_during_blackout": "声音同步中断"}
    vec = query_vector(query, features)
    assert len(vec) == VECTOR_DIM and math.isclose(math.hypot(*vec), 1)
    scores = {doc["issue_no"]: math.sumprod(vec, document_vector(doc)) for doc in docs}
    scores.update({"OUTSIDE": 1.0, "C": 1.0})
    local = rank_issues(docs, query, features)
    assert [h["issue_no"] for h in local] == ["B", "A"]
    assert rank_issues(docs, query, features, vector_scores=scores) == local
    assert rank_issues(docs, query, features, limit=1) == local[:1]
    assert not rank_issues(docs, query, features, limit=0)


@pytest.mark.parametrize("query", ["没有出现中控屏黑屏", "不是黑屏", "仪表盘黑屏", "重启后恢复", "行车途中"])
def test_denial_other_display_or_context_alone_does_not_recall_a_console_blackout(query):
    row = blackout("A", "一", description="行车途中复现，重启后恢复")
    assert not rank_issues([row], query, {})


def test_negated_blackout_does_not_hide_a_second_confirmed_symptom():
    docs = [blackout("A", "一"), {"issue_no": "B", "title": "中控屏触控失灵"}]
    hits = rank_issues(docs, "没黑屏，是中控屏触控失灵", {})
    assert [r["issue_no"] for r in hits] == ["B"]


@pytest.mark.parametrize("text", ["据报告声音同步中断", "日志显示音乐还在播", "同事说声音连续", "没注意声音是否中断"])
def test_indirect_hearing_does_not_bias_either_recall_channel(text):
    docs = [blackout("A", "一"), blackout("B", "二", "声音同步中断")]
    base = rank_issues(docs, "黑屏", {})
    assert rank_issues(docs, "黑屏，" + text, {}) == base


def test_canonical_and_reported_aliases_can_be_compared_in_structured_symptoms():
    doc = blackout("A", "显示")
    assert rank_issues([doc], "", {"symptoms": "黑屏"})[0]["issue_no"] == "A"
    matches = rank_issues([doc], "屏幕突然灭了，声音还在", {})[0]["matches"]
    assert "中控屏黑屏" in "".join(matches)
    assert "声音连续" in "".join(matches)


def test_unknown_symptom_can_match_legacy_text_without_a_feature_tag():
    hits = rank_issues([{"issue_no": "A", "title": "后排车窗卡滞"}], "", {"symptoms": "车窗卡滞"})
    assert [hit["issue_no"] for hit in hits] == ["A"]


def test_diversity_does_not_promote_a_contradictory_recovery_over_full_matches():
    docs = [blackout(f"A{i}", "同一根因") for i in range(8)] + [
        blackout("B", "不同根因", recovery="仍未恢复", title="行驶中中控屏黑屏")
    ]
    hits = rank_issues(docs, "行驶中中控屏黑屏，声音连续，重启恢复", {})
    assert len(hits) == 5
    assert all(not row["differences"] for row in hits)


def test_partial_code_overlap_identifies_which_code_was_not_recorded():
    docs = [blackout("A", "一", dtc_snapshot="B1101,U0100")]
    hit, = rank_issues(docs, "黑屏", {"dtc_codes": "B1101,U1000"})
    assert "B1101" in "".join(hit["matches"])
    assert "U1000" in "".join(hit["differences"])


def test_vector_only_and_bm25_only_candidates_can_both_enter_the_reranker():
    semantic = blackout("A", "显示链路")
    literal = blackout("B", "背光", title="大屏一片漆黑")
    hits = rank_issues([semantic, literal], "大屏一片漆黑", {}, vector_scores={"A": 0.95})
    assert {h["issue_no"] for h in hits} == {"A", "B"}
    lexical = rank_issues([semantic, literal], "大屏一片漆黑", {}, vector_scores={})
    assert [h["issue_no"] for h in lexical] == ["B"]


def test_cold_start_is_more_specific_than_the_generic_startup_context():
    cold = blackout("B", "一")
    cold["features"]["onset_context"] = "冷车启动"
    generic = blackout("A", "二")
    generic["features"]["onset_context"] = "启动后"
    hits = rank_issues([generic, cold], "冷车启动后中控屏黑屏", {})
    assert hits[0]["issue_no"] == "B"
    assert "冷车启动" in "".join(hits[0]["matches"])


def test_reuse_parse_only_for_current_observations_and_recompute_visible_ranking():
    retrieval._parse_fields.cache_clear()
    a = blackout("A", "旧结论")
    b = blackout("B", "其他责任域", audio="声音同步中断")
    rank_issues([a, b], "黑屏", {})
    # A smaller scope and a knowledge revision must affect the very next response.
    a.update(root_cause="新结论", revision=2)
    hits = rank_issues([a], "黑屏", {})
    assert retrieval._parse_fields.cache_info().hits == 1
    assert [h["root_cause"] for h in hits] == ["新结论"]
    assert hits == retrieval._rank_prepared([a], [retrieval._document(a)], "黑屏", {}, 5)
    a["features"]["audio_during_blackout"] = "声音同步中断"
    hit, = rank_issues([a], "黑屏，音乐停了", {})
    assert "声音同步中断" in "".join(hit["matches"])
    a.update(title="空调不制冷", features={})
    assert not rank_issues([a], "黑屏", {})
    assert not rank_issues([], "空调不制冷", {})


@pytest.mark.parametrize("description", ["联系13800138000", "车架号LSV12345678901234", "a@example.org", "长" * 1025])
def test_sensitive_or_large_descriptions_are_scored_without_caching(description):
    retrieval._parse_fields.cache_clear()
    doc = blackout("A", "测试", description=description)
    assert rank_issues([doc], "黑屏", {})
    assert retrieval._parse_fields.cache_info().currsize == 0
