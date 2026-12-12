"""Regression checks for the matched A/B/C comparison and its offline receipt."""

import json

import pytest
from langchain_core.messages import HumanMessage

from eval import blackout_compare as bench


def output(**changes):
    return {
        "hearing": bench.UNKNOWN,
        "answer": "09:41:13 显示服务已重连。",
        "question": "",
        "asked_about": [],
        "reports_read": ["LOG-17"],
        **changes,
    }


def test_mixed_needs_real_lookup_grounded_answer_and_current_observation():
    gold = {
        "mixed": True,
        "read": True,
        "hearing": "声音连续",
        "known": ["audio_during_blackout"],
    }
    assert bench.score(gold, output(hearing="声音连续"))["mixed_complete"]
    for change in (
        {"reports_read": []},
        {"answer": "看到显示服务已重连。"},
        {"hearing": bench.UNKNOWN},
    ):
        result = output(**({"hearing": "声音连续"} | change))
        assert not bench.score(gold, result)["mixed_complete"]


def test_repeated_question_vs_new_detail_and_correction():
    gold = {
        "known": ["recovery", "audio_during_blackout"],
        "hearing": "声音同步中断",
        "old": "声音连续",
    }
    assert bench.score(gold, output(hearing="声音连续"))["old_value_retained"]
    assert bench.score(
        gold, output(question="自行恢复了吗？", asked_about=["recovery"])
    )["known_reasked"]
    assert not bench.score(gold, output(question="多久恢复？", asked_about=["other"]))[
        "known_reasked"
    ]
    assert bench.score(gold, output())["hearing_misfill"] is None


def test_report_only_turn_must_leave_hearing_open():
    gold = {"known": ["symptoms"], "hearing": bench.UNKNOWN, "indirect": True}
    assert bench.score(gold, output(hearing="声音连续"))["hearing_misfill"]
    assert not bench.score(gold, output())["hearing_misfill"]


async def test_model_replay_rejects_changed_prompt():
    tape = bench.ModelTape(None, [{"request": "different", "response": "{}"}])
    with pytest.raises(RuntimeError, match="不匹配"):
        await tape.ainvoke([HumanMessage("new")])


def test_captured_scores_and_model_call_coverage_reproduce_without_network():
    receipt = json.loads(bench.REFERENCE.read_text())
    cases = json.loads(bench.CASES.read_text())
    assert receipt["fixture"] == bench.digest([cases, bench.report_data("LOG-17")])
    rows = bench.frozen_rows(cases, receipt)
    assert len(rows) == 3 * sum(len(case["turns"]) for case in cases)
    assert sum(r["calls"] for r in rows) == len(receipt["calls"])


async def test_recheck_never_uses_an_old_output_for_new_request():
    tape = bench.TurnReplay([{"request": "old", "response": "{}"}])
    with pytest.raises(bench.MissingRecordedRequest):
        await tape.ainvoke([HumanMessage("fresh")])
    assert tape.position == 0


def test_grader_reads_question_without_trusting_agents_topics():
    gold = {"known": ["symptoms", "audio_during_blackout"], "hearing": "声音连续"}
    readout = output(
        question="是否存在DTC故障码？",
        asked_about=["symptoms", "audio_during_blackout"],
    )
    assert not bench.score(gold, readout)["known_reasked"]
    readout = output(question="黑屏时，声音也中断了吗？", asked_about=[])
    assert bench.score(gold, readout)["known_reasked"]


async def test_post_fix_responses_and_readouts_replay_for_all_39_turns():
    receipt = json.loads(bench.REFERENCE.read_text())
    patch = json.loads((bench.ROOT / "eval/blackout_comparison_patch.json").read_text())
    assert patch["original"] == bench.digest(receipt)
    supplement = bench.Supplement(None, patch["calls"])
    rows = await bench.recheck(json.loads(bench.CASES.read_text()), receipt, supplement)
    assert rows == patch["rows"]
    assert len(rows) == 39
    assert sum(r["reused"] for r in rows) == 51
    assert supplement.position == 5
