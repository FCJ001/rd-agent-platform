"""Offline checks for the history catalogue and the public projection boundary."""

from itertools import product

import pytest

from src.utils.dtc import extract_dtc_codes


@pytest.fixture(scope="module")
def history():
    from src.agents.issue_corpus import generate_history

    return generate_history()


def test_history_has_stable_unique_observations(history):
    from src.agents.issue_corpus import generate_history

    assert len(history) >= 1200
    assert history == generate_history()
    assert len({r["domain_name"] for r in history}) == 9
    assert {r["business_line"] for r in history} == {"ev", "ia"}
    for key in ("issue_no", "title", "description"):
        assert len({r[key] for r in history}) == len(history)
    for row in history:
        assert row["synthetic"] is True and row["issue_no"].startswith("SIM-HIST-")
        assert row["status"] in {"closed", "verified"}
        assert row["model_code"] and row["sw_version"]
        observations = row["title"] + row["description"]
        for key in ("root_cause", "solution", "verification"):
            assert row[key].strip() and row[key] not in observations
        features = row["features"]
        assert set(features) <= {"symptoms", "recovery", "audio_during_blackout", "onset_context", "dtc_codes"}
        assert all(isinstance(v, str) and v.strip() for v in features.values())
        assert features["symptoms"] in observations
        assert features.get("dtc_codes") == row["dtc_snapshot"]
        assert extract_dtc_codes(observations) == extract_dtc_codes(row["dtc_snapshot"])


def test_blackouts_distinguish_sound_recovery_and_context_with_or_without_codes(history):
    cockpit = [r for r in history if r["features"]["symptoms"] == "中控屏黑屏"
               and r["domain_name"] == "智能座舱域"]
    choices = {}
    for row in cockpit:
        features = row["features"]
        key = (features["audio_during_blackout"], features["recovery"])
        choices.setdefault(key, set()).add(row["root_cause"])
    assert len(set.union(*choices.values())) >= 6
    for audio, recovery, context in product(
        ("声音连续", "声音同步中断"),
        ("重启恢复", "自行恢复", "仍未恢复"),
        ("冷车启动", "启动后", "行驶中", "充电时"),
    ):
        subset = [r for r in cockpit if r["features"]["audio_during_blackout"] == audio
                  and r["features"]["recovery"] == recovery and r["features"]["onset_context"] == context]
        assert {len(extract_dtc_codes(r["dtc_snapshot"])) for r in subset} == {0, 1, 2}
    assert any(r["domain_name"] == "OTA升级域" and r["features"]["symptoms"] == "中控屏黑屏" for r in history)


def test_extracts_reviewed_closure_without_guessing_from_description(history):
    from src.agents.issue_corpus import extract_resolution

    row = dict(history[0], description="据说是电池异常", title="其他描述")
    assert extract_resolution(row) == {
        "symptom": "中控屏黑屏",
        "root_cause": "显示合成服务缓冲区泄漏",
        "solution": row["solution"],
        "verification": row["verification"],
    }
    for invalid in ({"status": "fixing"}, {"features": {}}, {"root_cause": " "}, {"solution": None},
                    {"verification": ""}, {"features": {"symptoms": ["中控屏黑屏"]}}):
        assert extract_resolution(dict(row, **invalid)) is None


def test_seed_refuses_to_attach_knowledge_to_unmarked_rows_or_wrong_domain(history):
    from scripts.seed_issue_history import seed_values

    row = history[0]
    domains = {("ia", "智能座舱域"): 27}
    assert len(seed_values([row], domains)) == 1
    for invalid in ({"synthetic": False}, {"issue_no": "ISS-2025-00001"},
                    {"business_line": "ev"}, {"verification": ""}):
        with pytest.raises(ValueError):
            seed_values([dict(row, **invalid)], domains)


def test_projection_retracts_unavailable_records_only_in_its_requested_scope(history):
    from scripts.project_issue_graph import projection_batch

    row = dict(history[0], issue_id=71, issue_version=3, entity_version=3, revision=2)
    other = dict(row, issue_id=72)
    batch = projection_batch([row, other], "ia", [71])
    assert batch["live"] == [71]
    assert batch["ids"] == [71]
    assert batch["line"] == "ia"
    assert batch["rows"][0]["symptom_name"] == "中控屏黑屏"
    assert batch["rows"][0]["root_cause_name"] == "显示合成服务缓冲区泄漏"
    assert batch["rows"][0]["solution_name"] == row["solution"]
    assert batch["rows"][0]["revision"] == 2
    assert projection_batch([row], "ia", [])["live"] == []
    assert projection_batch([row], "ev", None)["live"] == []
    for invalid in ({"status": "open"}, {"issue_version": 2}, {"revision": 0}, {"features": {}},
                    {"verification": None}, {"issue_version": None, "entity_version": None}):
        batch = projection_batch([dict(row, **invalid)], "ia", [71])
        assert batch == {"line": "ia", "ids": [71], "live": [], "rows": []}
    # A deleted or unapproved source returns no SQL row. The explicit ID must
    # survive as the only permissible target for graph retirement.
    assert projection_batch([], "ia", [72]) == {"line": "ia", "ids": [72], "live": [], "rows": []}


def test_graph_never_copies_private_text_and_distinguishes_scoped_concepts(history):
    from scripts.project_issue_graph import projection_batch

    row = dict(history[0], issue_id=71, issue_version=3, entity_version=3, revision=2,
               synthetic=False, features={"symptoms": "机密现象", "dtc_codes": "机密工单号"},
               root_cause="机密根因", solution="机密处置", verification="机密验证", issue_no="机密工单号")
    projected = projection_batch([row], "ia", None)["rows"][0]
    assert "机密" not in str(projected)
    assert projected["root_cause_name"] is None
    assert projected["solution_name"] is None
    assert projected["symptom_name"] is None
    assert projected["synthetic"] is False
    assert projected == projection_batch([row], "ia", None)["rows"][0]
    # Even a changed synthetic entry must not publish arbitrary text.
    assert "机密" not in str(projection_batch([dict(row, synthetic=True)], "ia", None))
    other = projection_batch([dict(row, business_line="ev")], "ev", None)["rows"][0]
    assert other["root_cause_key"] != projected["root_cause_key"]


def test_human_concepts_cannot_be_decoded_via_the_labelled_fixture_graph(history):
    from scripts.project_issue_graph import projection_batch

    base = dict(history[0], issue_id=65, issue_version=0, entity_version=0, revision=1)
    human = dict(base, synthetic=False, issue_id=66)
    same_cause = dict(human, issue_id=67, solution="另一条处置")
    labels, one, two = projection_batch([base, human, same_cause], "ia", None, secret=b"offline")["rows"]
    assert one["root_cause_name"] is None
    assert one["root_cause_key"] != labels["root_cause_key"]
    assert one["root_cause_key"] == two["root_cause_key"]
    assert one["solution_key"] != two["solution_key"]


def test_noop_and_invalid_graph_selections_do_not_open_connections():
    from scripts.project_issue_graph import project_issues

    assert project_issues([]) == {"projected": 0, "retired_nodes": 0}
    for ids in ([0], [-1], [True], [1, None]):
        with pytest.raises(ValueError):
            project_issues(ids)
