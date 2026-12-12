import pytest
from pydantic import ValidationError

from src.agents.report.timing import IncidentWindow, correlate, has_ambiguous_days


WINDOW = {"trial_id": "台架17", "start": "2026-12-04T01:41:10+00:00", "end": "2026-12-04T01:41:15+00:00"}
CLOCK = {"trial_id": "台架17", "utc_offset_minutes": 480, "log_date": "2026-12-04", "correction_seconds": 0}


@pytest.mark.parametrize(("line", "changes", "expected"), [
    ("09:41:13 显示服务重连", {}, "in_window"),
    ("10:05:13 显示服务重连", {}, "outside_window"),
    ("[09:41:10] 媒体进程心跳", {}, "in_window"),
    ("[09:41:15.001] 媒体进程心跳", {}, "outside_window"),
    ("09:41:08 媒体进程心跳", {"correction_seconds": 2}, "in_window"),
    ("09:41:15 媒体进程心跳", {"trial_id": "另一台架"}, "other_trial"),
    ("09:41:13 显示服务重连", {"correction_seconds": None}, "unverified"),
    ("09:41:13 显示服务重连", {"log_date": None}, "missing_date"),
    ("09:41:13 显示服务重连", {"ambiguous_days": True}, "missing_date"),
    ("转述 09:41:13 显示服务重连", {}, "missing_time"),
    ("25:41:13 显示服务重连", {}, "missing_time"),
    ("09:41:12+07:60 显示服务重连", {}, "missing_time"),
    ("2026-12-04T01:41:13-00:00 显示服务重连", {}, "in_window"),
    ("2026-12-04T01:41:15Z 显示服务重连", {"log_date": None}, "in_window"),
    ("2026-12-03T23:41:15-02:00 显示服务重连", {"ambiguous_days": True}, "in_window"),
])
def test_report_time_alignment(line, changes, expected):
    assert correlate(line, WINDOW, {**CLOCK, **changes})[0] == expected


def test_unverified_clock_and_cross_midnight():
    assert correlate("09:41:13 显示服务重连", WINDOW, None) == ("unverified", None)
    assert has_ambiguous_days("23:59:59 已开始\n00:00:01 显示服务重连")
    assert has_ambiguous_days("2026-12-04 23:59:59 已开始\n00:00:01 显示服务重连")
    assert not has_ambiguous_days("09:41:12 媒体进程心跳\n09:41:13 显示服务重连")
    assert not has_ambiguous_days("2026-12-04 23:59:59 已开始\n2026-12-05 00:00:01 显示服务重连")
    with pytest.raises(ValidationError):
        IncidentWindow.model_validate({**WINDOW, "start": "2026-12-04T01:41:00"})
    with pytest.raises(ValidationError):
        IncidentWindow.model_validate({**WINDOW, "start": "2026-12-05T01:41:00Z"})
