"""Correlate a logged event with the employee's incident using an explicit clock mapping."""
import re
from datetime import date, datetime, time, timedelta, timezone

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator


class IncidentWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    trial_id: str = Field(min_length=1, max_length=64)
    start: AwareDatetime
    end: AwareDatetime

    @field_validator("start", "end", mode="before")
    @classmethod
    def explicit_timestamp(cls, value):
        if not isinstance(value, datetime) and (
            not isinstance(value, str) or not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:[0-5]\d)", value)
        ):
            raise ValueError("请使用含日期和时区的 RFC 3339 时间")
        return value

    @field_validator("start", "end")
    @classmethod
    def utc(cls, value):
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start:
            raise ValueError("故障结束时间早于开始时间")
        return self


class SourceClock(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    trial_id: str = Field(min_length=1, max_length=64)
    # Used only for rows with no date or zone in the source.
    log_date: date | None = None
    utc_offset_minutes: int = Field(ge=-840, le=840, strict=True)
    # Reference clock = report timestamp + signed correction. Null means unverified.
    correction_seconds: int | None = Field(default=None, ge=-86400, le=86400, strict=True)


class ReportTiming(BaseModel):
    model_config = ConfigDict(extra="forbid")
    incident: IncidentWindow
    clock: SourceClock
    expected_timing_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


# A timestamp has to be at the start of the original line. A time mentioned
# inside an explanation or a copied message is not the event's source timestamp.
_STAMP = re.compile(
    r"^\s*\[?(?:(?P<day>\d{4}-\d{2}-\d{2})[T ])?"
    r"(?P<clock>\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)(?P<zone>Z|[+-]\d{2}:\d{2})?(?=\]|\s|$)"
)


def has_ambiguous_days(text):
    """A backward jump in a time-only log needs dates to disambiguate its rows."""
    previous = ""
    dates_seen = set()
    time_only = False
    for line in text.splitlines():
        stamp = _STAMP.match(line)
        if not stamp:
            continue
        if stamp["day"]:
            dates_seen.add(stamp["day"])
            continue
        time_only = True
        clock = stamp["clock"][:8]
        if previous and clock < previous:
            return True
        previous = clock
    return time_only and bool(dates_seen)


def correlate(quote, window, source):
    if not window or not source:
        return "unverified", None
    if window["trial_id"] != source["trial_id"]:
        return "other_trial", None
    if source.get("correction_seconds") is None:
        return "unverified", None
    stamp = _STAMP.match(quote or "")
    if not stamp:
        return "missing_time", None
    day = stamp["day"] or source.get("log_date")
    if not day or (not stamp["day"] and source.get("ambiguous_days")):
        return "missing_date", None
    zone = stamp["zone"] or ""
    if zone not in ("", "Z") and (int(zone[4:]) >= 60 or int(zone[1:3]) >= 24):
        return "missing_time", None
    try:
        reading = time.fromisoformat(stamp["clock"].replace(",", ".") + zone)
        if reading.tzinfo is None:
            reading = reading.replace(tzinfo=timezone(timedelta(minutes=source["utc_offset_minutes"])))
        event = (datetime.combine(date.fromisoformat(day), reading).astimezone(timezone.utc)
                 + timedelta(seconds=source["correction_seconds"]))
        inside = datetime.fromisoformat(window["start"]) <= event <= datetime.fromisoformat(window["end"])
    except (ValueError, OverflowError):
        return "missing_time", None
    return ("in_window" if inside else "outside_window"), event.isoformat()


def describe_alignment(summary, findings, window, source):
    labels = {"unverified": "待核对时钟", "in_window": "故障窗内，可由工程师核对采纳",
              "outside_window": "故障窗外", "other_trial": "其他试验",
              "missing_time": "原文缺少有效时刻", "missing_date": "原文日期待核对"}
    lines = []
    for finding in findings:
        status, _ = correlate(finding["quote"], window, source)
        lines.append(f"L{finding['line_start']} {labels[status]}")
    return summary + ("\n解读时的试验时间核对：" + "；".join(lines) if lines else "")
