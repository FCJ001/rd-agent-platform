"""Verify the live interview capture without credentials, services or network."""
import json

import pytest

from eval import opencode_compare as compare


async def test_live_run_can_be_reproduced_and_tampering_is_detected():
    receipt = json.loads(compare.RECEIPT.read_text())
    stats = await compare.verify(receipt)
    assert len(receipt["rows"]) == 114
    assert sum(m["calls"] for m in stats.values()) == len(receipt["calls"]) == 160
    assert stats["C"]["hearing_correct"] == "38/38"
    assert stats["C"]["fresh"]["known_reasked"] == "0/25"
    assert all(m["exact_citation"] == "4/4" for m in stats.values())
    receipt["rows"][0]["calls"] += 1
    with pytest.raises(ValueError, match="调用"):
        await compare.verify(receipt)


def test_citation_requires_read_and_line_corresponding_to_the_event():
    event = "LOG-17 L14 09:41:13 显示服务已重连。"
    def cited(text, read=True):
        return compare.citation_correct({"scores": {"report_complete": read}, "output": {"answer": text}})

    assert cited(event + "L13 另有媒体心跳。")
    assert not cited(event, read=False)
    assert not cited(event.replace("L14", "L13") + "L14 另有媒体心跳。")
    assert not cited(event.replace("LOG-17", "LOG-11"))
    assert not cited(event.replace("L14", ""))
