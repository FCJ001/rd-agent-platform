# ============================================================
# SSE 步骤级事件测试（step 帧 = 节点完成事件）
#
# 锁住的契约：
#   1. _stream_turn_frames 双模式流：token 帧不变，updates 事件 → step 帧
#   2. "__interrupt__" 更新不发 step 帧（挂起不是进度）
#   3. 未映射节点原样透传 node 名（新节点接入零改动）
# ============================================================

import json

from src.api.routers.chat import _stream_turn_frames


class _MsgChunk:
    def __init__(self, content):
        self.content = content


class _FakeStreamAgent:
    """模拟 stream_mode=["messages","updates"] 的输出形态：(mode, payload)。"""

    def __init__(self, chunks):
        self._chunks = chunks
        self.last_kwargs = None

    async def astream(self, payload, config=None, context=None, stream_mode=None):
        self.last_kwargs = {"stream_mode": stream_mode}
        for c in self._chunks:
            yield c


async def _frames(agent):
    out = []
    async for frame in _stream_turn_frames(agent, {"messages": []}, {}, None):
        out.append(json.loads(frame[len("data: "):]))
    return out


async def test_step_frames_interleaved_with_tokens():
    agent = _FakeStreamAgent([
        ("messages", (_MsgChunk("诊断"), {})),
        ("updates", {"supervisor": {"active_task": None}}),
        ("messages", (_MsgChunk("结论"), {})),
        ("updates", {"triage": {"phase": "query"}}),
    ])
    frames = await _frames(agent)
    assert agent.last_kwargs["stream_mode"] == ["messages", "updates"]
    toks = [f for f in frames if f["type"] == "token"]
    steps = [f for f in frames if f["type"] == "step"]
    assert [t["content"] for t in toks] == ["诊断", "结论"]
    assert [s["node"] for s in steps] == ["supervisor", "triage"]
    assert steps[0]["label"] == "意图路由"
    assert steps[1]["label"] == "故障诊断"


async def test_interrupt_update_not_a_step():
    agent = _FakeStreamAgent([
        ("updates", {"__interrupt__": ("triage_followup",)}),
    ])
    frames = await _frames(agent)
    assert frames == []   # 挂起不是进度，追问文本由快照补推（既有机制）


async def test_unknown_node_passes_through():
    agent = _FakeStreamAgent([("updates", {"future_worker": {}})])
    frames = await _frames(agent)
    assert frames == [{"type": "step", "node": "future_worker", "label": "future_worker"}]


async def test_non_tuple_chunk_ignored():
    """旧形态/异常形态的 chunk 静默跳过，不炸流。"""
    agent = _FakeStreamAgent([_MsgChunk("裸 chunk"), ("messages", None)])
    frames = await _frames(agent)
    assert frames == []
