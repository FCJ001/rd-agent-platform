"""Cross-session presentation preferences for the authenticated employee."""
from typing import Literal

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from src.agents.tools.injection_guard import Untrusted, untrusted_results
from src.core.deps import UserContext


Preference = Literal["先列日志行号", "先列排查建议", "使用简洁说明", "使用详细说明"]
_KEYS = {"先列日志行号": "order", "先列排查建议": "order", "使用简洁说明": "detail", "使用详细说明": "detail"}


def _employee_namespace(runtime):
    ctx = getattr(runtime, "context", None)
    if isinstance(ctx, UserContext) and ctx.user_id:
        return ("employee_preferences", "v1", ctx.user_id)
    return None


@tool
async def save_memory(content: Preference, runtime: ToolRuntime[UserContext]) -> str:
    """保存员工明确要求记住的报告偏好。content 为先列日志行号、先列排查建议、使用简洁说明或使用详细说明。"""
    namespace = _employee_namespace(runtime)
    if not namespace:
        return "无法确认当前员工。"
    if content not in _KEYS:
        return "仅支持保存报告的展示顺序和详略偏好。"
    await runtime.store.aput(namespace, _KEYS[content], {"content": content})
    return f"已记住：{content}"


@tool
@untrusted_results
async def search_memory(query: str, runtime: ToolRuntime[UserContext]) -> str:
    """读取当前员工设置的报告展示偏好。诊断历史由 search_past_diagnoses 查询。"""
    namespace = _employee_namespace(runtime)
    if not namespace:
        return "无法确认当前员工。"
    # Preferences are keyed fields. Exact lookups avoid prefix/vector recall and
    # keep case text (including the search query) out of the embedding service.
    items = []
    for key in ("order", "detail"):
        item = await runtime.store.aget(namespace, key)
        if item and _KEYS.get(item.value.get("content")) == key:
            items.append(item.value["content"])
    if not items:
        return "没有已保存的展示偏好。"
    return Untrusted("long_term_memory", "个人展示偏好：" + "、".join(items))
