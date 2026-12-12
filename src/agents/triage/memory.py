"""旧版诊断记忆兼容入口。案件结论由 PostgreSQL 保存，个人记忆只保存展示偏好。"""


async def save_diagnosis_memory(state, thread_id: str) -> None:
    """兼容旧调用；带案件事实的记录已经通过分诊持久化步骤保存。"""
    return None
