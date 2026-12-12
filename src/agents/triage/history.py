"""本人当前业务线诊断与同线共享摘要。优先返回已采纳结论，回退结果保留未复核标记。"""

import json

import psycopg2

from src.core.config import get_settings
from src.core.logger import logger
from src.infra.pg_scope import apply_scope

# 可查项目维度（跨用户）的角色。未列出的角色一律降级为个人维度
PROJECT_SCOPE_ROLES = frozenset({"engineer", "business", "admin"})

SCOPE_MINE = "mine"
SCOPE_LINE = "line"

MAX_KEYWORDS = 5
MAX_LIMIT = 10

_LEVEL_ADOPTED = "adopted"
_LEVEL_UNREVIEWED = "unreviewed"


def _connect():
    s = get_settings()
    conn = psycopg2.connect(
        host=s.DB_HOST, port=s.DB_PORT,
        user=s.DB_USER, password=s.DB_PASSWORD, dbname=s.DB_NAME,
    )
    # ★ 裸连接必须先带上作用域：RLS 策略读 current_setting('app.business_line')，
    #   不设置就是"没作用域"→ 查回空集，且不报错
    apply_scope(conn)
    return conn


def _keywords(raw: str) -> list[str]:
    """把关键词串拆成检索词。逗号 / 顿号 / 空白都当分隔符。

    要求调用方传**现象名或关键词**而不是整句提问：中文没有词间空格，
    整句 ILIKE 必然匹配不到（"%上次那个黑屏的问题怎么解决的%"）。
    """
    parts: list[str] = []
    for chunk in raw.replace("，", ",").replace("、", ",").split(","):
        for token in chunk.split():
            token = token.strip()
            if len(token) >= 2:
                parts.append(token)
    # 去重保序
    seen: set[str] = set()
    out = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:MAX_KEYWORDS]


def _symptoms_for_history(json_field, line_field, scope):
    # Team search matches the same canonical labels it returns. An unregistered
    # observation cannot leak through either the output or a keyword match.
    if scope == SCOPE_MINE:
        return json_field
    return f"""(SELECT jsonb_agg(standard.name ORDER BY standard.name) FROM (
                    SELECT name FROM phenomena WHERE business_line = {line_field}
                    UNION SELECT '中控屏黑屏'
                ) standard WHERE ({json_field}) ? standard.name)"""


def _case_history(cur, likes, user_id, business_line, scope, limit, access_version):
    condition = "c.business_line IS NOT DISTINCT FROM %s"
    args = [business_line or None]
    symptoms = _symptoms_for_history("c.projection #> '{slots,symptoms,values}'", "c.business_line", scope)
    suggestion = "c.projection->>'suggestion'"
    if scope == SCOPE_MINE:
        condition += " AND c.user_id = %s AND c.access_version = %s"
        args.extend((str(user_id), access_version))
    else:
        # Older projections have no vetted public text. Their canonical symptoms
        # remain searchable while their private recommendation stays in the case.
        suggestion = "COALESCE(c.projection->>'history_suggestion', '历史排查方向需由持有人复核。')"
    suggestion = f"""CASE WHEN EXISTS (
        SELECT 1 FROM jsonb_array_elements(CASE WHEN jsonb_typeof(c.projection->'adopted_findings') = 'array'
            THEN c.projection->'adopted_findings' ELSE '[]'::jsonb END) AS f
        WHERE f->>'alignment' IS DISTINCT FROM 'in_window'
    ) THEN '历史报告引用待核对试验时间窗。' ELSE {suggestion} END"""
    cur.execute(
        f"""SELECT symptoms, suggestion, updated_at FROM (
              SELECT {symptoms} AS symptoms, {suggestion} AS suggestion, updated_at
              FROM ai_triage_cases c WHERE phase='concluded' AND {condition}
            ) history
            WHERE suggestion IS NOT NULL AND
                  (symptoms::text ILIKE ANY(%s) OR suggestion ILIKE ANY(%s))
            ORDER BY updated_at DESC LIMIT %s""", (*args, likes, likes, limit))
    return [{"confirmed_phenomena": symptoms or [], "suggestion": suggestion,
             "created_at": str(when)[:10], "adopted": None}
            for symptoms, suggestion, when in cur.fetchall()]


def _query_sync(
    keywords: list[str], user_id: str, business_line: str, scope: str,
    level: str, limit: int, access_version: int,
) -> list[dict]:
    conn = _connect()
    try:
        cur = conn.cursor()

        where = []
        params: list = []

        if scope == SCOPE_MINE:
            where.append("tir.user_id = %s")
            params.append(int(user_id))
            where.append("tir.access_version = %s")
            params.append(access_version)
        where.append("tir.business_line IS NOT DISTINCT FROM %s")
        params.append(business_line or None)

        if level == _LEVEL_ADOPTED:
            where.append("tir.adopted = true")
        else:
            # 未复核：既没被采纳也没被否决
            where.append("tir.adopted IS NULL")

        # 关键词来自 LLM 抽取，按不可信参数处理：模式占位符化，通配符拼在值里
        likes = [f"%{k}%" for k in keywords]
        symptoms = "tir.confirmed_phenomena"
        if scope == SCOPE_LINE:
            # Legacy imports used a text column. Malformed historical entries
            # must not break team retrieval or expose their free text.
            safe_json = ("CASE WHEN pg_input_is_valid(tir.confirmed_phenomena, 'jsonb') "
                         "THEN tir.confirmed_phenomena::jsonb END")
            symptoms = _symptoms_for_history(safe_json, "tir.business_line", scope)
        where.append(f"({symptoms})::text ILIKE ANY(%s)")
        params.append(likes)

        where.append("tir.primary_cause_code IS NOT NULL")

        cur.execute(
            f"""SELECT tir.id, tir.primary_cause_code, tir.primary_confidence,
                       {symptoms}, tir.total_rounds, tir.created_at,
                       tir.adopted
                FROM ai_triage_results tir
                WHERE {' AND '.join(where)}
                ORDER BY tir.primary_confidence DESC, tir.created_at DESC
                LIMIT %s""",
            (*params, limit),
        )
        rows = cur.fetchall()
        cases = (_case_history(cur, likes, user_id, business_line, scope, limit, access_version)
                 if level == _LEVEL_UNREVIEWED else [])
        cur.close()
    finally:
        conn.close()

    results = []
    for r in rows:
        try:
            phenom = json.loads(r[3]) if isinstance(r[3], str) else r[3]
        except Exception:
            phenom = r[3]
        results.append({
            "cause_code": r[1],
            "confidence": r[2] or 0.0,
            "confirmed_phenomena": phenom,
            "total_rounds": r[4],
            "created_at": str(r[5])[:10] if r[5] else "",
            "adopted": r[6],
        })
    if cases:
        return sorted(cases + results, key=lambda r: r["created_at"], reverse=True)[:limit]
    return results


async def query_past_diagnoses(
    keywords: str,
    role: str = "customer",
    user_id: str = "",
    business_line: str = "",
    scope: str = SCOPE_MINE,
    limit: int = 5,
    access_version: int = 1,
) -> dict:
    """检索历史诊断结论。返回 {items, scope, level, note}。

    scope 请求项目维度但角色不允许、或业务线未知时会降级为个人维度，
    降级原因写在 note 里（调用方应转述给用户，而不是静默给个空结果）。
    """
    import asyncio

    kws = _keywords(keywords)
    if not kws:
        return {"items": [], "scope": scope, "level": "", "note": "没有可用的检索关键词"}

    requested_scope = scope if scope in (SCOPE_MINE, SCOPE_LINE) else SCOPE_MINE
    note = ""
    effective_scope = requested_scope

    if requested_scope == SCOPE_LINE:
        if role not in PROJECT_SCOPE_ROLES:
            effective_scope = SCOPE_MINE
            note = "该项目维度的历史仅对内部角色开放，已按你本人的诊断记录检索。"
        elif not business_line:
            effective_scope = SCOPE_MINE
            note = "当前会话没有业务线归属，已按你本人的诊断记录检索。"

    if not user_id:
        return {"items": [], "scope": effective_scope, "level": "", "note": "无法确定用户身份，未检索。"}

    limit = max(1, min(limit, MAX_LIMIT))

    def _fetch(level: str) -> list[dict]:
        return _query_sync(kws, user_id, business_line, effective_scope, level, limit, access_version)

    try:
        items = await asyncio.to_thread(_fetch, _LEVEL_ADOPTED)
        level = _LEVEL_ADOPTED
        if not items:
            # 一级为空 → 降级到未复核，但必须让上层知道这批结论没经人确认
            items = await asyncio.to_thread(_fetch, _LEVEL_UNREVIEWED)
            level = _LEVEL_UNREVIEWED
    except Exception as e:
        logger.warning(f"[HISTORY] 历史诊断检索失败: {e}")
        return {"items": [], "scope": effective_scope, "level": "", "note": "检索历史记录时出错。"}

    logger.info(
        f"[HISTORY] scope={effective_scope} level={level or '-'} "
        f"keywords={kws} hits={len(items)}"
    )
    return {"items": items, "scope": effective_scope, "level": level, "note": note}


def format_past_diagnoses(result: dict) -> str:
    """把检索结果格式化成给 LLM 的文本。

    ★ 未复核那批必须带标记与提醒：口径不同（人工确认过 vs 系统当时的输出），
      混在一起说会让用户以为都是经过验证的结论。
    """
    items = result.get("items") or []
    note = result.get("note") or ""
    if not items:
        return ("未找到相关的历史诊断记录。" + (f"\n{note}" if note else ""))

    adopted = result.get("level") == "adopted"
    scope_label = "你本人的" if result.get("scope") == "mine" else "本业务线"
    lines = [f"找到 {len(items)} 条{scope_label}历史诊断："]
    if not adopted:
        lines.append("（以下记录**尚未经人工复核**，仅供参照，不要当作已验证结论）")
    if note:
        lines.append(f"（{note}）")
    lines.append("")

    for i, it in enumerate(items, 1):
        phenom = it.get("confirmed_phenomena")
        if isinstance(phenom, list):
            phenom = "、".join(str(p) for p in phenom)
        if it.get("suggestion"):
            head = f"{i}. 阶段性排查建议：{it['suggestion']}"
        else:
            head = f"{i}. 根因 {it['cause_code']}（置信度 {it['confidence']:.0%}）"
        if it.get("issue_no"):
            head += f"，关联问题单 {it['issue_no']}"
            if it.get("issue_status"):
                head += f"（{it['issue_status']}）"
        lines.append(head)
        if phenom:
            lines.append(f"   现象：{phenom}")
        if it.get("created_at"):
            lines.append(f"   时间：{it['created_at']}")
    return "\n".join(lines)
