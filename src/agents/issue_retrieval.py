"""Offline hybrid ranking over a caller-authorized snapshot of closed issues.

The same normalized concept vectors can be indexed with COSINE in Milvus.
Only observations enter either recall channel. Outcome text is never embedded.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
from hashlib import blake2s

from src.agents.observation_patterns import DENIED, OTHER_DISPLAY
from src.utils.dtc import extract_dtc_codes
from src.utils.mask import mask_free_text

VECTOR_DIM = 256
_CLEAR = "已扫描且未发现故障码"
# Label and relative importance in the structured comparison. Unknown evidence
# contributes no agreement or contradiction. Symptom or DTC anchors are required.
_FIELDS = {
    "symptoms": ("现象", 4),
    "audio_during_blackout": ("黑屏时听感", 4),
    "recovery": ("恢复方式", 3),
    "onset_context": ("工况", 1.5),
    "dtc_codes": ("故障码", 4),
    "model_code": ("车型", 1),
    "sw_version": ("软件版本", 1),
}
# Dimensions encode observable concepts, never a cause/scenario identifier.
# Rebuild materialized vectors after changing this vocabulary or its weights.
_ALIASES = {
    "中控屏黑屏": r"(?<!仪表)(?<!仪表盘)(?<!仪表屏)黑屏|一片漆黑|(?:中控屏?|车机|屏幕|显示屏|大屏|主屏)[^，,。；;]{0,10}(?:全黑|变黑|不亮|没亮|黑了|无显示|没[有了]?画面|无画面|熄灭|灭了|看不到|画面.{0,4}没了)",
    "中控屏触控失灵": r"触控失灵|触摸失效|触屏失灵|屏.{0,5}(?:点不动|点了没反应)",
    "语音交互失效": r"语音.{0,8}(?:无响应|没反应|失效|唤不醒|唤醒失败)",
    "ADAS功能受限提示": r"(?:ADAS|辅助驾驶).{0,5}(?:受限|不可用)",
    "ACC跟车异常": r"(?:ACC|自适应巡航|跟车).{0,8}(?:异常|突变|退出|急减速)",
    "远程控车超时": r"远程.{0,8}(?:超时|无响应|没反应)",
    "车辆状态更新延迟": r"(?:车况|车辆状态).{0,5}(?:延迟|不更新|不同步)",
    "OTA升级失败": r"(?:OTA|升级).{0,8}(?:失败|卡住|卡在|回滚)",
    "版本号显示异常": r"版本号.{0,5}(?:异常|不对|错误)",
    "SOC跳变": r"(?:SOC|电量).{0,5}(?:跳变|突降|骤降|突然掉)",
    "满电续航显示下降": r"续航.{0,6}(?:下降|衰减|缩水|变短|减少)",
    "加速抖动": r"(?:加速|踩电门).{0,4}(?:抖|顿挫)",
    "滑行啸叫声": r"滑行.{0,4}(?:啸叫|尖叫|异响)",
    "充电中止": r"(?:充电|快充|慢充).{0,5}(?:中止|停止|中断|断开)|充到.{0,5}就停",
    "充电速度低于预期": r"(?:充电|快充).{0,5}(?:低于|慢|变慢|功率低)",
    "空调不制冷": r"空调.{0,4}(?:不制冷|不凉|没冷气|只吹热风)",
    "空调出风温度波动": r"(?:空调|出风).{0,5}(?:忽冷忽热|温度波动)",
    "能量回收异常": r"(?:动能|能量|制动)回收.{0,4}(?:异常|失效|减弱)",
    "驾驶模式切换失败": r"驾驶模式.{0,4}(?:失败|切不了|无法切换)",
    "仪表黑屏": r"仪表[盘屏]?黑屏",
}
_SYMPTOMS = {name: re.compile(pattern) for name, pattern in _ALIASES.items()}
_OBSERVATIONS = {
    "audio_during_blackout": {
        "声音连续": r"(?:音乐|声音|音频|音响|收音机|歌曲)[^，,。；;]{0,6}(?:没(?:有)?(?:中)?断|连续|正常|还在[放播响]?|一直在播?放|继续播放|接着.{0,2}响)|还能听[到见](?:歌|音乐|声音)",
        "声音同步中断": r"(?:音乐|声音|音频|音响|收音机|歌曲)(?:也|同步|同时|跟着|一起)?(?:中断|断了|停了|没了|消失|不响)|声画同步中断",
    },
    "recovery": {
        "重启恢复": r"(?:重启|重新启动)(?:车机|系统|主机)?(?:后|才|就|后才|后就)?(?:恢复|正常|好了|有画面|有图像)",
        "自行恢复": r"(?:自行|自动|自己)(?:就|又|慢慢)?(?:恢复|好了|亮了|正常|回来)",
        "仍未恢复": r"(?:仍|一直)?(?:未|没|没有|不)恢复",
    },
    "onset_context": {
        "行驶中": r"行驶[中时]|行车途中|开车[时中]",
        "冷车启动": r"冷车启动|冷启动",
        "启动后": r"(?<!冷车)(?<!冷)启动后",
        "充电时": r"充电时|充电中(?!断|止)",
    },
}
_METADATA = {
    "model_code": re.compile(r"(?<![A-Z0-9])(?:IA|EV)-[A-Z]\d+(?![A-Z0-9])"),
    "sw_version": re.compile(r"(?<![\d.])\d+\.\d+\.\d+(?![\d.])"),
}
_OUTCOME = re.compile(r"(?:根因|原因分析|解决方案|处置(?:措施)?|修复方案|验证(?:结果)?|复测结果|ROOT_CAUSE|SOLUTION|VERIFICATION)\s*[:：]")
_TOKEN = re.compile(r"[\u3400-\u9fff]+|[A-Z0-9]+(?:[-._][A-Z0-9]+)*")
_GENERIC = re.compile("|".join(
    [pattern for choices in _OBSERVATIONS.values() for pattern in choices.values()]
    + [_CLEAR, r"(?:未|没(?:有)?|尚未)(?:采集|扫(?:描)?|读取|检查)(?:过)?(?:故障码|DTC)?",
       r"故障码|故障|问题|异常|出现|车辆|中控屏?|车机|历史|工单|显示|恢复|听感"]
))
_UNCERTAIN = re.compile(r"日志|心跳|听说|报告|同事|推测|好像|可能|不确定|没注意|记不清|不知道|是否|无法确认")
_AUDIO = re.compile(r"声音|音乐|音频|音响|听感")
_KNOWN = list(_SYMPTOMS) + [name for values in _OBSERVATIONS.values() for name in values] + [_CLEAR]
_DIMENSIONS = {name: i for i, name in enumerate(_KNOWN)}


@dataclass
class _Observation:
    text: str
    facts: dict[str, set[str]]
    terms: Counter[str]

    @cached_property
    def vector(self):
        # Only materialize the local vector for candidates that need it.
        return _vector(self.facts)


def _tokens(text):
    """Overlapping Chinese bigrams, keeping versions, model names and DTCs intact."""
    for part in _TOKEN.findall(text):
        if part.isascii():
            if len(part) > 1:
                yield part
        else:
            for i in range(len(part) - 1):
                yield part[i:i + 2]


def _symptoms(text):
    if text in _SYMPTOMS:
        return {text}
    primary = OTHER_DISPLAY.sub(" ", text)
    names = {name for name, pattern in _SYMPTOMS.items() if pattern.search(primary)}
    if any(m[0].startswith("仪表") for m in OTHER_DISPLAY.finditer(text)):
        names.add("仪表黑屏")
    return names


def _observe(text, features):
    text = _OUTCOME.split(text.upper(), maxsplit=1)[0]
    text = DENIED.sub(" ", text)
    facts = {}
    for field in _FIELDS:
        raw = str(features.get(field) or "").upper()
        if raw:
            facts[field] = {v.strip() for v in re.split(r"[,，、]", raw) if v.strip()}
    # Reported/instrumental audio is not a driver's hearing observation. It must
    # not become a lexical tie-breaker even if the structured channel ignores it.
    observed = text
    if _UNCERTAIN.search(text):
        text = " ".join(clause for clause in re.split(r"[,，。；;\n]", text)
                        if not (_UNCERTAIN.search(clause) and _AUDIO.search(clause)))
    terms = Counter(_tokens(" ".join([text, *(v for values in facts.values() for v in values)])))
    if facts.get("symptoms"):
        facts["symptoms"] = set().union(*(_symptoms(s) or {s} for s in facts["symptoms"]))
    else:
        facts["symptoms"] = _symptoms(observed)
    if not _UNCERTAIN.search(text):
        for field, choices in _OBSERVATIONS.items():
            if not facts.get(field):
                found = {v for v, pattern in choices.items() if re.search(pattern, text)}
                if len(found) == 1:
                    facts[field] = found
        if not facts.get("dtc_codes"):
            facts["dtc_codes"] = set(extract_dtc_codes(text))
    for field, pattern in _METADATA.items():
        if not facts.get(field):
            facts[field] = set(pattern.findall(text))
    return _Observation(text, {k: v for k, v in facts.items() if v}, terms)


def _document_inputs(doc):
    features = dict(doc.get("features") or {})
    for field in _METADATA:
        if doc.get(field):
            features[field] = doc[field]
    if doc.get("dtc_snapshot") and not features.get("dtc_codes"):
        features["dtc_codes"] = ",".join(extract_dtc_codes(str(doc["dtc_snapshot"]).upper()))
    return f"{doc.get('title') or ''} {doc.get('description') or ''}", features


def _document(doc):
    return _observe(*_document_inputs(doc))


# Skip long free text and possible phone numbers, VINs and email addresses.
# These records still participate in ranking, without process-wide retention.
_PRIVATE_OR_LONG_ID = re.compile(r"@|[A-Za-z\d]{11}")


@lru_cache(maxsize=2048)
def _parse_fields(text, fields):
    return _observe(text, dict(fields))


def _prepared_document(doc):
    """Reuse only the pure observation transform, never a grant or a search result."""
    text, features = _document_inputs(doc)
    fields = tuple((k, str(features[k])) for k in _FIELDS if features.get(k))
    if len(text) > 1024:
        return _observe(text, features)
    values = " ".join(v for _, v in fields)
    if len(values) > 512 or _PRIVATE_OR_LONG_ID.search(text) or _PRIVATE_OR_LONG_ID.search(values):
        return _observe(text, features)
    return _parse_fields(text, fields)


def _vector(facts):
    """Weighted concept dimensions, with a stable feature hash for open vocabularies."""
    vec = [0.0] * VECTOR_DIM
    for field, values in facts.items():
        weight = math.sqrt(_FIELDS[field][1] / len(values))
        for value in values:
            index = _DIMENSIONS.get(value)
            if index is None:
                digest = blake2s(f"{field}/{value}".encode(), digest_size=4).digest()
                index = 64 + int.from_bytes(digest, "big") % (VECTOR_DIM - 64)
            vec[index] += weight
    norm = math.hypot(*vec)
    return [v / norm for v in vec] if norm else vec


def query_vector(query: str, features: dict[str, str]) -> list[float]:
    return _vector(_observe(query, features).facts)


def document_vector(document: dict) -> list[float]:
    return _vector(_document(document).facts)


def _bm25(terms, rows):
    """Okapi BM25, k1=1.2, b=0.75. Only authorized rows affect document frequency."""
    lengths = [row.terms.total() for row in rows]
    average = sum(lengths) / len(rows) or 1
    df = Counter(term for row in rows for term in terms.keys() & row.terms.keys())
    idf = {term: math.log1p((len(rows) - n + 0.5) / (n + 0.5)) for term, n in df.items()}
    scores = []
    for row, length in zip(rows, lengths):
        k = 1.2 * (0.25 + 0.75 * length / average)
        scores.append(sum(idf[t] * row.terms[t] * 2.2 / (row.terms[t] + k)
                          for t in terms.keys() & row.terms.keys()))
    peak = max(scores) or 1
    return [s / peak for s in scores]


def _compare(query, row):
    matches, differences = [], []
    evidence = total = 0
    for field, (label, weight) in _FIELDS.items():
        expected = query.get(field)
        if not expected:
            continue
        total += weight
        actual = row.get(field, set())
        common = expected & actual
        if common:
            matches.append(f"{label}匹配（{'、'.join(sorted(common))}）")
            evidence += weight * len(common) / len(expected)
            if expected - actual:
                differences.append(f"历史未记录{label}（{'、'.join(sorted(expected - actual))}）")
        elif actual:
            differences.append(f"{label}不同（历史为{'、'.join(sorted(actual))}）")
            evidence -= 0.55 * weight
        else:
            differences.append(f"历史未记录{label}")
    return evidence / (total or 1), matches, differences


def _diverse(candidates, limit):
    # Diminishing returns for near copies. Root cause is read only at this final
    # stage and cannot confer relevance or introduce a new candidate.
    selected, causes, titles = [], Counter(), Counter()
    pending = {}
    for hit in candidates:
        key = hit["issue_no"]
        title = re.sub(r"[\W_]|[A-Z0-9]+", "", (hit.get("title") or "").upper())
        pending[key] = (hit, hit.get("root_cause") or "", title)
    while pending and len(selected) < limit:
        def adjusted(key):
            hit, cause, title = pending[key]
            n, m = causes[cause], titles[title]
            # Bounded deductions keep a sixth copy from making a conflicting
            # observation preferable solely because it has a novel cause.
            return hit["score"] * (1 - 0.12 * n / (n + 1) - 0.04 * m / (m + 1))

        key = min(pending, key=lambda k: (-adjusted(k), k))
        score = adjusted(key)
        hit, cause, title = pending.pop(key)
        if cause:
            causes[cause] += 1
        if title:
            titles[title] += 1
        selected.append(dict(hit, score=round(score, 5)))
    return selected


def rank_issues(
    documents: list[dict], query: str, features: dict[str, str], *, limit: int = 5,
    vector_scores: dict[str, float] | None = None,
    semantic_lookup=None,
) -> list[dict]:
    """Fuse BM25 and concept cosine, then compare available observations.

    vector_scores is an optional issue_no → COSINE map for the same revisions.
    Missing hits can enter via BM25. Scores are ranking weights, not probabilities.
    """
    if not documents or limit < 1:
        return []
    # The caller supplies the current authorized rows on every request. Recompute
    # corpus frequencies and select result metadata from exactly those rows.
    rows = [_prepared_document(doc) for doc in documents]
    return _rank_prepared(documents, rows, query, features, limit, vector_scores, semantic_lookup)


def _rank_prepared(documents, rows, query, features, limit, vector_scores=None, semantic_lookup=None):
    source = _observe(query, features)
    if (OTHER_DISPLAY.search(query.upper()) or DENIED.search(query.upper())) and not (
        source.facts.get("symptoms") or source.facts.get("dtc_codes")
    ):
        return []
    hits = _rank_observations(documents, rows, source, limit, vector_scores)
    if hits or not semantic_lookup or features or not semantic_query_allowed(query, source):
        return hits
    symptom = semantic_lookup(mask_free_text(source.text.strip()))
    if not symptom:
        return []
    # The inferred value is ephemeral. Recompute cosine locally for the new
    # query and keep the original authorization boundary, even for an empty hit.
    expanded = _observe(query, {"symptoms": symptom})
    hits = _rank_observations(documents, rows, expanded, limit, None)
    for hit in hits:
        hit["matches"] = [m.replace("现象匹配（", "语义推测（", 1) for m in hit["matches"]]
    return hits


def semantic_query_allowed(query, source):
    if any(source.facts.get(k) for k in ("symptoms", "dtc_codes")):
        return False
    if not 4 <= len(source.text.strip()) <= 500 or _UNCERTAIN.search(query) or _OUTCOME.search(query.upper()):
        return False
    if OTHER_DISPLAY.search(query.upper()) or DENIED.search(query.upper()) or extract_dtc_codes(query.upper()):
        return False
    raw = source.text
    for pattern in _METADATA.values():
        raw = pattern.sub(" ", raw)
    return any(_tokens(_GENERIC.sub(" ", raw)))


def _rank_observations(documents, rows, source, limit, vector_scores):
    symptoms = source.facts.get("symptoms", set())
    codes = source.facts.get("dtc_codes", set()) - {_CLEAR}
    raw = source.text
    for pattern in _METADATA.values():
        raw = pattern.sub(" ", raw)
    anchors = set(_tokens(_GENERIC.sub(" ", raw)))
    if not (symptoms or codes or anchors):
        return []
    lexical = _bm25(source.terms, rows)
    vector = _vector(source.facts)
    candidates = []
    for doc, row, bm25 in zip(documents, rows, lexical):
        # Neither context alone nor a high external score authorizes a match.
        facts = row.facts
        if symptoms:
            if not facts.get("symptoms"):
                # Older issues may have literal symptoms without canonical tags.
                facts = dict(facts, symptoms={s for s in symptoms if s in row.text})
            if not symptoms.intersection(facts.get("symptoms", ())):
                continue
        elif codes:
            if not codes.intersection(row.facts.get("dtc_codes", ())):
                continue
        else:
            overlap = anchors.intersection(row.terms)
            if len(overlap) < min(2, len(anchors)) or len(overlap) < 0.3 * len(anchors):
                continue
        cosine = (math.sumprod(vector, row.vector) if vector_scores is None
                  else vector_scores.get(doc["issue_no"], 0.0))
        if bm25 <= 0 and cosine <= 0:
            continue
        evidence, matches, differences = _compare(source.facts, facts)
        if not symptoms and not codes:
            matches.append("描述包含" + "、".join(sorted(overlap)[:4]))
        score = 0.13 * bm25 + 0.19 * min(1.0, max(0.0, cosine))
        score += 0.68 * (evidence if symptoms or codes else bm25)
        if score > 0:
            candidates.append(dict(doc, score=score, matches=matches, differences=differences))
    return _diverse(candidates, limit)
