"""Optional query-only OpenCode Go recall. No tickets or employee state in the index."""
import math
import re
from functools import lru_cache

from src.agents.model_provider import build_embeddings
from src.core.config import get_settings

# Public symptom glossary, independent of customer data, document IDs and outcomes.
# Each entry describes what an employee might observe. Do not add cause labels.
GLOSSARY = {
    "中控屏黑屏": "车机大屏黑屏，主屏暗下去，看不到中控画面，显示器熄灭",
    "中控屏触控失灵": "触屏点击没反应，点导航按钮没有反馈，无法滑动或缩放，触摸位置偏移",
    "语音交互失效": "车载语音助手唤不醒，叫它没应答，语音指令不执行",
    "ADAS功能受限提示": "仪表提示驾驶辅助系统受限，辅助驾驶图标变灰或亮黄灯，ADAS不可用",
    "ACC跟车异常": "自适应巡航ACC自动退出，巡航时跟车距离不稳，前车目标跳动",
    "远程控车超时": "手机App远程解锁和控制车门、空调或寻车时一直转圈，指令无回执",
    "车辆状态更新延迟": "手机端车辆状态与车上不同步，里程、电量、位置等数据还是昨天的，车况不刷新",
    "OTA升级失败": "车机在线更新下载进度卡住，OTA升级安装未完成，更新后回滚",
    "版本号显示异常": "车端系统版本号与后台对不上，升级后还是旧版本，版本信息错误或空白",
    "SOC跳变": "电池电量百分比突然下降或上升，剩余电量上下乱跑，SOC跳动",
    "满电续航显示下降": "充满后预计能跑的公里数比之前少，满电里程减少，显示续航缩水",
    "加速抖动": "起步给电或提速时车身发颤，加速有顿挫感，踩电门震动",
    "滑行啸叫声": "松开加速踏板后滑行时听到尖锐的高频声音、啸叫或嗡鸣声",
    "充电中止": "插枪充到一半就结束，充电过程意外断开，充电桩提示中断",
    "充电速度低于预期": "充电速度慢，快充功率上不去，补能耗时翻倍，充得很慢",
    "空调不制冷": "空调开了很久也没有冷风，制冷效果差，车里仍很热，只吹暖风",
    "空调出风温度波动": "设定没变，空调风温来回变，出风口温度不稳定，忽冷忽热",
    "能量回收异常": "松开电门后拖拽感变弱，减速感不明显，动能回收强度异常",
    "驾驶模式切换失败": "运动、舒适或经济模式选不上，驾驶模式切换不成功，选择后跳回原来的模式",
}


def unit(vec):
    length = math.hypot(*vec)
    if not math.isfinite(length) or length <= 0 or len(vec) != 1024:
        raise ValueError("无效的问题向量")
    return [x / length for x in vec]


def nearest(vector, glossary):
    query = unit(vector)
    pairs = sorted(((round(math.sumprod(query, proto), 6), name)
                    for name, proto in glossary.items()), reverse=True)
    return pairs[0][1], pairs[0][0], pairs[1][0]


def prototypes(client):
    values = client.embed_documents(list(GLOSSARY.values()), chunk_size=16)
    return {k: unit(v) for k, v in zip(GLOSSARY, values, strict=True)}


def accept(text, name, score, second):
    # Require both an absolute similarity and separation from the runner-up.
    if name not in GLOSSARY or not (0.70 <= score <= 1 and -1 <= second <= score - 0.025):
        return None
    # A missing response can also describe a voice command or stale status.
    # Require an actual control request before suggesting a remote-control issue.
    if name == "远程控车超时" and not re.search(
        r"远程|遥控|控车|车控|寻车|预约|(?:手机|客户端|APP|云端|提前).{0,12}(?:开|关|解锁|锁车|控制|启动|指令|请求)", text, re.I
    ):
        return None
    return name


@lru_cache(maxsize=1)
def _index():
    cfg = get_settings()
    if not cfg.OPENCODE_API_KEY:
        raise ValueError("未配置 OpenCode Go")
    client = build_embeddings(cfg, timeout=3, max_retries=0)
    return client, prototypes(client)


def lookup(text):
    client, glossary = _index()
    return accept(text, *nearest(client.embed_query(text), glossary))
