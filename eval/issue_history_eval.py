"""Offline retrieval evaluation. Independently phrased queries, no trained or remote model."""
import json
from hashlib import sha256

from src.agents.issue_corpus import generate_history
from src.agents.issue_retrieval import rank_issues

# Written independently of the seed templates. Expected class codes are read
# only by the scorer. Test the public query channel with no oracle slot values.
_BLACKOUT = {
    "B01": ("声音连续", "重启后正常", "B1101"),
    "B02": ("声音断了", "重启后正常", "U0184"),
    "B03": ("声音连续", "自己恢复", "B1103"),
    "B04": ("声音断了", "自己恢复", "U0155"),
    "B05": ("声音连续", "一直没恢复", "B1105"),
    "B06": ("声音断了", "一直没恢复", "U0186"),
    "B07": ("音乐还在放", "一直没恢复", "B1107"),
    "B08": ("音乐停了", "重启后正常", "U0188"),
}
_OTHER = {
    "I01": ("B1201", "语音助手唤不醒", "语音无响应", "叫了车载助手也没回应", "语音唤醒失败"),
    "I02": ("B1202", "大屏点不动", "触摸失效", "中控触屏失灵", "点导航按钮没有反馈"),
    "I03": ("C1203", "ADAS受限", "辅助驾驶暂不可用", "辅助驾驶功能受限", "驾驶辅助报黄灯"),
    "I04": ("C1204", "ACC跟车异常", "自适应巡航退出", "跟车距离突变", "巡航时跟车不稳"),
    "I05": ("U1205", "远程解锁超时", "远程空调没反应", "手机远程控车无响应", "App控制车门转圈"),
    "I06": ("U1206", "车况不更新", "车辆状态更新延迟", "车况不同步", "客户端一直显示昨天的里程"),
    "I07": ("U1207", "OTA升级卡住", "OTA下载失败", "升级后回滚", "在线更新没有完成"),
    "I08": ("U1208", "版本号不对", "版本号显示错误", "版本号异常", "车端版本和后台对不上"),
    "E01": ("P0A80", "SOC跳变", "电量突然掉了很多", "电量骤降", "剩余电量上下乱跑"),
    "E02": ("P0A7F", "满电续航缩水", "续航变短", "表显续航减少", "充满后预计里程比之前少"),
    "E03": ("P1303", "加速时抖动", "踩电门有顿挫", "加速明显顿挫", "起步给电时车身发颤"),
    "E04": ("P1304", "滑行啸叫", "滑行时有异响", "滑行中有尖叫", "松电门后听到高频声"),
    "E05": ("P1305", "快充突然停止", "充电中断", "慢充自动断开", "充到一半便结束"),
    "E06": ("P1306", "充电慢", "快充功率低", "充电速度低于预期", "补能耗时翻倍"),
    "E07": ("B1307", "空调只吹热风", "空调不凉", "空调不制冷", "开了很久也没有冷风"),
    "E08": ("B1308", "空调忽冷忽热", "出风温度波动", "空调出风忽冷忽热", "设定没变风温来回变"),
    "E09": ("P1309", "能量回收异常", "动能回收减弱", "制动回收失效", "松开电门减速感不明显"),
    "E10": ("U1310", "驾驶模式切换失败", "驾驶模式切不了", "驾驶模式无法切换", "运动模式选不上"),
}
NEGATIVES = ("仪表盘黑屏", "没有出现中控屏黑屏", "后排杯架卡扣断裂", "雨刮器胶条有裂纹",
             "未采集故障码", "冷车启动", "查一下历史工单", "天窗密封条漏雨")


def cases():
    for label, (audio, recovery, dtc) in _BLACKOUT.items():
        for i, phrase in enumerate(("中控大屏变黑", "车机没画面", "屏幕一片漆黑", "中控屏黑屏")):
            for coded in (False, True):
                context = "启动后" if label in ("B07", "B08") else ("行驶中", "冷启动", "充电时", "启动后")[i]
                query = f"复现时{context}{phrase}，{audio}，{recovery}"
                yield label, query + (f"，诊断仪读到 {dtc}" if coded else ""), coded
    for label, (dtc, *variants) in _OTHER.items():
        for phrase in variants:
            yield label, f"新一轮路测发现{phrase}，有类似记录吗", False
            yield label, f"复查故障码 {dtc}，工程师反馈{phrase}", True


def metrics(ranks):
    return {"queries": len(ranks), "hit_at_1": round(ranks.count(1) / len(ranks), 4),
            "hit_at_5": round(sum(bool(n) for n in ranks) / len(ranks), 4),
            "mrr_at_5": round(sum(1/n for n in ranks if n) / len(ranks), 4)}


def evaluate():
    docs = generate_history()
    gold = {}
    for doc in docs:
        doc["issue_no"] = sha256(doc["issue_no"].encode()).hexdigest()[:20]
        gold[doc["issue_no"]] = doc.pop("scenario_code")
    rows = list(cases())
    inputs = {query for _, query, _ in rows}
    assert len(inputs) == len(rows) and inputs.isdisjoint({d[key] for d in docs for key in ("title", "description")})
    ranks = {"all": [], "with_dtc": [], "without_dtc": [], "blackout": []}
    misses = []
    for expected, query, coded in rows:
        hits = rank_issues(docs, query, {}, limit=5)
        labels = [gold[hit["issue_no"]] for hit in hits]
        rank = labels.index(expected) + 1 if expected in labels else 0
        ranks["all"].append(rank)
        ranks["with_dtc" if coded else "without_dtc"].append(rank)
        if expected.startswith("B"):
            ranks["blackout"].append(rank)
        if not rank:
            misses.append({"expected": expected, "query": query, "returned": labels})
    false_hits = [q for q in NEGATIVES if rank_issues(docs, q, {})]
    return {"synthetic": True, "indexed": len(docs), "classes": len(set(gold.values())),
            "metrics": {group: metrics(values) for group, values in ranks.items()},
            "negatives": len(NEGATIVES), "negative_false_hits": false_hits, "misses": misses}


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
