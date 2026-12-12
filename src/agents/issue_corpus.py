"""离线合成的研发工单。场景中的诊断码、结论和回归结果仅为测试数据。"""

from collections.abc import Mapping
from itertools import product
from typing import NamedTuple


class Scenario(NamedTuple):
    code: str
    domain: str
    symptom: str
    dtc: str
    cause: str
    solution: str
    acceptance: str
    contexts: tuple[str, ...]
    observations: tuple[str, ...]
    audio: str = ""
    recovery: str = ""


_BLACKOUT_CONTEXTS = ("行驶中", "启动后", "冷车启动", "充电时")
_OTA_CONTEXT = ("启动后",)

# 每个条目固定一条经验证的因果链。只在可观察的工况、车型、版本和采集记录上展开。
SCENARIOS = (
    Scenario("B01", "智能座舱域", "中控屏黑屏", "B1101", "显示合成服务缓冲区泄漏",
             "修复合成服务未释放的帧缓冲区，补充退出回收逻辑", "帧缓冲占用回落，界面连续刷新",
             _BLACKOUT_CONTEXTS, ("导航切换到分屏时画面消失", "地图缩放后整个屏幕变暗"), "声音连续", "重启恢复"),
    Scenario("B02", "智能座舱域", "中控屏黑屏", "U0184", "座舱主进程内存泄漏",
             "修复座舱主进程重复注册的媒体回调，释放过期会话", "主进程内存保持稳定，声画同步输出",
             _BLACKOUT_CONTEXTS, ("切换歌单时屏幕熄灭", "电台封面刷新时画面消失"), "声音同步中断", "重启恢复"),
    Scenario("B03", "智能座舱域", "中控屏黑屏", "B1103", "显示链路短时失锁",
             "更新显示桥接固件，修正时钟重新锁定时序", "显示链路持续锁定，采集视频无空白帧",
             _BLACKOUT_CONTEXTS, ("地图配色切换时画面短暂消失", "进入夜间主题时屏幕短暂熄灭"), "声音连续", "自行恢复"),
    Scenario("B04", "智能座舱域", "中控屏黑屏", "U0155", "座舱服务看门狗误复位",
             "将耗时的封面解码任务移出心跳线程，修复调度阻塞", "心跳周期正常，座舱服务未再复位",
             _BLACKOUT_CONTEXTS, ("播放列表刷新时声画同时消失", "有声书章节跳转时屏幕突然熄灭"), "声音同步中断", "自行恢复"),
    Scenario("B05", "智能座舱域", "中控屏黑屏", "B1105", "背光控制参数不兼容",
             "按屏幕硬件版本修正背光参数映射并补充兼容性检查", "背光亮度随环境变化，图像清晰可见",
             _BLACKOUT_CONTEXTS, ("自动亮度变化后屏幕不再点亮", "主题切换完成后看不到界面"), "声音连续", "仍未恢复"),
    Scenario("B06", "智能座舱域", "中控屏黑屏", "U0186", "座舱存储分区挂载失败",
             "修复媒体分区挂载依赖和异常返回处理，交由工程台架验证", "分区正常挂载，媒体与界面服务均就绪",
             _BLACKOUT_CONTEXTS, ("媒体库重新载入时屏幕熄灭", "切换用户空间后界面消失"), "声音同步中断", "仍未恢复"),
    Scenario("B07", "OTA升级域", "中控屏黑屏", "B1107", "升级包显示资源清单缺失",
             "重新生成带完整显示资源清单的升级包，增加打包完整性校验", "资源清单与实装文件一致，首帧显示正常",
             _OTA_CONTEXT, ("升级后首次进入主页时无画面", "升级后恢复夜间模式时无画面",
                            "升级后加载原有桌面时屏幕熄灭", "升级后切换语言时画面消失"), "声音连续", "仍未恢复"),
    Scenario("B08", "OTA升级域", "中控屏黑屏", "U0188", "升级后座舱服务迁移顺序错误",
             "修订升级迁移任务依赖，待配置迁移完成后再初始化座舱服务", "升级后首次启动即完成迁移，声画均正常",
             _OTA_CONTEXT, ("升级后首次加载歌单时屏幕熄灭", "升级后同步收藏时声画消失",
                            "升级后载入驾驶员配置时看不到主页", "升级后恢复上次媒体源时屏幕熄灭"), "声音同步中断", "重启恢复"),
    Scenario("I01", "智能座舱域", "语音交互失效", "B1201", "语音会话未释放录音通道",
             "修复会话退出时录音通道的释放逻辑", "唤醒后指令识别成功，录音通道按期释放",
             ("启动后",), ("唤醒后没有应答", "连续两次唤醒无反馈", "切歌口令无响应", "导航语音指令未执行")),
    Scenario("I02", "智能座舱域", "中控屏触控失灵", "B1202", "触控坐标变换矩阵加载错误",
             "修正分辨率切换时的触控坐标映射", "全屏触点均与目标控件对齐",
             ("启动后",), ("主页图标点按无效", "媒体页无法滚动", "地图双指缩放无效", "分屏右侧点击无响应")),
    Scenario("I03", "智能驾驶域", "ADAS功能受限提示", "C1203", "感知时间戳同步偏差",
             "修复感知数据时基换算，提交封闭场地复验", "传感器时间戳对齐，未再误报功能受限",
             ("行驶中",), ("进入隧道后辅助功能图标变灰", "出隧道时弹出受限提示", "阴影路段辅助图标变灰", "树荫路段提示辅助不可用")),
    Scenario("I04", "智能驾驶域", "ACC跟车异常", "C1204", "融合目标跟踪标识跳变",
             "修正融合模块的目标标识匹配，交由专用仿真台架回归", "目标标识连续，跟车距离处于试验容差内",
             ("行驶中",), ("直道上前车标识闪烁", "缓弯时跟车距离显示跳动", "车流变稀时前车标识消失", "连续弯道上目标框错位")),
    Scenario("I05", "车联网域", "远程控车超时", "U1205", "车联网指令回执路由过期",
             "修复终端重连后的回执路由更新逻辑", "指令和回执逐一对应，无超时",
             ("停车后",), ("手机端空调预约一直等待", "寻车请求超时", "远程通风请求无回执", "远程座椅加热预约超时")),
    Scenario("I06", "车联网域", "车辆状态更新延迟", "U1206", "终端状态队列积压",
             "将过期状态快照合并，优先上报最新采样", "手机端状态与最新采样一致",
             ("停车后",), ("手机端仍显示行驶中", "剩余里程迟迟未刷新", "停车位置长时间未更新", "手机端电量仍为上次读数")),
    Scenario("I07", "OTA升级域", "OTA升级失败", "U1207", "差分包断点续传偏移错误",
             "修正续传偏移量计算并增加分片校验", "重连续传完成，升级包校验通过",
             ("停车后",), ("下载进度停在一半", "网络恢复后升级报错", "下载完成前进度归零", "切换网络后升级中止")),
    Scenario("I08", "OTA升级域", "版本号显示异常", "U1208", "升级结果缓存未失效",
             "在升级完成事件后刷新版本缓存", "关于页面、升级页和实装版本完全一致",
             ("启动后",), ("升级页仍显示旧版本", "关于页面版本为空", "升级记录与当前版本不一致", "系统版本号在两次刷新间变化")),
    Scenario("E01", "电池系统域", "SOC跳变", "P0A80", "电量估算温度补偿偏差",
             "电池团队修订估算模型的温度补偿表", "电量曲线连续，估算值与基准轨迹一致",
             ("冷车启动",), ("剩余电量从六成突然降至五成", "仪表电量短时上跳", "续航和电量读数同时突变", "电量百分比反复跳动")),
    Scenario("E02", "电池系统域", "满电续航显示下降", "P0A7F", "历史能耗窗口重复计入短途样本",
             "修复里程估算器对短途样本的重复计数", "相同能耗轨迹下满电续航与基准一致",
             ("启动后",), ("满电续航比上次少四十公里", "满电预估里程连续下滑", "通勤后满电里程突然变短", "同一温度下满电里程明显偏低")),
    Scenario("E03", "电驱系统域", "加速抖动", "P1303", "电驱扭矩过渡曲线不连续",
             "电驱团队修订扭矩过渡标定并完成台架审查", "扭矩过渡平顺，振动值符合试验规范",
             ("行驶中",), ("低速提速时车身抖动", "缓坡提速时出现顿挫", "匀速转提速时连续轻抖", "出弯提速时出现振动")),
    Scenario("E04", "电驱系统域", "滑行啸叫声", "P1304", "减速器齿面啮合偏差",
             "供应商修正减速器齿面加工偏差并复验样件", "啮合频段噪声符合声学限值",
             ("行驶中",), ("平路滑行出现尖锐声", "缓坡滑行有持续高频声", "松开加速踏板后出现啸声", "低速滑行时车后部有嗡鸣")),
    Scenario("E05", "充电系统域", "充电中止", "P1305", "充电协议应答超时",
             "修正充电通信任务排队逻辑并完成兼容性回归", "整个充电会话持续至目标电量，报文无超时",
             ("充电时",), ("直流充电开始后很快停止", "充电到一半无故结束", "充电桩显示会话中断", "充电进度停止并弹出失败提示")),
    Scenario("E06", "充电系统域", "充电速度低于预期", "P1306", "充电功率请求单位换算偏差",
             "修正功率请求报文的单位换算，复核协议一致性", "同温同电量下充电功率达到基准区间",
             ("充电时",), ("充电预计用时明显变长", "到达恒流阶段后功率仍偏低", "快充速度比相同桩位慢", "低电量阶段充电进度缓慢")),
    Scenario("E07", "热管理域", "空调不制冷", "B1307", "座舱温度采样值偏移",
             "热管理团队修订温度采样偏差补偿", "出风温度在规定时间内达到目标区间",
             ("启动后",), ("前排一直吹暖风", "自动空调开启后车内仍闷热", "后排出风口只有常温风", "温度设定降低后出风没有变化")),
    Scenario("E08", "热管理域", "空调出风温度波动", "B1308", "空调温控反馈滞后",
             "修订温控反馈滤波参数并完成环境舱复验", "出风温度波动幅度符合舒适性要求",
             ("行驶中",), ("前排出风忽冷忽热", "定温巡航时风温周期变化", "后排风温交替变化", "自动模式下风温反复偏离设定值")),
    Scenario("E09", "整车控制域", "能量回收异常", "P1309", "能量回收模式状态同步延迟",
             "整车团队修复模式同步时序并完成仿真评审", "回收请求与模式状态一致，响应符合基准",
             ("行驶中",), ("滑行时回收指示条时有时无", "缓坡时回收强度与显示不符", "平路滑行时回收指示偏低", "减速时回收功率显示迟滞")),
    Scenario("E10", "整车控制域", "驾驶模式切换失败", "U1310", "驾驶模式确认报文序号复用",
             "修复模式管理器对确认报文序号的复用", "每次切换仅产生一次有效确认，状态显示一致",
             ("启动后",), ("舒适模式选择后没有变化", "经济模式图标短暂闪烁后消失", "模式选择页提示切换超时", "仪表仍显示上次驾驶模式")),
)

_MODELS = {"ia": ("IA-C01", "IA-C02", "IA-C03", "IA-D01"), "ev": ("EV-A01", "EV-A02", "EV-B01", "EV-B02")}
_VERSIONS = {"ia": ("2025.02.3", "2025.01.8", "2025.04.2"), "ev": ("2024.32.5", "2024.30.1", "2024.28.9")}
_AUDIO = {"声音连续": "音乐一直在播放", "声音同步中断": "音乐也在同一时刻停止"}
_RECOVERY = {"仍未恢复": "观察结束时仍未恢复", "重启恢复": "在驻车状态下重启后画面恢复",
             "自行恢复": "数秒后画面自行恢复"}


def generate_history() -> list[dict]:
    """Build independent rows with stable scenario-local identifiers, without files or services."""
    rows = []
    for case in SCENARIOS:
        line = "ev" if case.code.startswith("E") else "ia"
        variants = product(case.contexts, case.observations, _MODELS[line], _VERSIONS[line])
        for n, (context, note, model, version) in enumerate(variants, start=1):
            # DTC observations are independent of the resolution. An unscanned vehicle
            # does not supply evidence of a clean scan. OTA blackouts always have a code.
            codes = (None, case.dtc, case.dtc, case.dtc + ",U1000")[(n - 1) % 4]
            if case.code in {"B07", "B08"} and not codes:
                codes = case.dtc
            features = {"symptoms": case.symptom, "onset_context": context}
            if codes:
                features["dtc_codes"] = codes
            details = note
            if case.audio:
                features.update(audio_during_blackout=case.audio, recovery=case.recovery)
                details += f"，{_AUDIO[case.audio]}，{_RECOVERY[case.recovery]}"
            scan = f"扫描记录为 {codes}" if codes else "未采集故障码"
            repeat = 10 + n % 7
            rows.append({
                "issue_no": f"SIM-HIST-{case.code}-{n:03d}",
                "scenario_code": case.code,
                "title": f"{model} {version} {context}出现{case.symptom}，{note}",
                "description": f"{model}（{version}）{context}，{details}。{repeat} 次试验中复现 {1 + n % 5} 次。{scan}。",
                "business_line": line, "domain_name": case.domain, "model_code": model, "sw_version": version,
                "dtc_snapshot": codes, "status": "verified" if n % 4 == 1 else "closed",
                "features": features, "root_cause": case.cause, "solution": case.solution,
                "verification": f"修复后在相同工况复测 {repeat} 次，{case.acceptance}，故障未复现。",
                "synthetic": True,
            })
    return rows


def extract_resolution(row: Mapping) -> dict[str, str] | None:
    """只读取明确的闭环字段。标题、描述、模型建议都不能替代确认结论。"""
    features = row.get("features")
    if row.get("status") not in ("closed", "verified") or not isinstance(features, Mapping):
        return None
    fields = {"symptom": features.get("symptoms"),
              **{key: row.get(key) for key in ("root_cause", "solution", "verification")}}
    if not all(isinstance(v, str) and v.strip() for v in fields.values()):
        return None
    return {k: v.strip() for k, v in fields.items()}
