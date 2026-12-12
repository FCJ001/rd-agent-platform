# 汽车研发协同台评测

[OpenCode Go 最新实测与失败案例](汽车工单与双Agent实测.md) · [检索结果明细](retrieval_results.json) · [三组问诊原始回执](opencode_blackout_run.json)

在仓库根目录用 `python -m eval.retrieval_compare` 复算 500 条正例和 40 条反例，用 `python -m eval.opencode_compare` 重放 18 个案件的三组问诊。默认均离线运行。

## 评分与实况评测（C3）

分诊质量的两层评测：**评分级门禁**（CI 每次跑）和**端到端实况**（发版前/每日跑）。

```
eval/
├── cases/
│   ├── scoring_cases.json   # 评分级案例 —— 纯函数，CI 回归门禁
│   └── live_cases.json      # L1-L5 实况场景 —— 需要真实 DB/Neo4j/LLM
└── run_eval.py              # 运行器
```

## 分层定义（L1-L5）

| 层 | 能力 | 考察点 |
|----|------|--------|
| L1 | 单现象直达 | 明确描述 → 首轮收敛，根因正确 |
| L2 | 多现象组合 | 多现象 Noisy-OR 合成区分候选 |
| L3 | 追问收敛 | 信息不足时追问，补全后收敛 |
| L4 | 干扰排除 | 否认证据收窄候选（核心否认 ×0.4 / 共享否认 ×0.7 可区分） |
| L5 | 边界 | 安全关键词终止、模糊表述不误收敛、图谱权重衰减生效 |

## 评分级门禁（CI）

```bash
python eval/run_eval.py        # 或 pytest tests/test_eval_gate.py
```

纯函数驱动 `confidence.apply_context_weights` + `check_convergence`，不依赖任何外部服务。
案例用**合成候选 + 控制变量对照**锁行为契约：S2a/S2b 锁证据分级差（hedged vs reported）、
S7/S7b 锁否认阻尼系数、S4 锁 Noisy-OR 单调性、S5 锁反馈回写的权重衰减传导。
任何置信度公式改动导致契约破坏 → 门禁失败。

## 端到端实况

```bash
# 前置：docker compose up -d + seed 脚本已跑 + LLM key 可用
python eval/run_eval.py --live --threshold 0.8
```

逐场景跑完整 `run_triage` 多轮对话，按 L1-L5 输出准确率，总体低于门限或任一场景
异常时返回非零退出码。场景断言支持：现象关键词命中（含口语别名）、根因 any-of、
安全终止、否认非空。

## 目录下的策略产物

`convergence_policy.json`（由 `scripts/fit_convergence.py` 拟合产出）是收敛判定的
数据驱动策略：`check_convergence` 检测到它就按 P(采纳)≥门限收敛，否则回退常数规则。
跑 `--live` 前若刚切换过置信度公式，建议先删掉策略文件用常数口径回归，
确认评分层无回归后再重新拟合 —— 新旧公式的历史样本混拟合会带偏置。

## 加案例的约定

- 评分级：改置信度公式时**必须**新增/调整对照案例，区间断言收紧到能区分新旧行为。
- 实况：`expect_cause` 用数组表示 any-of —— 知识库里现象集完全重合的候选（如
  RC-IA-0001/0002）不强行二选一，否则测的是知识库而不是分诊。

## L0 路由评测（新增）

测的是 **Supervisor 的路由质量**（消息 → 工具选择），与 L1-L6（分诊内核）互补。
改 supervisor prompt / 加删工具后必跑。

```bash
# CI 静态门禁（无需 LLM/外部服务，随单测跑）：
#   tests/test_routing_eval.py —— case schema、工具全覆盖、prompt 描述齐全、词表不相交
python eval/run_routing_eval.py              # 实况（需配置模型密钥），门限 0.9
```

断言语义：`expect_tools` 任一命中被调集合即过（业务工具剔除 search_memory/save_memory
记忆前奏，允许合法链式调用如 历史→判重→分诊）；`expect_not` 命中即败；
`expect_none_business=true` 断言零业务调用。探针 agent 与线上共用同一份
`get_supervisor_toolset()` + system prompt，工具体替换为无副作用桩。

### L0 线上回填（2026-09-28）

L0 用例会过拟合手写问法，真实流量分布随时间漂移。`ai_trace` 表（脱敏 message +
工具序列）让回填变成一条命令：

```bash
python eval/harvest_routing_cases.py --days 7 --limit 200
# → eval/cases/routing_cases_harvested.json（needs_review=true）
```

标注口径是**回归快照**（当轮实际调用的业务工具 = 期望），当轮路由若本来就是错的
会把错误固化 —— 所以产物落在独立文件带 `needs_review=true`，人工校正后按 id 合入
`routing_cases.json` 再跑门禁。

## 实况评测的 N 次重跑（2026-09-28）

实况层有方差（LLM 非确定性），单次红/绿没有统计意义（架构文档 §4.5）：

```bash
python eval/run_eval.py --live --runs 5          # 每案例跑 5 次
```

`runs>1` 时：门禁判**均值**（通过率均值 + Top-1 均值双达标，不再要求每条必过），
输出每案例 n/N 通过计数与 **flaky 清单**（重跑也不稳定的断言 —— 修案例或修内核，
二选一，不许放着）。`runs=1` 保持旧行为。

车机黑屏的单 Agent、双 Agent 和双 Agent 加槽位的固定样本评测见[三组实测与离线复算](黑屏三组对照.md)。
