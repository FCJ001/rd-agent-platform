# 汽车研发质量协同台 · V1 代码实施方案

在现有仓库实现两个能独立选择工具的 Agent：Supervisor 分派主任务，无状态旁路 Agent 处理插问。LangGraph 分诊子图是有效诊断状态的唯一写入者。首个交付用例为“黑屏时音乐正常，顺便帮我解读 LOG-17”。一次请求产生一个确定的听感更新和一个独立的报告任务。

V1 已在现有仓库实现。下文保留设计阶段的接口草图与取舍，实际入口、面试演示步骤及可运行验收见[项目首页](../README.md)和[端到端测试](../tests/test_case_workbench_e2e.py)。[产品定稿](汽车研发质量协同台-产品设计.md) · [业务规则与验收场景](多Agent编排与槽位驱动分诊方案.md)

## 本次联调记录

使用合成车机黑屏案例，在独立 PostgreSQL 和 Redis Stack 上通过真实 FastAPI 发起请求。真实模型组使用 qwen-max 和 qwen-flash。图谱候选来自测试数据，长期记忆使用内存存储。

| 验收点 | 实际观察 |
|---|---|
| 主 Agent 的工具调用 | 首次 SSE 的 `done.tool_calls` 包含 `call_triage_agent`，案件挂起在听感追问。 |
| 混合句的半途失败 | 工程师的“声音正常”先提交。未登记 LOG-17 时旁路返回失败；登记原文并重试同一 turn 后，回执包含 `call_report_agent`，修订号和现场观察均保持原值。 |
| 引用、复核和交接 | 采纳 L14 后，草稿保存“声音连续”和显示重连原句。复核录像并更正后，新稿保留“声音同步中断”，旧稿仍可回读。 |
| 同会话再次诊断 | 另开诊断取得新 case_id，首句已给听感便跳过此槽，上一案的报告、采纳项和草稿未进入新案。 |
| 持久化故障 | 模拟写入前失败、写入后丢回执，重建 Redis 客户端和编排图后重试原 turn，已完成的抽取和已应用的回答均不会再执行。 |

[可执行端到端用例](../tests/test_case_workbench_e2e.py) · [Redis 故障注入用例](../tests/test_case_redis_recovery.py) · [样例日志](../tests/fixtures/black_screen_LOG-17.txt)

## 1. 在哪些地方改

| 入口 | 当前行为 | V1 改动 |
|---|---|---|
| [orchestrator.py](../src/agents/orchestrator.py)、[supervisor_agent.py](../src/agents/supervisor_agent.py) | Supervisor 选工具，handoff 把作用域传入分诊子图 | 给本次诊断绑定稳定的 case_id 和 schema_version；维持两个 Agent 的分工。新建同一会话中的第二次诊断要生成新 case_id。 |
| [state.py](../src/agents/triage/state.py)、[session_graph.py](../src/agents/triage/session_graph.py) | 追问按轮次与文本挂起，resume 值按字符串处理 | 扩展新版子图状态，保存槽位观察、有效值、待答问题、案件版本和已应用的操作标识。为新版添加结构化回答分支，兼容已有字符串载荷。 |
| 新增 `src/agents/triage/slots.py`，复用 [graph.py](../src/agents/triage/graph.py) | 提取及合并现象、故障码，查询图谱和置信度 | 把槽位定义、观察合并、有效事实投影和选问写成纯函数。仅新版会话调用新逻辑；沿用现有业务线过滤、危险现象处理、收敛策略和轮次上限。 |
| [chat.py](../src/api/routers/chat.py)、[offtopic.py](../src/agents/triage/offtopic.py)、[side_assistant.py](../src/agents/workers/side_assistant.py) | 挂起时按回答或离题分流，普通和 SSE 端点分别执行分支 | 把新版回合拆成“生成执行计划 → 执行一步或两步 → 返回最新案件状态”。两种端点消费相同事件。继续使用现有锁、容量闸门、取消和旁路工具过滤。 |
| [parser.py](../src/agents/report/parser.py)、[worker_tools.py](../src/agents/tools/worker_tools.py) | 报告工具返回文字，影子表保存失败后仍可返回解读 | 增加带引用的报告解析结果和持久化发现。旧文本调用者仍拿字符串，界面从案件数据读取可采纳发现。 |
| [ALM 模型](../src/modules/alm/model.py)、[草稿工具](../src/agents/tools/platform_tools.py)、[聊天页](../src/static/index.html) | 报告、结果、草稿已有独立表；聊天页消费 SSE | 补案件关联、幂等回执、证据与草稿快照。聊天页显示当前追问、已知事实、引用和待补项。 |

## 2. 槽位内核先于模型调用

首版固定五个槽：`symptoms`、`recovery`、`audio_during_blackout`、`onset_context`、`dtc_codes`。为每个槽定义值域、单值或多值、允许来源、与候选的关系，以及默认追问。听感只接受现场口述或工程师明确复核录音后的陈述。故障码保留“已扫描且无故障码”和“尚未扫描”的区别。

建议的输入、输出边界如下。消息原文、报告版本、说话者、时间窗和证据引用在服务端绑定。抽取器只提出带原文的更新，服务端校验后分配观察 ID。

```python
from typing import Literal
from pydantic import BaseModel, Field

SlotId = Literal["symptoms", "recovery", "audio_during_blackout",
                 "onset_context", "dtc_codes"]
SlotStatus = Literal["missing", "known", "uncertain", "conflict"]

class SlotProposal(BaseModel):
    slot_id: SlotId
    action: Literal["assert", "deny", "uncertain", "correct"]
    values: list[str] = Field(default_factory=list)
    quote: str = Field(min_length=1)

class EffectiveSlot(BaseModel):
    status: SlotStatus = "missing"
    values: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)

class PendingQuestion(BaseModel):
    question_id: str
    slot_id: SlotId
    text: str
    opened_at_revision: int
```

将代码分成三个可单测的函数。

1. `merge_observations(previous, proposals, source)` 校验原句、值域和极性，产生可重放的观察记录。明确“声音没断”只形成一个“连续”的有效观察；“我记不清”不增加否认证据；明确改口时用服务端匹配到的旧观察 ID 建立替代关系。两人对同次观测的不同说法进入 conflict，要求核对来源，不按最后一条覆盖。
2. `project_evidence(observations, adopted_findings, vocabulary)` 从**当前有效观察**构造原引擎的 confirmed / denied / DTC 及证据等级，然后走现有召回和评分。新版不再随后调用旧节点把同一原句追加一次。真实图谱未定义的日志观测可作为可引用的检查依据；进入候选评分前要有可测试的现象或根因映射。黑屏首版用已知案例验证“声画同步中断”和“声音连续 + 显示服务重连”给出不同的排查方向。
3. `select_next_slot(slots, candidates, asked, round_no)` 先处理会改变结论的未决冲突，再从能区分候选的缺失槽中按领域优先级选一项；跳过已知槽和本次已答“不确定”且没有新来源的槽。无可问项或到达上限则输出阶段性建议与待补项。对于证据仍冲突的案例，已有数值评分即使超过阈值，也只交付带疑点的阶段性结论。

**子图接线。** 在新版建图路径中，首轮 intake 与后续回答都进入一次“抽取并合并 → 安全检查 → 召回/评分 → 选问或总结”。使用独立的 ask 节点分配并持久化稳定 question_id；wait 节点把 `type/round/question` 连同 `case_id/question_id/slot_id` 一起传给 interrupt。恢复重放期间复用同一问题 ID。一次回答中允许附带其他槽值，答非所问时保留原槽未决。落地时覆盖子图现有 `parse_answer → extract_phenomena` 的双处理路径；旧 REST 分诊和 webhook 仍走原引擎。

## 3. 把一句话切成可独立重试的操作

新增 `src/agents/turn_execution.py` 承载新版回合计划和执行。Supervisor 的现有新任务路由继续生效；只有已有案件需要恢复、更正或复核时，入口才使用下列计划。清晰回答可走确定性路径，复合自然语言可通过现有小模型结构化分类实现。切分需给出能在当前输入中对齐的原文片段；歧义时请用户澄清。

| 输入 | 执行顺序 | 断点与失败行为 |
|---|---|---|
| “声音正常” | 校验案件与 question_id → 恢复子图一次 | 只把回答片段送入分诊；快照决定新追问或结论。 |
| “先看 LOG-17” | 调旁路 → 展示有出处的报告发现 | 不调用 resume；成功和失败都返回现有待答问题。 |
| “声音正常，顺便看 LOG-17” | 提交回答 → 独立调旁路 → 读取最新快照 | 即使第一步结束了分诊，也按原 case_id 交付报告。第二步失败可重试，已回答的问题不会再被消费。 |
| “更正，上次声音也断了” | 对本案目标观察做更正 → 重算 | 如果更正对象和当前待答槽不同，走更正事件；不能把这句话当作另一道问题的回答。已结论案件走复核入口。 |

**执行骨架**（伪代码，`apply_answer_once` 和 `read_report_once` 是拟新增的服务操作）。

```python
plan = load_or_create_plan(ctx, turn_id, request, snapshot)
if plan.answer_fragment:
    await apply_answer_once(case_id, plan.question_id, turn_id, plan.answer_fragment)
if plan.report_fragment:
    await read_report_once(case_id, turn_id, plan.report_fragment, ctx)
return await current_case_view(ctx, case_id)
```

普通端点通过共享执行器收集结果，流式端点边执行边转发 token / step 并在 done 附上案件视图。专用退出/切换指令、作用域、取消及限流继续走现有约定。每个步骤独立记录完成状态；报告步骤返回 pending / failed 时照样展示已提交的回答。纯插问可复用当前旁路助手，但其只允许读的报告子任务不得触发建单、结案等写操作。

## 4. 证据、持久化与接口

**报告。** 在 parser 内提供返回 `summary + findings[]` 的结构化函数，保留 `analyze_report(...) -> str` 兼容入口，二者复用一次解析。报告原文由当前有权限的案件绑定；若用户给的是编号，从该案件已登记的报告取原文。对黑屏日志同时支持“显示服务重连”这类带行号的离散事件，现有数值指标抽取与代码判阈值继续生效。在 worker 工具的现有 INSERT 增加 RETURNING id，同一事务写入 findings。每项发现保存稳定 finding_id、报告记录 ID、行区间、逐字摘录和观测类别。服务端核对摘录是否落在对应版本的原文范围内。LLM 的自然语言解释保留为展示文本，只有验证并落库的发现可以采纳。保留既有 `Untrusted` 工具输出边界。落库失败时显示“已解读，引用暂不可采纳”。

**存储分工。** Redis 检查点保存执行位置和活跃分诊状态；PostgreSQL 存案件归属、持久观察、报告发现、采纳及请求回执。只有分诊代码计算有效槽值。PG 的展示快照由这一计算结果生成，并以版本作条件更新。Redis 与 PG 之间按操作 ID 对账，不假设跨库原子事务。

| 对象 | 最小设计 |
|---|---|
| 新增 `ai_triage_cases` | case_id、用户/业务线、session_id、发起操作 ID、编排/槽位版本、案件阶段、revision、最近可复核快照（含有效观察与更正历史）。对同一发起操作建唯一约束。一次 session 可包含多次诊断。结束子图前保存快照，以便结论后采纳或更正时用同一分诊规则重算。 |
| 新增 `ai_case_turns` | 唯一键 `(user_id, session_id, turn_id)`，可在新诊断产生前登记；随后关联 case_id。保存请求摘要、已确定的分步计划、各步状态和可重放结果。相同键且请求内容相同返回已有进度，内容不同返回冲突。 |
| 报告、采纳与草稿 | 复用 `ai_report_interpretations`，新增可空 case_id、来源版本与 findings JSONB；保持原 parsed_metrics 等字段的语义。新增采纳关系，唯一键 `(case_id, report_id, finding_id)`，记录操作者及时间。给 `ai_issue_drafts` 增加可空 case_id、source_revision、evidence_snapshot。已保存草稿不随案情重写。 |

**重试协议。** 沿用 thread 回合锁和锁易主中止逻辑。先保存 turn 的计划，再执行回答；在图中持久记录该回答的 operation_id 和对应 question_id。请求在“图已消费回答、PG 回执未完成”之间中断时，重试先从本案快照/已提交观察核对此操作；已应用则补写回执，仅继续报告。若图尚在同一次执行中，按保存的执行位置恢复；只有原问题仍是待答且操作未应用才可发送 resume。报告产生的数据库记录用同一报告步骤 ID 做唯一约束。这样保证业务状态只生效一次；模型请求本身在网络异常时可能重复。客户端断流后重发原 turn_id，避免另建回合。

**HTTP 与 SSE。** 沿用身份来自服务端的 `UserContext`；以下为新增或扩展的契约。所有 case、report、finding、draft 均需在同一授权案件中解析。

- `POST /api/v1/chat` 与 `POST /api/v1/chat/stream` 保留原字段。新前端每次提交生成 turn_id，并在回答挂起问题时附 case_id 和 question_id。重试沿用原 ID。旧客户端缺 turn_id 时按旧契约处理。同步返回保留 reply/session_id/triage_pending，SSE 保留 token/step/done/error；新版最终结果可附 `case_view`（案件版本、当前待答、有效槽、可采纳发现、旁路状态）。页面两处发送逻辑都需处理该数据。
- `PUT /api/v1/triage/cases/{case_id}/reports/{report_id}/timing` 保存案件的试验编号、故障起止时间，以及该版日志的来源试验、日志日期、时区与校正秒数。来源时刻加上校正秒数后与闭区间比较。只带时刻的跨日记录需要补充日期。已采纳证据使用的基准固定，后续更换试验应新建案件。更新时回传报告视图的 `expected_timing_key`（取值为 `timing_key`），防止覆盖另一页面的校准。
- `POST /api/v1/triage/cases/{case_id}/drafts/{draft_id}/handoff` 将指定版本交给同业务线的在岗工程师。收件人通过 `POST /api/v1/triage/handoffs/{handoff_id}/decision` 接手或填写理由退回。单次授权绑定双方权限版本与冻结草稿。
- `GET /api/v1/triage/cases/{case_id}` 返回当前视图，支持刷新及旧页面冲突后的恢复。`POST /api/v1/triage/cases/{case_id}/findings/{finding_id}/adopt` 接收 report_id、expected_revision 和 timing_key，服务端核对原文版本、案件版本及试验时钟基准。重复采纳同一发现优先回读首次结果；新事件若案件版本过期则返回 409 及刷新提示。采纳命令只追加来自原报告的观测，不可由客户端指定槽位值。挂起中保留当前问题，下一次答复合并已采纳项；已出阶段性建议时，走显式复核，用持久快照重算并产生新版。挂起时若采纳操作改变了案件版本，只要 case_id 和 question_id 仍一致，工程师仍可继续回答同一问题。
- 普通调用与 SSE 在开始流之前可用 HTTP 状态报告冲突；响应头已发出的 SSE 用具名 error code 返回，前端刷新案件。产生草稿时从授权案件版本读取事实、原文引用及待验证项，复用现有草稿入口，正式 ALM 建单是另一项集成工作。

## 5. 三组工程验收

| 改动 | 关键用例 | 对应现有回归 |
|---|---|---|
| ① 槽位和分诊子图 | 对照“黑屏，重启恢复”与“黑屏但音乐一直在放，重启恢复”；后者只抽取一次并跳过听感。加上未知、否认、来源冲突、更正不遗留旧分数。 | 新增纯函数槽位测试；扩展 [子图回归](../tests/test_orchestrator_subgraph.py) 和 [interrupt 契约](../tests/test_langgraph_interrupt_contract.py)。 |
| ② 回合计划、回执与报告 | 只插问保留 question_id；混合句只消费原追问一次。模拟回答已提交后断线、报告超时、同键并发重试、旧页回答与跨案件引用。普通/SSE 的最终槽位和待办一致。 | 扩展 [离题分流](../tests/test_offtopic_interruption.py)、[入口锁](../tests/test_entry_point_locks.py)、[SSE](../tests/test_sse_step_events.py)；并验证数据库唯一约束与事务恢复。 |
| ③ 采纳、复核、草稿与前端 | 只看不入证、重复采纳不加权、L13 心跳不填听感；结论后采纳 L14 触发复核。更正后新稿更新，旧稿保持原样。刷新、切换案件和重试不串单。 | 扩展 [草稿流程](../tests/test_issue_draft_flow.py)、[业务线隔离](../tests/test_scope_isolation.py)、[灰度用例](../tests/test_canary_rollout.py)。 |

第一阶段在内存检查点与假模型上验证；第二阶段随回合回执引入案件表与报告字段，第三阶段补采纳和草稿迁移。可空字段兼容旧记录，Alembic 新迁移接实施时的实际 head。普通聊天和 SSE 新会话使用同一分流函数；为新线程绑定一次编排版本和 checkpoint 命名空间，后续回合在锁内读取。无版本标记的旧线程保留原 checkpoint 与执行路径；无法可靠识别时，先排空既有挂起任务再调整旧灰度比例。保留新图的读取与恢复直到最后一个新版挂起案件结束，回退开关只停止新建新版案件。

实施后的验收分三层：① 离线运行 `python -m pytest -m 'not integration' -q` 与 `python eval/run_eval.py`；② 在独立测试数据库/Redis 验证迁移、幂等、断点恢复及旧会话；③ 在已配置的测试环境跑一轮真实模型的自然语言黑屏案例，保存预期与实际工具顺序、槽位差异和草稿快照。三层结果分别报告，模型效果不从纯函数测试通过数推断。
