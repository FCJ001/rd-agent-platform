"""add_ai_trace

可观测 v2：回合级结构化 trace 落库（production-plan §6.4）。
chat 的 [TRACE] 日志行保留为兜底，本表是可查询、可回填 L0 评测集的持久层。
message 存脱敏后截断 500 字符（全库「原始 VIN/手机号不落库」不变量不豁免）。

Revision ID: g9a0b1c2d3e4
Revises: f7a8b9c0d1e2
Create Date: 2026-09-28 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'g9a0b1c2d3e4'
down_revision: Union[str, Sequence[str], None] = 'f7a8b9c0d1e2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('ai_trace',
    sa.Column('trace_id', sa.String(length=12), nullable=False, comment='trace 编号（响应头 X-Trace-Id 同源）'),
    sa.Column('user_id', sa.String(length=64), nullable=False, comment='用户 ID（认证身份）'),
    sa.Column('session_id', sa.String(length=100), nullable=False, comment='会话 ID'),
    sa.Column('business_line', sa.String(length=10), nullable=True, comment='业务线（作用域，可为空）'),
    sa.Column('role', sa.String(length=20), nullable=False, comment='用户角色'),
    sa.Column('route', sa.String(length=10), nullable=False, comment='回合路由决策：new/resume/bypass/switch'),
    sa.Column('message', sa.Text(), nullable=True, comment='脱敏后的用户消息（截断500，回填 L0 用）'),
    sa.Column('tools', sa.Text(), nullable=True, comment='本回合被调用工具名 JSON 数组'),
    sa.Column('latency_ms', sa.Integer(), nullable=False, comment='回合耗时毫秒'),
    sa.Column('reply_chars', sa.Integer(), nullable=False, comment='回复字符数'),
    sa.Column('pending_followup', sa.Boolean(), nullable=False, comment='回合结束是否挂起追问'),
    sa.Column('thread_prompt_tokens', sa.Integer(), nullable=False, comment='thread 累计输入 token'),
    sa.Column('thread_completion_tokens', sa.Integer(), nullable=False, comment='thread 累计输出 token'),
    sa.Column('model', sa.String(length=50), nullable=True, comment='主模型（CHAT_MODEL）'),
    sa.Column('prompt_version', sa.String(length=100), nullable=True, comment='prompt 版本号（supervisor/triage）'),
    sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
    sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False, comment='创建时间'),
    sa.Column('updated_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False, comment='更新时间'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_trace_session', 'ai_trace', ['session_id'], unique=False)
    op.create_index('ix_trace_user', 'ai_trace', ['user_id'], unique=False)
    op.create_index('ix_trace_created', 'ai_trace', ['created_at'], unique=False)
    op.create_index('ix_trace_route', 'ai_trace', ['route'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_trace_route', table_name='ai_trace')
    op.drop_index('ix_trace_created', table_name='ai_trace')
    op.drop_index('ix_trace_user', table_name='ai_trace')
    op.drop_index('ix_trace_session', table_name='ai_trace')
    op.drop_table('ai_trace')
