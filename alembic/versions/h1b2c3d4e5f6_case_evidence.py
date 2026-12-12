"""Persist versioned triage cases, input receipts and cited evidence."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "h1b2c3d4e5f6"
down_revision = "g9a0b1c2d3e4"
branch_labels = None
depends_on = None


def stamps():
    return [
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    ]


def case_link(nullable):
    return sa.Column("case_id", sa.String(36), sa.ForeignKey("ai_triage_cases.case_id"), nullable=nullable)


def upgrade():
    op.create_table(
        "ai_triage_cases", *stamps(),
        sa.Column("case_id", sa.String(36), nullable=False, unique=True),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("session_id", sa.String(128), nullable=False),
        sa.Column("business_line", sa.String(10)),
        sa.Column("start_turn", sa.String(128), nullable=False),
        sa.Column("schema_version", sa.Integer, nullable=False),
        sa.Column("phase", sa.String(20), nullable=False),
        sa.Column("revision", sa.Integer, nullable=False),
        sa.Column("projection", JSONB, nullable=False),
        sa.Column("last_operation", sa.String(256)),
        sa.UniqueConstraint("user_id", "session_id", "start_turn", name="uq_case_start"),
    )
    op.create_table(
        "ai_case_turns", *stamps(), case_link(True),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("session_id", sa.String(128), nullable=False),
        sa.Column("business_line", sa.String(10)),
        sa.Column("turn_id", sa.String(128), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("plan", JSONB, nullable=False),
        sa.Column("steps", JSONB, nullable=False),
        sa.UniqueConstraint("user_id", "session_id", "turn_id", name="uq_case_turn"),
    )
    op.create_table(
        "ai_finding_adoptions", *stamps(), case_link(False),
        sa.Column("report_id", sa.BigInteger, sa.ForeignKey("ai_report_interpretations.id"), nullable=False),
        sa.Column("finding_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.UniqueConstraint("case_id", "report_id", "finding_id", name="uq_case_adoption"),
    )
    reports = "ai_report_interpretations"
    drafts = "ai_issue_drafts"
    op.add_column(reports, case_link(True))
    op.add_column(reports, sa.Column("source_ref", sa.String(64)))
    op.add_column(reports, sa.Column("source_version", sa.String(64)))
    op.add_column(reports, sa.Column("findings", JSONB))
    op.create_unique_constraint("uq_case_report_source", reports, ["case_id", "source_ref", "source_version"])
    op.add_column(drafts, case_link(True))
    op.add_column(drafts, sa.Column("source_revision", sa.Integer))
    op.add_column(drafts, sa.Column("evidence_snapshot", JSONB))
    op.add_column(drafts, sa.Column("turn_id", sa.String(128)))
    op.create_unique_constraint("uq_case_draft_turn", drafts, ["case_id", "turn_id"])
    for table in (reports, drafts):
        op.alter_column(table, "session_id", type_=sa.String(128))


def downgrade():
    for table, constraint, columns in (
        ("ai_issue_drafts", "uq_case_draft_turn", ["case_id", "source_revision", "evidence_snapshot", "turn_id"]),
        ("ai_report_interpretations", "uq_case_report_source", ["case_id", "source_ref", "source_version", "findings"]),
    ):
        op.drop_constraint(constraint, table, type_="unique")
        for column in columns:
            op.drop_column(table, column)
        op.alter_column(table, "session_id", type_=sa.String(100))
    for table in ("ai_finding_adoptions", "ai_case_turns", "ai_triage_cases"):
        op.drop_table(table)
