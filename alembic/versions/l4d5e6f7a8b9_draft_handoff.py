"""Share a frozen draft with one named engineer for retest."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "l4d5e6f7a8b9"
down_revision = "k3d4e5f6a7b8"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ai_draft_handoffs",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("draft_id", sa.BigInteger(), sa.ForeignKey("ai_issue_drafts.id"), nullable=False),
        sa.Column("source_revision", sa.Integer(), nullable=False),
        sa.Column("sender_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("recipient_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("sender_version", sa.Integer(), nullable=False),
        sa.Column("recipient_version", sa.Integer(), nullable=False),
        sa.Column("business_line", sa.String(10), nullable=False),
        sa.Column("snapshot", JSONB(), nullable=False),
        sa.Column("status", sa.String(12), nullable=False, server_default="pending"),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.UniqueConstraint("draft_id", name="uq_handoff_draft"),
        sa.CheckConstraint("sender_id <> recipient_id", name="ck_handoff_distinct"),
        sa.CheckConstraint("(status IN ('pending', 'accepted') AND reason IS NULL) OR "
                           "(status = 'returned' AND reason IS NOT NULL AND length(trim(reason)) > 0)",
                           name="ck_handoff_decision"),
    )
    op.create_index("ix_handoff_inbox", "ai_draft_handoffs", ["recipient_id", "recipient_version"])
    op.create_index("ix_handoff_outbox", "ai_draft_handoffs", ["sender_id", "sender_version"])
    # Earlier placeholder paths wrote submitted without ever sending an ALM request.
    op.execute("UPDATE ai_issue_drafts SET status='pending' WHERE status='submitted' "
               "AND nullif(trim(issue_no),'') IS NULL")


def downgrade():
    op.drop_table("ai_draft_handoffs")
