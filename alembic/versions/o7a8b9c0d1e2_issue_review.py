"""Retain human proposals, prior knowledge and named review decisions."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "o7a8b9c0d1e2"
down_revision = "n6f7a8b9c0d1"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ai_issue_reviews",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("issue_id", sa.BigInteger(), sa.ForeignKey("alm_issues.id"), nullable=False),
        sa.Column("issue_version", sa.Integer(), nullable=False),
        sa.Column("base_revision", sa.Integer(), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("submitter_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("submitter_version", sa.Integer(), nullable=False),
        sa.Column("reviewer_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("reviewer_version", sa.Integer(), nullable=False),
        sa.Column("previous", JSONB(none_as_null=True)),
        sa.Column("proposed", JSONB(), nullable=False),
        sa.Column("status", sa.String(10), nullable=False, server_default="pending"),
        sa.Column("comment", sa.Text()),
        sa.Column("reviewed_at", sa.DateTime()),
        sa.UniqueConstraint("submitter_id", "submitter_version", "request_id", name="uq_issue_review_request"),
        sa.CheckConstraint("submitter_id <> reviewer_id", name="ck_issue_review_distinct"),
        sa.CheckConstraint("issue_version >= 0 AND base_revision >= 0 AND (base_revision = 0) = (previous IS NULL)",
                           name="ck_issue_review_base"),
        sa.CheckConstraint("(status = 'pending' AND reviewed_at IS NULL AND comment IS NULL) OR "
                           "(status IN ('approved','rejected') AND reviewed_at IS NOT NULL "
                           "AND comment IS NOT NULL AND length(trim(comment)) > 0)", name="ck_issue_review_decision"),
    )
    op.create_index("ix_issue_review_inbox", "ai_issue_reviews", ["reviewer_id", "reviewer_version", "id"])
    op.create_index("ix_issue_review_issue", "ai_issue_reviews", ["issue_id"])


def downgrade():
    op.drop_table("ai_issue_reviews")
