"""Store structured, verified resolutions separately from the ALM issue mirror."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "n6f7a8b9c0d1"
down_revision = "m5e6f7a8b9c0"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ai_issue_knowledge",
        sa.Column("issue_id", sa.BigInteger(), sa.ForeignKey("alm_issues.id", ondelete="CASCADE"),
                  primary_key=True, autoincrement=False),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column("issue_version", sa.Integer(), nullable=False),
        sa.Column("features", JSONB(), nullable=False),
        sa.Column("root_cause", sa.Text(), nullable=False),
        sa.Column("solution", sa.Text(), nullable=False),
        sa.Column("verification", sa.Text(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),
        sa.CheckConstraint("revision > 0 AND issue_version >= 0", name="ck_knowledge_revision"),
        sa.CheckConstraint("jsonb_typeof(features) = 'object' AND length(trim(root_cause)) > 0 "
                           "AND length(trim(solution)) > 0 AND length(trim(verification)) > 0",
                           name="ck_knowledge_resolution"),
    )


def downgrade():
    op.drop_table("ai_issue_knowledge")
