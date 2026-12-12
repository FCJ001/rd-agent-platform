"""Bind report evidence to a trial and incident time window."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "k3d4e5f6a7b8"
down_revision = "i2c3d4e5f6a7"
branch_labels = None
depends_on = None

COLUMNS = (("ai_triage_cases", "incident_window"),
           ("ai_report_interpretations", "source_clock"),
           ("ai_finding_adoptions", "alignment_snapshot"))


def upgrade():
    for table, name in COLUMNS:
        op.add_column(table, sa.Column(name, JSONB(), nullable=True))


def downgrade():
    for table, name in reversed(COLUMNS):
        op.drop_column(table, name)
