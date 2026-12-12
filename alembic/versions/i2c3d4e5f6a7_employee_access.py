"""Bind private conversation state to the employee's authorization generation."""
import sqlalchemy as sa
from alembic import op

revision = "i2c3d4e5f6a7"
down_revision = "h1b2c3d4e5f6"
branch_labels = None
depends_on = None


TABLES = ("users", "ai_triage_cases", "ai_case_turns", "ai_issue_drafts",
          "ai_impact_analysis", "ai_report_interpretations", "ai_triage_results")


def upgrade():
    for table in TABLES:
        op.add_column(table, sa.Column("access_version", sa.Integer(), nullable=False, server_default="1"))
    # Works for updates made by the ALM sync or an administrator using SQL.
    op.execute("""
        CREATE FUNCTION bump_employee_access_version() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF ROW(NEW.role_type, NEW.business_line, NEW.owner_domain_id, NEW.is_active)
             IS DISTINCT FROM ROW(OLD.role_type, OLD.business_line, OLD.owner_domain_id, OLD.is_active)
          THEN NEW.access_version := OLD.access_version + 1;
          ELSE NEW.access_version := OLD.access_version;
          END IF;
          RETURN NEW;
        END $$;
    """)
    op.execute("""CREATE TRIGGER employee_access_changed BEFORE UPDATE ON users
                  FOR EACH ROW EXECUTE FUNCTION bump_employee_access_version()""")


def downgrade():
    op.execute("DROP TRIGGER employee_access_changed ON users")
    op.execute("DROP FUNCTION bump_employee_access_version()")
    for table in reversed(TABLES):
        op.drop_column(table, "access_version")
