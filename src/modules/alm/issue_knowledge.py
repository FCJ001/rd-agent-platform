"""The current reviewed resolution for an ALM issue, bound to one source version."""
from sqlalchemy import Boolean, CheckConstraint, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.core.base_model import Base, TimestampMixin


class IssueKnowledge(Base, TimestampMixin):
    __tablename__ = "ai_issue_knowledge"

    issue_id: Mapped[int] = mapped_column(ForeignKey("alm_issues.id", ondelete="CASCADE"), primary_key=True)
    issue_version: Mapped[int] = mapped_column(Integer)
    features: Mapped[dict] = mapped_column(JSONB)
    root_cause: Mapped[str] = mapped_column(Text)
    solution: Mapped[str] = mapped_column(Text)
    verification: Mapped[str] = mapped_column(Text)
    synthetic: Mapped[bool] = mapped_column(Boolean, server_default="false")
    revision: Mapped[int] = mapped_column(Integer, server_default="1")

    __table_args__ = (
        CheckConstraint("revision > 0 AND issue_version >= 0", name="ck_knowledge_revision"),
        CheckConstraint("jsonb_typeof(features) = 'object' AND length(trim(root_cause)) > 0 "
                        "AND length(trim(solution)) > 0 AND length(trim(verification)) > 0",
                        name="ck_knowledge_resolution"),
    )
