"""One proposal and its final human decision. Publication never edits the ALM mirror."""
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.core.base_model import BaseModel


class IssueReview(BaseModel):
    __tablename__ = "ai_issue_reviews"

    issue_id: Mapped[int] = mapped_column(ForeignKey("alm_issues.id"))
    issue_version: Mapped[int] = mapped_column(Integer)
    base_revision: Mapped[int] = mapped_column(Integer)
    request_id: Mapped[str] = mapped_column(String(64))
    submitter_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    submitter_version: Mapped[int] = mapped_column(Integer)
    reviewer_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    reviewer_version: Mapped[int] = mapped_column(Integer)
    previous: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    proposed: Mapped[dict] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(10), server_default="pending")
    comment: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime)

    __table_args__ = (
        UniqueConstraint("submitter_id", "submitter_version", "request_id", name="uq_issue_review_request"),
        CheckConstraint("submitter_id <> reviewer_id", name="ck_issue_review_distinct"),
        CheckConstraint("issue_version >= 0 AND base_revision >= 0 AND (base_revision = 0) = (previous IS NULL)",
                        name="ck_issue_review_base"),
        CheckConstraint("(status = 'pending' AND reviewed_at IS NULL AND comment IS NULL) OR "
                        "(status IN ('approved','rejected') AND reviewed_at IS NOT NULL "
                        "AND comment IS NOT NULL AND length(trim(comment)) > 0)", name="ck_issue_review_decision"),
        Index("ix_issue_review_inbox", "reviewer_id", "reviewer_version", "id"),
        Index("ix_issue_review_issue", "issue_id"),
    )
