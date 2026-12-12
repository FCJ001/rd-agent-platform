"""A named engineer's copy of a single frozen draft, scoped to both employees' grants."""
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.core.base_model import BaseModel


class AiDraftHandoff(BaseModel):
    __tablename__ = "ai_draft_handoffs"

    draft_id: Mapped[int] = mapped_column(ForeignKey("ai_issue_drafts.id"))
    source_revision: Mapped[int] = mapped_column(Integer)
    sender_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    recipient_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    sender_version: Mapped[int] = mapped_column(Integer)
    recipient_version: Mapped[int] = mapped_column(Integer)
    business_line: Mapped[str] = mapped_column(String(10))
    snapshot: Mapped[dict] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(12), server_default="pending")
    reason: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("draft_id", name="uq_handoff_draft"),
        CheckConstraint("sender_id <> recipient_id", name="ck_handoff_distinct"),
        CheckConstraint("(status IN ('pending', 'accepted') AND reason IS NULL) OR "
                        "(status = 'returned' AND reason IS NOT NULL AND length(trim(reason)) > 0)",
                        name="ck_handoff_decision"),
        Index("ix_handoff_inbox", "recipient_id", "recipient_version"),
        Index("ix_handoff_outbox", "sender_id", "sender_version"),
    )
