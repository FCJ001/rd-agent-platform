"""Execute the user-facing estimate query with fictional prices in disposable PostgreSQL."""
import json
import os
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import text

from src.infra.db import session_scope


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_optional_model_price_card():
    if os.environ.get("CASE_E2E") != "1":
        pytest.skip("Set CASE_E2E=1 to run with the disposable PostgreSQL instance")

    query_path = Path(__file__).resolve().parents[1] / "scripts" / "case_metering.sql"
    query = text(query_path.read_text().replace(":'case_id'", ":case_id"))

    async with session_scope() as db:
        # PostgreSQL resolves this query's ai_trace against pg_temp for this
        # transaction. The fixture never writes to the application's own traces.
        await db.execute(text("""
            CREATE TEMP TABLE ai_trace (case_id text, turn_id text, metrics jsonb, latency_ms int)
            ON COMMIT DROP
        """))

        async def attempt(case, turn, model=None, inputs=0, outputs=0):
            op = dict(kind="model", name=model, input_tokens=inputs, output_tokens=outputs)
            metrics = dict(model_calls=int(model is not None), operations=[op] if model else [],
                           status="ok", tool_calls=0, input_tokens=inputs, output_tokens=outputs,
                           usage_missing_calls=int(inputs is None or outputs is None),
                           reported_input_tokens=inputs or 0, reported_output_tokens=outputs or 0)
            await db.execute(text("""
                INSERT INTO pg_temp.ai_trace VALUES (:case, :turn, CAST(:metrics AS jsonb), 1)
            """), {"case": case, "turn": turn, "metrics": json.dumps(metrics)})

        async def estimate(case, models=None, currency="CNY"):
            card = {"currency": currency, "models": models} if models is not None else {}
            await db.execute(text("SELECT set_config('metering.price_card', :card, true)"),
                             {"card": json.dumps(card)})
            return (await db.execute(query, {"case_id": case})).mappings().one()

        prices = {"demo-A": {"input": 2, "output": 8}, "demo-B": {"input": 1, "output": 4}}
        await attempt("mixed", "t1", "demo-A", 1000, 100)
        await attempt("mixed", "t2", "demo-B", 2000, 200)
        await attempt("mixed", "t2")  # Replay after both models have returned.
        await attempt("replay-only", "t2")
        await attempt("unknown-usage", "t1", "demo-A", 1000, 100)
        await attempt("unknown-usage", "t2", "demo-B", None, 200)

        result = await estimate("mixed", prices)
        assert result["estimated_model_cost"] == Decimal("0.0056")
        assert result["currency"] == "CNY" and result["model_calls"] == result["logical_turns"] == 2
        assert result["attempts"] == 3
        assert (await estimate("mixed"))["estimated_model_cost"] is None
        for empty_currency in ("", None, {}):
            assert (await estimate("mixed", prices, empty_currency))["estimated_model_cost"] is None
        assert (await estimate("mixed", {"demo-A": prices["demo-A"]}))["estimated_model_cost"] is None
        assert (await estimate("mixed", {**prices, "demo-B": {"input": 1}}))["estimated_model_cost"] is None
        assert (await estimate("mixed", {**prices, "demo-B": {"input": -1, "output": 4}}))["estimated_model_cost"] is None
        assert (await estimate("unknown-usage", prices))["estimated_model_cost"] is None
        assert (await estimate("replay-only"))["estimated_model_cost"] == 0
