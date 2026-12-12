-- In psql, select a case with: \set case_id '...'
-- Optional, caller-supplied prices per million tokens in ONE currency.
-- Fictional example rates only. Use the exact names from model operations.
-- SET metering.price_card = '{"currency":"CNY","models":{"demo-A":{"input": 2,"output": 8},"demo-B":{"input": 1,"output": 4}}}';
-- Run: \i scripts/case_metering.sql
-- RESET metering.price_card;  -- return to usage-only reporting
WITH attempts AS (
    SELECT case_id, turn_id, metrics, latency_ms
    FROM ai_trace
    WHERE case_id = :'case_id' AND metrics IS NOT NULL
),
totals AS (
    SELECT case_id,
           count(DISTINCT turn_id) AS logical_turns,
           count(*) AS attempts,
           count(*) FILTER (WHERE metrics->>'status' = 'partial') AS partial,
           count(*) FILTER (WHERE metrics->>'status' = 'failed') AS failed,
           count(*) FILTER (WHERE metrics->>'status' = 'cancelled') AS cancelled,
           sum((metrics->>'model_calls')::int) AS model_calls,
           sum((metrics->>'tool_calls')::int) AS tool_calls,
           sum((metrics->>'usage_missing_calls')::int) AS usage_missing_calls,
           CASE WHEN count(metrics->>'input_tokens') = count(*)
                THEN sum((metrics->>'input_tokens')::bigint) END AS input_tokens,
           CASE WHEN count(metrics->>'output_tokens') = count(*)
                THEN sum((metrics->>'output_tokens')::bigint) END AS output_tokens,
           sum((metrics->>'reported_input_tokens')::bigint) AS reported_input_tokens,
           sum((metrics->>'reported_output_tokens')::bigint) AS reported_output_tokens,
           percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_ms) AS attempt_p95_ms
    FROM attempts
    GROUP BY case_id
),
configured_card AS (
    SELECT nullif(current_setting('metering.price_card', true), '')::jsonb AS card
),
pricing AS (
    SELECT CASE WHEN jsonb_typeof(card->'currency') = 'string' THEN nullif(trim(card->>'currency'), '') END AS currency,
           card->'models' AS models
    FROM configured_card
),
model_calls AS (
    SELECT op, models->(op->>'name') AS rate
    FROM attempts
    CROSS JOIN pricing
    CROSS JOIN LATERAL jsonb_array_elements(metrics->'operations') AS op
    WHERE op->>'kind' = 'model'
),
charges AS (
    SELECT CASE WHEN jsonb_typeof(rate->'input') = 'number' AND rate->'input' >= '0'::jsonb
                 AND jsonb_typeof(rate->'output') = 'number' AND rate->'output' >= '0'::jsonb
                THEN ((op->>'input_tokens')::numeric * (rate->>'input')::numeric
                    + (op->>'output_tokens')::numeric * (rate->>'output')::numeric) * 0.000001
           END AS amount
    FROM model_calls
),
estimate AS (
    SELECT count(amount) AS priced_calls, sum(amount) AS amount
    FROM charges
)
SELECT totals.*, currency,
       CASE WHEN model_calls = 0 THEN 0
            WHEN currency IS NOT NULL
                 AND usage_missing_calls = 0 AND priced_calls = model_calls THEN amount
       END AS estimated_model_cost
FROM totals CROSS JOIN pricing CROSS JOIN estimate;
