-- Signals table: stores every trading signal with its indicators and outcome.
-- This is the structured record needed to evaluate the app's accuracy over time.
CREATE TABLE IF NOT EXISTS signals (
    id BIGSERIAL PRIMARY KEY,
    product_id VARCHAR NOT NULL,
    signal_type VARCHAR NOT NULL,          -- BUY / SELL / HOLD
    price NUMERIC NOT NULL,
    signal_time TIMESTAMP NOT NULL,
    -- Indicators at signal time
    rsi NUMERIC,
    macd_histogram NUMERIC,
    ema_9 NUMERIC,
    ema_13 NUMERIC,
    vwap NUMERIC,
    atr NUMERIC,
    rvol NUMERIC,
    bollinger_upper NUMERIC,
    bollinger_lower NUMERIC,
    -- Trade plan
    stop_loss NUMERIC,
    take_profit NUMERIC,
    position_size NUMERIC,
    risk_reward_ratio NUMERIC,
    -- Outcome (filled in later by the outcome evaluator)
    exit_price NUMERIC,
    exit_reason VARCHAR,                   -- target / stop / signal / end / pending
    pnl NUMERIC,
    outcome VARCHAR,                       -- win / loss / pending
    reasons TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_signals_product_time ON signals (product_id, signal_time);
CREATE INDEX IF NOT EXISTS idx_signals_outcome ON signals (outcome);
