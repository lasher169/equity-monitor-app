-- Initial schema for the equity monitor app on local PostgreSQL.
-- Creates all three tables from scratch with every column the app uses,
-- including is_uptrend (migration 001) and last_size (migration 002).
-- Run this once on a fresh local database before starting the app.

-- Raw per-tick price data.
CREATE TABLE IF NOT EXISTS equity_prices (
    id BIGSERIAL PRIMARY KEY,
    product_id VARCHAR NOT NULL,
    price NUMERIC NOT NULL,
    volume_24h NUMERIC,
    best_bid NUMERIC,
    best_ask NUMERIC,
    last_size NUMERIC,
    time TIMESTAMP NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_equity_prices_product_time ON equity_prices (product_id, time);

-- End-of-day summary per product per trading day.
CREATE TABLE IF NOT EXISTS equity_prices_end_of_day (
    id BIGSERIAL PRIMARY KEY,
    product_id VARCHAR NOT NULL,
    trading_day_start TIMESTAMP NOT NULL,
    daily_avg_price NUMERIC,
    daily_high_price NUMERIC,
    daily_low_price NUMERIC,
    average_volume_24h NUMERIC,
    average_trade_size NUMERIC,
    ema_9 NUMERIC,
    ema_13 NUMERIC,
    high_volume_signal BOOLEAN DEFAULT FALSE,
    is_uptrend BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_eod_product_day ON equity_prices_end_of_day (product_id, trading_day_start);

-- Trading signals with indicators and outcome tracking.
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
