-- Add last_size column to equity_prices for per-tick trade size.
ALTER TABLE equity_prices ADD COLUMN IF NOT EXISTS last_size NUMERIC;
