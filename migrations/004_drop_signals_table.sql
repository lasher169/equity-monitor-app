-- Drop the signals table.
--
-- Nothing ever wrote to it: Storage.store_signal() had no callers, so the
-- table stayed empty and the dashboard panel that read it always rendered
-- "no signals". The writer, readers and panel were removed alongside this
-- migration. Reintroduce the table when a producer (the universe scanner)
-- actually emits signals.

DROP INDEX IF EXISTS idx_signals_product_time;
DROP INDEX IF EXISTS idx_signals_outcome;
DROP TABLE IF EXISTS signals;
