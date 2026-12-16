#!/usr/bin/env python3
"""Entry point for the equity monitor application.

Starts the live dashboard server.

Usage:
    python main.py [--port PORT] [--host HOST]

Environment variables:
    DASHBOARD_HOST     Bind address (default 127.0.0.1).
    DASHBOARD_PORT     Bind port (default 3001).
    DASHBOARD_CORS_ORIGINS     Comma-separated allowed origins (default: none).
    DASHBOARD_ALLOW_DEV_SERVER Set to 1 to permit the Werkzeug dev server.
"""

import argparse
import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent

# Flat imports throughout src/ (e.g. `from storage import Storage`) require
# src/ to be on the import path.
sys.path.insert(0, str(APP_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(APP_ROOT / ".env")

from logger import get_logger, setup_logging  # noqa: E402
from dashboard import run_dashboard  # noqa: E402

logger = get_logger("main")


def build_storage():
    """Create a Storage instance if a database URL is configured.

    Returns None (and logs why) when the database is not configured or
    unreachable, so the dashboard can still start.
    """
    db_url = os.getenv("SUPABASE_URL")
    if not db_url:
        logger.info("SUPABASE_URL not set; running without database "
                    "(buy recommendations unavailable).")
        return None

    try:
        from storage import Storage
        storage = Storage(db_url)
        logger.info("Connected to PostgreSQL; buy recommendations enabled.")
        return storage
    except Exception as exc:  # pragma: no cover - connection failure path
        logger.warning("Could not connect to PostgreSQL (%s); continuing "
                       "without database.", exc)
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the equity monitor dashboard.")
    parser.add_argument("--host", default=os.getenv("DASHBOARD_HOST"),
                        help="Bind address (default: DASHBOARD_HOST env or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None,
                        help="Bind port (default: DASHBOARD_PORT env or 3001)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_logging()
    storage = build_storage()

    logger.info("Starting dashboard on %s:%s",
                args.host or os.getenv("DASHBOARD_HOST", "127.0.0.1"),
                args.port or os.getenv("DASHBOARD_PORT", "3001"))
    try:
        run_dashboard(host=args.host, port=args.port, storage=storage)
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        if storage is not None:
            try:
                storage.close_current_thread_conn()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())