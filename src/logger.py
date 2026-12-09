"""Logging configuration for the equity monitor application."""

import logging
import logging.handlers
import sys
import os
from pathlib import Path
from typing import Optional

# Number of days of rotated log files to retain before recycling.
# Configurable via the LOG_RETENTION_DAYS environment variable.
LOG_RETENTION_DAYS = int(os.getenv("LOG_RETENTION_DAYS", "7"))


def rotating_file_handler(log_file: str) -> logging.Handler:
    """Create a daily-rotating file handler that recycles logs after 7 days.

    Args:
        log_file: Absolute path to the log file.

    Returns:
        A TimedRotatingFileHandler that rotates daily and keeps LOG_RETENTION_DAYS
        days of history.
    """
    # Read at call time so the value is picked up after .env is loaded.
    retention_days = int(os.getenv("LOG_RETENTION_DAYS", "7"))
    return logging.handlers.TimedRotatingFileHandler(
        log_file,
        when="D",
        interval=1,
        backupCount=retention_days,
        encoding="utf-8",
    )


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Set up logging configuration for the application.
    
    Args:
        log_level: Log level as a string (e.g., 'DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_file: Optional file path for logging. Defaults to 'equity_monitor.log'.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    if log_file:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            app_dir = Path(__file__).parent.parent
            log_path = app_dir / log_file
        
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = str(log_path)
    else:
        app_dir = Path(__file__).parent.parent
        log_file = str(app_dir / 'equity_monitor.log')
        log_file_path = Path(log_file)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(rotating_file_handler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a specific module.
    
    Args:
        name: The name of the logger (typically __name__).
        
    Returns:
        A configured logger instance.
    """
    return logging.getLogger(name)
