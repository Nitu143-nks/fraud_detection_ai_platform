# src/utils/logger.py
import logging
from pathlib import Path
from src.config import LOGS_DIR

# Ensure log directory exists
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Log file path
LOGFILE = LOGS_DIR / "app.log"


def get_logger(name: str = __name__) -> logging.Logger:
    """
    Returns a logger instance with both console and file handlers.
    Prevents duplicate handlers if called multiple times.
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if not logger.handlers:
        logger.setLevel(logging.INFO)

        # File handler
        file_handler = logging.FileHandler(LOGFILE, mode="a", encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(levelname)s | %(name)s | %(message)s")
        )

        # Attach handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
