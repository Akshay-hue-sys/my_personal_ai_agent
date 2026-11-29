from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"


def setup_logging() -> logging.Logger:
    """
    Configure structured file and console logging:
      - logs/app.log    : All INFO+ events (API requests, agent runs, searches)
      - logs/errors.log : All ERROR+ events and full stack traces
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("ai_agent")
    if root_logger.handlers:
        return root_logger

    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. General application & audit log
    app_handler = RotatingFileHandler(
        LOG_DIR / "app.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    app_handler.setLevel(logging.INFO)
    app_handler.setFormatter(formatter)

    # 2. Dedicated error & failure log
    err_handler = RotatingFileHandler(
        LOG_DIR / "errors.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(formatter)

    # 3. Console output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    root_logger.addHandler(app_handler)
    root_logger.addHandler(err_handler)
    root_logger.addHandler(console_handler)
    return root_logger
