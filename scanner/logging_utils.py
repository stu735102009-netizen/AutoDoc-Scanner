"""Centralized logging configuration for the document scanner application."""

from __future__ import annotations

import logging
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "scanner.log"


def get_scanner_logger(name: str = "scanner") -> logging.Logger:
    """Return a configured logger writing structured warnings/errors to logs/scanner.log."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        except Exception:
            # Fall back to standard stream logging if file handler cannot be opened.
            logger.addHandler(logging.StreamHandler())
    return logger


def read_recent_logs(max_lines: int = 80) -> str:
    """Return the last N lines of scanner.log for diagnostics display."""
    if not LOG_FILE.exists():
        return "Chưa có nhật ký lỗi nào được ghi nhận."
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:]) if lines else "Nhật ký hiện đang trống."
    except Exception as exc:
        return f"Không thể đọc tệp nhật ký: {exc}"
