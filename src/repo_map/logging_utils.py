"""Logging configuration for the repo-map tool."""

import logging
import sys
from logging import LogRecord
from typing import Any

from tqdm import tqdm

from repo_map.untrusted import printable


class _EscapingFormatter(logging.Formatter):
    """Format each message as one line of printable text, above any traceback.

    Messages quote file names, model output, and upstream errors. Escaping the
    line breaks too keeps a crafted name from writing a log line of its own.
    """

    def formatMessage(self, record: LogRecord) -> str:
        return printable(super().formatMessage(record))

    def formatException(self, ei: Any) -> str:
        return "\n".join(map(printable, super().formatException(ei).split("\n")))


class TqdmLoggingHandler(logging.Handler):
    """Write log records to stderr through tqdm, so they never break a progress bar."""

    def emit(self, record: LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=sys.stderr)
            self.flush()
        except (OSError, ValueError, TypeError):
            self.handleError(record)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with tqdm compatibility."""
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    handler = TqdmLoggingHandler()
    handler.setFormatter(
        _EscapingFormatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logging.basicConfig(level=level, handlers=[handler])
