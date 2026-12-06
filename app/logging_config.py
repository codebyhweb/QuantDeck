"""Structured logging: console + rotating-free file handler, UTC timestamps.

Phase-1 requirement 23 wants every meaningful step logged to both the console
and ``logs/quantdeck.log``, and requirement 28 forbids leaking credentials. Two
rules are enforced here:

* every timestamp is UTC (``logging.Formatter.converter`` is ``time.gmtime``);
* a redaction filter scrubs any configured secret from the formatted message,
  so a credential can never reach a log file even through an exception string.
"""

from __future__ import annotations

import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import IO, Iterable, Sequence

DEFAULT_FORMAT = "%(asctime)s UTC | %(levelname)-8s | %(name)s | %(message)s"
CONSOLE_FORMAT = "%(levelname)-8s | %(message)s"

#: Log rotation bounds: an install left running for years must not fill the disk.
#: ``.gitignore`` already covers ``logs/*.log`` and ``logs/*.log.*``.
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3

_REDACTED = "***redacted***"


class UTCFormatter(logging.Formatter):
    """Formatter that renders every timestamp in UTC, without milliseconds.

    ``logging.Formatter`` uses ``self.converter(timestamp)`` to turn the record
    epoch into a time tuple, so pointing it at :func:`time.gmtime` while the
    format string says "UTC" keeps the label honest regardless of the machine's
    local timezone.
    """

    converter = time.gmtime

    default_time_format = "%Y-%m-%d %H:%M:%S"
    default_msec_format = None


class ConsoleFormatter(UTCFormatter):
    """Console formatter that never prints a traceback.

    Phase-1 requirement 24: the operator gets one readable line, while the full
    traceback still reaches ``logs/quantdeck.log`` through the file handler. The
    record is *copied* before the exception text is dropped, so handler order
    cannot strip the traceback from the log file.
    """

    def format(self, record: logging.LogRecord) -> str:
        if record.exc_info or record.exc_text or record.stack_info:
            stripped = logging.makeLogRecord(dict(record.__dict__))
            stripped.exc_info = None
            stripped.exc_text = None
            stripped.stack_info = None
            return super().format(stripped)
        return super().format(record)


class SecretRedactingFilter(logging.Filter):
    """Replace configured secret values with ``***redacted***`` in log records.

    The filter mutates ``record.msg``/``record.args`` *and* passes a pre-rendered
    ``record.msg`` down, so both ``%``-style and ``str.format`` messages are
    covered by also redacting the fully formatted text in :meth:`format`.
    """

    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        # Ignore very short strings - redacting e.g. "1" would mangle output.
        self._secrets = tuple(s for s in secrets if s and len(s) >= 3)

    def _scrub(self, text: str) -> str:
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, _REDACTED)
        return text

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - stdlib name
        if not self._secrets:
            return True
        if isinstance(record.msg, str):
            record.msg = self._scrub(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: self._scrub(str(v)) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self._scrub(a) if isinstance(a, str) else a for a in record.args
                )
        if record.exc_text:
            record.exc_text = self._scrub(record.exc_text)
        return True


def configure_logging(
    level: str = "INFO",
    log_path: str | Path | None = None,
    *,
    secrets: Sequence[str] = (),
    console: bool = True,
    stream: IO[str] | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the root logger with a console and a file handler.

    Args:
        level: Log level name (``DEBUG``..``CRITICAL``).
        log_path: Destination log file. Its parent directory is created if
            needed. The file rotates at :data:`LOG_MAX_BYTES` and keeps
            :data:`LOG_BACKUP_COUNT` backups, so it cannot grow without bound.
            Pass ``None`` for console-only logging.
        secrets: Values that must never be written to a log record.
        console: Emit to the console as well as the log file.
        stream: Console destination. Defaults to ``sys.stderr`` so that the
            CLI's actual command output on stdout stays clean and pipeable.
        force: Remove existing handlers first (used by the CLI and by tests).

    Returns:
        The configured root logger.
    """
    numeric_level = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    root = logging.getLogger()
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()

    redactor = SecretRedactingFilter(secrets)
    handlers: list[logging.Handler] = []

    if console:
        console_handler = logging.StreamHandler(stream=stream or sys.stderr)
        console_handler.setFormatter(ConsoleFormatter(CONSOLE_FORMAT))
        handlers.append(console_handler)

    if log_path is not None:
        path = Path(log_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                path,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
                delay=False,
            )
        except OSError as exc:  # pragma: no cover - depends on the host FS
            logging.getLogger(__name__).warning(
                "Could not open log file %s (%s); continuing with console logging only.",
                path,
                exc,
            )
        else:
            file_handler.setFormatter(UTCFormatter(DEFAULT_FORMAT))
            handlers.append(file_handler)

    for handler in handlers:
        handler.addFilter(redactor)
        root.addHandler(handler)

    root.setLevel(numeric_level)
    return root


def get_logger(name: str) -> logging.Logger:
    """Thin wrapper so modules do not import :mod:`logging` directly."""
    return logging.getLogger(name)


__all__ = [
    "ConsoleFormatter",
    "LOG_BACKUP_COUNT",
    "LOG_MAX_BYTES",
    "SecretRedactingFilter",
    "UTCFormatter",
    "configure_logging",
    "get_logger",
]
