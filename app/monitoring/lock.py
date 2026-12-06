"""Single-instance process lockfile management for QuantDeck.

Prevents concurrent monitor or worker processes from running on the same local
database and MT5 terminal, preventing race conditions, lock contention, and duplicate
signal processing.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from app.errors import QuantDeckError
from app.logging_config import get_logger

logger = get_logger(__name__)


class LockAcquisitionError(QuantDeckError):
    """Raised when another instance of QuantDeck holds the lockfile."""


ProcessLockError = LockAcquisitionError


class ProcessLock:
    """Acquires and holds a PID-stamped lockfile with stale-lock detection.

    Usage::

        with ProcessLock(Path("data/quantdeck.lock")):
            monitor.run()
    """

    def __init__(self, lock_path: Path | str, *, stale_timeout_sec: float = 120.0) -> None:
        self.lock_path = Path(lock_path)
        self.stale_timeout_sec = stale_timeout_sec
        self._acquired = False

    def acquire(self) -> None:
        """Acquire the lockfile or raise LockAcquisitionError if held by an active process."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)

        if self.lock_path.is_file():
            # Check if existing lock is stale
            try:
                content = self.lock_path.read_text(encoding="utf-8").strip()
                parts = content.split(":")
                pid = int(parts[0])
                created_ts = float(parts[1]) if len(parts) > 1 else 0.0

                if self._is_pid_alive(pid):
                    raise LockAcquisitionError(
                        f"Another QuantDeck process (PID {pid}) holds the lockfile at {self.lock_path}. "
                        "Only one monitor instance may run at a time."
                    )
                else:
                    logger.warning(
                        "Found stale lockfile from dead PID %d (created at %s). Overwriting lock.",
                        pid,
                        time.ctime(created_ts),
                    )
            except (ValueError, IndexError):
                logger.warning("Found corrupted lockfile at %s. Overwriting lock.", self.lock_path)

        # Write current PID and timestamp
        my_pid = os.getpid()
        now = time.time()
        self.lock_path.write_text(f"{my_pid}:{now:.3f}\n", encoding="utf-8")
        self._acquired = True
        logger.debug("Acquired process lock for PID %d at %s", my_pid, self.lock_path)

    def release(self) -> None:
        """Release the lockfile if held by this process."""
        if self._acquired:
            try:
                if self.lock_path.is_file():
                    # Only remove if it contains our PID
                    content = self.lock_path.read_text(encoding="utf-8").strip()
                    if content.startswith(f"{os.getpid()}:"):
                        self.lock_path.unlink()
                        logger.debug("Released process lock at %s", self.lock_path)
            except OSError as exc:
                logger.warning("Failed to remove lockfile %s on release: %s", self.lock_path, exc)
            finally:
                self._acquired = False

    def __enter__(self) -> "ProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    @classmethod
    def is_locked(cls, lock_path: Path | str) -> tuple[bool, int | None]:
        """Check if lock_path is actively held by a living process.

        Returns:
            (True, pid) if locked by a living process.
            (False, None) if the lockfile does not exist or was left by a dead process (stale).
        """
        p = Path(lock_path)
        if not p.is_file():
            return False, None
        try:
            content = p.read_text(encoding="utf-8").strip()
            parts = content.split(":")
            pid = int(parts[0])
            if cls._is_pid_alive(pid):
                return True, pid
            return False, None
        except Exception:
            return False, None

    @staticmethod
    def _is_pid_alive(pid: int) -> bool:
        """Check if a process with *pid* is currently running."""
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes
            # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            SYNCHRONIZE = 0x00100000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        else:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False

