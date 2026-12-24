"""Internal subprocess streaming helper used by ``cad_tool``.

The bubblewrap subprocesses that run CAD jobs stream their stdout/stderr
through a bounded ring buffer so a runaway python process cannot exhaust
the host's memory. ``terminate`` kills a process group so the bubblewrap
namespace and any spawned python interpreter exit cleanly.

Public surface:

- :func:`stream_with_limit`
- :class:`TimedOut`
- :func:`terminate`
- :func:`run_sandbox_subprocess`
- :func:`acquire_build_slot` / :func:`set_global_max_parallel_builds`
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from agent.llm_base import RequestCancelled

MAX_OUTPUT_BYTES = 1 * 1024 * 1024  # 1 MB per stream

# Sandbox subprocess timeout ceiling shared by ``cad_tool`` and the
# corresponding JSON schema. Centralising the value keeps the runtime cap,
# the tool class constant, and the schema's ``maximum`` in lock-step so they
# cannot drift.
OPENSCAD_TIMEOUT_SECONDS = 120
# The outer limit must end later than the compiler's own, so that its message
# (which names the heavy operation) gets through. The extra time also covers
# mesh analysis and rendering after a slow compilation.
MAX_SANDBOX_TIMEOUT_SECONDS = OPENSCAD_TIMEOUT_SECONDS + 30


class BuildQueueTimeout(TimeoutError):
    """No build slot became free in time, so nothing was run."""


class _BuildSlots:
    """Process-wide bounded pool for heavy OpenSCAD build/export subprocesses."""

    def __init__(self, max_slots: int) -> None:
        self._max_slots = max(1, max_slots)
        self._active = 0
        self._cond = threading.Condition()

    def resize(self, max_slots: int) -> None:
        with self._cond:
            self._max_slots = max(1, max_slots)
            self._cond.notify_all()

    @contextmanager
    def acquire(
        self,
        *,
        stop_event: threading.Event | None,
        timeout: float | None,
        on_queued: Callable[[], None] | None,
    ) -> Iterator[None]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            queued = self._active >= self._max_slots
        if queued and on_queued is not None:
            # Outside the condition lock: status publishing may do I/O and
            # must not stall threads that are releasing their slots.
            on_queued()
        with self._cond:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self._cond.notify()
                    raise RequestCancelled("Build cancelled while waiting for a build slot.")
                if self._active < self._max_slots:
                    break
                # Poll so a stop request is observed even without a release.
                wait_time = 0.5
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise BuildQueueTimeout("Timed out waiting for a free build slot.")
                    wait_time = min(wait_time, remaining)
                self._cond.wait(timeout=wait_time)
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify()


_BUILD_SLOTS = _BuildSlots(2)


def set_global_max_parallel_builds(max_parallel: int) -> None:
    """Resize the shared build-slot pool (``agent.max_parallel_builds``)."""
    _BUILD_SLOTS.resize(max_parallel)


def acquire_build_slot(
    *,
    stop_event: threading.Event | None = None,
    timeout: float | None = None,
    on_queued: Callable[[], None] | None = None,
):
    """Context manager holding one shared build slot for the duration of a heavy subprocess.

    Raises ``RequestCancelled`` when ``stop_event`` fires while queued and
    ``TimeoutError`` after ``timeout`` seconds without a free slot.
    ``on_queued`` runs once, before waiting, when every slot is busy.
    """
    return _BUILD_SLOTS.acquire(stop_event=stop_event, timeout=timeout, on_queued=on_queued)


class TimedOut(RuntimeError):
    """Subprocess timed out; carries partial output captured before the kill."""

    def __init__(self, stdout: str, stderr: str) -> None:
        super().__init__(f"Command timed out.\n{stdout}{stderr}")
        self.stdout = stdout
        self.stderr = stderr


class ProcessSlot:
    """Mutable holder for the in-flight sandbox subprocess.

    Replaces a list-literal process slot (``[self._process]``) which the
    garbage collector freed as soon as the helper returned, leaving the
    caller's ``self._process`` permanently ``None`` and turning ``stop()``
    into a no-op. ``run_sandbox_subprocess`` mutates ``process`` in place
    under the tool's lock; ``stop()`` reads it back.
    """

    __slots__ = ("process",)

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None


class _RingBuffer:
    """Thread-safe circular buffer capped at ``max_bytes`` bytes."""

    def __init__(self, max_bytes: int) -> None:
        self._max = max_bytes
        self._buf: list[bytes] = []
        self._size = 0
        self._lock = threading.Lock()

    def append(self, chunk: str) -> bool:
        """Append a string chunk. Returns False if the buffer overflowed."""
        data = chunk.encode("utf-8", errors="replace")
        with self._lock:
            if self._size + len(data) > self._max:
                return False
            self._buf.append(data)
            self._size += len(data)
            return True

    def value(self) -> str:
        with self._lock:
            return b"".join(self._buf).decode("utf-8", errors="replace")


def terminate(process: subprocess.Popen[str], *, force: bool) -> None:
    """Kill a subprocess process group."""
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        if process.poll() is None:
            try:
                if force:
                    process.kill()
                else:
                    process.terminate()
            except OSError:
                pass


def stream_with_limit(
    process: subprocess.Popen[str],
    timeout: float,
) -> tuple[str, str]:
    """Read stdout/stderr with a per-stream ring buffer; kill on overflow."""
    stdout_buf = _RingBuffer(MAX_OUTPUT_BYTES)
    stderr_buf = _RingBuffer(MAX_OUTPUT_BYTES)
    killed = threading.Event()

    def _reader(pipe, buf):
        try:
            for chunk in iter(lambda: pipe.read(65536), ""):
                if killed.is_set():
                    break
                if not buf.append(chunk):
                    killed.set()
                    terminate(process, force=True)
                    break
        except (OSError, ValueError):
            pass

    stdout_thread = threading.Thread(
        target=_reader, args=(process.stdout, stdout_buf), daemon=True
    )
    stderr_thread = threading.Thread(
        target=_reader, args=(process.stderr, stderr_buf), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()

    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        killed.set()
        terminate(process, force=True)
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)
        raise TimedOut(stdout_buf.value(), stderr_buf.value())
    finally:
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)

    if killed.is_set():
        raise RuntimeError("Subprocess output exceeded the memory limit; terminated.")

    return stdout_buf.value(), stderr_buf.value()


# --------------------------------------------------------------------------- #
#  Sandbox subprocess lifecycle.
#
#  ``cad_tool`` stages a small bubblewrap workspace, spawns ``bwrap`` with the
#  seccomp FD, streams its stdout/stderr, and tears the process group down on
#  timeout, error, or non-zero return. The only knobs are the argv, the
#  timeout, the tool's ``_lock``/active process slot, and the error message
#  raised on timeout. Centralising the common shape keeps the call sites
#  focused on "what" and prevents the boilerplate from drifting (e.g. the
#  cleanup finally block must force-kill even when ``stream_with_limit``
#  raised, otherwise the inner python escapes ``stop()``).
# --------------------------------------------------------------------------- #


def run_sandbox_subprocess(
    *,
    argv: list[str],
    seccomp_fd: int,
    timeout_seconds: float,
    lock: threading.Lock,
    process_slot: ProcessSlot,
    timeout_message: str,
    stop_event: threading.Event | None = None,
) -> tuple[str, str, int]:
    """Spawn ``argv`` inside bubblewrap and stream stdout/stderr.

    ``process_slot`` must be a long-lived :class:`ProcessSlot` owned by the
    caller (typically stored on ``self``). The helper assigns the live
    :class:`subprocess.Popen` into ``process_slot.process`` under ``lock`` so
    :meth:`stop` can find it, and clears the slot inside ``finally`` once
    the helper returns. Using a mutable holder instead of a fresh
    ``[self._process]`` list literal guarantees that the same object stays
    alive for the duration of the call and is reachable from outside.

    Returns ``(stdout, stderr, returncode)`` on success.

    Raises :class:`RequestCancelled` when ``stop_event`` is set before the
    start or ended the subprocess, and :class:`RuntimeError` on timeout (with
    ``timeout_message``) or when stdout/stderr exceeds the memory limit. The
    caller decides how to map a non-zero ``returncode`` to a build failure
    message (each tool surfaces different traceback extraction).
    """

    def raise_if_stopped() -> None:
        if stop_event is not None and stop_event.is_set():
            raise RequestCancelled("Stopped by the user.")

    process: subprocess.Popen[str] | None = None
    try:
        with lock:
            # Under the lock: a ``stop()`` that found no process to kill has set the event.
            raise_if_stopped()
            process = subprocess.Popen(
                argv,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(seccomp_fd,),
                start_new_session=True,
            )
            process_slot.process = process
        try:
            stdout, stderr = stream_with_limit(process, timeout=timeout_seconds)
        except TimedOut as error:
            raise_if_stopped()
            raise RuntimeError(timeout_message) from error
        raise_if_stopped()  # a killed process exits like a broken one
        return stdout, stderr, process.returncode or 0
    finally:
        os.close(seccomp_fd)
        with lock:
            process_slot.process = None
        # If ``stream_with_limit`` raised (timeout, memory-limit overflow, or
        # any other exception), ``process`` is still alive and would otherwise
        # be leaked: the slot has already been cleared, so ``stop()`` becomes
        # a no-op for this child. Force-kill the whole process group so the
        # bubblewrap namespace and any spawned python interpreter exit.
        if process is not None:
            terminate(process, force=True)
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
