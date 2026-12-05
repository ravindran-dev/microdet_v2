"""Run CLI commands as cancellable child processes (shared by interactive front ends).

A separate process keeps the UI responsive and makes cancellation real: a job is only
reported cancelled once the process (and its data-loader workers) has exited.
No shell is involved.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time

QUEUED, RUNNING, CANCELLING, CANCELLED = "queued", "running", "cancelling", "cancelled"
SUCCEEDED, FAILED, INTERRUPTED = "succeeded", "failed", "interrupted"
FINISHED = (CANCELLED, SUCCEEDED, FAILED, INTERRUPTED)


def command_line(args) -> str:
    """Copyable shell form of a microdet invocation."""
    argv = ["microdet", *args]
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


class Job:
    def __init__(self, args, grace=8.0):
        self.args = list(args)
        self.grace = grace
        self.status = QUEUED
        self.result = None
        self.error = None
        self.exit_code = None
        self.seconds = None
        self._process = None
        self._cancel_requested = False
        self._escalation = None

    async def run(self, on_line=lambda line: None, argv_prefix=None):
        """Execute; ``on_line`` receives each progress/diagnostic line from stderr."""
        prefix = argv_prefix or [sys.executable, "-u", "-m", "microdet"]
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        )
        started = time.monotonic()
        try:
            if self._cancel_requested:
                self.status = CANCELLED
                return self
            self._process = await asyncio.create_subprocess_exec(
                *prefix,
                *self.args,
                "--json",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **options,
            )
            self.status = CANCELLING if self._cancel_requested else RUNNING
            if self._cancel_requested:
                self._stop()

            async def follow():
                while line := await self._process.stderr.readline():
                    text = line.decode(errors="replace").rstrip()
                    if text:
                        if text.startswith("error:"):
                            self.error = text.removeprefix("error:").strip()
                        on_line(text)

            stdout, _ = await asyncio.gather(self._process.stdout.read(), follow())
            self.exit_code = await self._process.wait()
        except asyncio.CancelledError:
            self.kill()
            self.status = CANCELLED
            raise
        except (OSError, ValueError) as exc:  # cannot spawn, or an over-long output line
            self.kill()
            self.status, self.error = FAILED, str(exc)
            return self
        finally:
            self.seconds = time.monotonic() - started
            if self._escalation:
                self._escalation.cancel()
        with contextlib.suppress(json.JSONDecodeError, UnicodeDecodeError):
            self.result = json.loads(stdout)
        if self.exit_code == 0:
            self.status = SUCCEEDED  # it finished before any cancellation took effect
        elif self._cancel_requested:
            self.status = CANCELLED
            self.kill()  # reap stray workers in the group
        else:
            interrupted = self.exit_code < 0 or self.exit_code == 130  # stopped by someone else
            self.status = INTERRUPTED if interrupted else FAILED
            self.error = self.error or f"exit code {self.exit_code}"
        return self

    def cancel(self):
        if self.status in FINISHED or self._cancel_requested:
            return
        self._cancel_requested = True
        if self.status == RUNNING:
            self.status = CANCELLING
            self._stop()

    def _stop(self):
        self._signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))
        self._escalation = asyncio.get_running_loop().call_later(self.grace, self.kill)

    def kill(self):
        self._signal(getattr(signal, "SIGKILL", signal.SIGTERM), force=True)

    def _signal(self, number, force=False):
        if self._process is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            if os.name != "nt":
                os.killpg(self._process.pid, number)
            elif force:
                self._process.kill()
            else:
                self._process.send_signal(number)
