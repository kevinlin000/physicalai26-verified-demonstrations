"""Run independent commands, a few at a time, each in its own process.

Recording and evaluation use one environment per process. Several environments in one
process would be faster, but they light each other's scene (docs/experiments.md, "One
environment per process"), so the parallelism is moved to processes: they share the GPU
and nothing else.

A long job is cut into chunks. A chunk that crashes or hangs is repeated on its own, and
its seed is a function of the chunk number, so a repeated chunk gives the same episodes.
Standard library only.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Job:
    name: str
    command: list[str]
    log: Path
    check: Callable[[], str | None]
    """Called after the process ended; returns None when the result is complete, otherwise what is wrong."""
    clean: Callable[[], None] = lambda: None
    """Removes what a failed try left behind; called before every try."""
    limit_s: float = 18000.0  # 25 episodes took up to 7300 s on a T4 beside a training and an evaluation
    env: dict[str, str] = field(default_factory=dict)
    busy: Callable[[], bool] = lambda: False
    """Whether another runner's process is still working on this result (``started_elsewhere``). Then it is waited for."""


def started_elsewhere(*arguments: str) -> list[int]:
    """Processes that are not ours and have these arguments one after the other in their command line.

    Recorders, evaluations and trainings have sessions of their own. When their runner is replaced by a new one, for
    example because the plan has changed, they go on, and the new runner takes over what they finish.
    """
    wanted, found, own = "\0" + "\0".join(arguments) + "\0", [], os.getpid()
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            if wanted in (entry / "cmdline").read_bytes().decode(errors="replace"):
                process = int(entry.name)
                while process > 1 and process != own:  # up to the first parent, or to this process
                    process = int((Path("/proc") / str(process) / "stat").read_text().rsplit(")", 1)[1].split()[1])
                if process != own:
                    found.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return found


def _say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}\n", end="", flush=True)  # one write: several queues print at the same time


def _stop(process: subprocess.Popen) -> None:
    """Interrupt the whole process group, then kill it: Isaac Sim can ignore the first signal."""
    for sig, wait in ((signal.SIGINT, 45), (signal.SIGTERM, 15), (signal.SIGKILL, 15)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


class Gate:
    """Decides whether one more process may start. This one always says yes; ``run_plan.py`` shares GPU memory between queues."""

    def take(self) -> bool:
        return True

    def give(self) -> None:
        """A process that was allowed to start has ended."""

    def poll(self) -> None:
        """Called in every round of the queue; an exception raised here stops the queue and its processes."""


def run_queue(
    jobs: list[Job], workers: int, tries: int = 2, stagger_s: float = 15.0, poll_s: float = 2.0, gate: Gate | None = None,
    on_done: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Run ``jobs`` with at most ``workers`` processes; returns name -> "ok" or the last problem.

    Starts are ``stagger_s`` apart, because the start of Isaac Sim is the part that needs the most memory.
    ``on_done`` is called with the name of every job whose result is complete.
    """
    gate = gate or Gate()
    waiting = [(job, 1) for job in jobs]
    running: list[tuple[Job, int, subprocess.Popen, float, object]] = []
    result: dict[str, str] = {}
    last_start = -stagger_s
    taken_over = [job for job in jobs if job.busy()]
    waiting = [(job, attempt) for job, attempt in waiting if job not in taken_over]
    for job in taken_over:
        _say(f"wait  {job.name}: another runner started it")
    try:
        while waiting or running or taken_over:
            now = time.monotonic()
            gate.poll()
            for job in [job for job in taken_over if not job.busy()]:
                taken_over.remove(job)
                problem = job.check()
                _say(f"end   {job.name}: {problem or 'complete'}")
                if problem is None:
                    result[job.name] = "ok"
                    if on_done:
                        on_done(job.name)
                else:
                    waiting.insert(0, (job, 1))
            if waiting and len(running) < workers and now - last_start >= stagger_s and gate.take():
                job, attempt = waiting.pop(0)
                job.clean()
                job.log.parent.mkdir(parents=True, exist_ok=True)
                log = job.log.open("ab")
                log.write(f"\n===== try {attempt}: {shlex.join(job.command)}\n".encode())
                log.flush()
                process = subprocess.Popen(
                    job.command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True, env={**os.environ, **job.env},
                )
                running.append((job, attempt, process, now, log))
                last_start = now
                _say(f"start {job.name} (try {attempt}; {len(running)} running, {len(waiting)} waiting)")
            for entry in list(running):
                job, attempt, process, started, log = entry
                elapsed = time.monotonic() - started
                if process.poll() is None:
                    if elapsed < job.limit_s:
                        continue
                    _stop(process)
                    problem = f"time limit of {job.limit_s:.0f} s reached"
                else:
                    problem = job.check()
                    if problem is None and process.returncode != 0:
                        _say(f"note: {job.name} ended with code {process.returncode}, but its result is complete")
                    elif problem is not None:
                        problem = f"{problem} (exit code {process.returncode})"
                log.close()
                running.remove(entry)
                gate.give()
                if problem is None:
                    result[job.name] = "ok"
                    _say(f"done  {job.name} in {elapsed:.0f} s")
                    if on_done:
                        on_done(job.name)
                elif attempt < tries:
                    _say(f"RETRY {job.name} after {elapsed:.0f} s: {problem}")
                    waiting.insert(0, (job, attempt + 1))
                else:
                    result[job.name] = problem
                    _say(f"FAILED {job.name} after {elapsed:.0f} s: {problem}; see {job.log}")
            time.sleep(poll_s)
    finally:
        for _, _, process, _, log in running:
            _stop(process)
            log.close()
            gate.give()
    return result
