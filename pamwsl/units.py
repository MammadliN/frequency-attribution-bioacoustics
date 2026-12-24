"""Idempotent work units, requeue signals and a spawn process pool.

Unit protocol:
  1. if <final>/DONE exists -> skip;
  2. write everything into <parent>/_tmp_<jobid>_<name>/;
  3. atomic os.rename(tmp, final) (a stale final without DONE is removed first);
  4. write <final>/DONE.
On SIGUSR1/SIGTERM the orchestrator terminates its pool and exits with code 75; the SLURM
wrapper then requeues the job. On restart, leftover _tmp_* directories are removed.
A worker that dies inside a task fails only that task (exit 1 at the end of the job, never 75).
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import pickle
import re
import shutil
import signal
import threading
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .provenance import utc_now, write_text

EXIT_REQUEUE = 75
TMP_PREFIX = "_tmp_"


class StopRequested(BaseException):
    """Raised in the main process when SIGUSR1/SIGTERM arrives (BaseException on purpose)."""


_STOP = threading.Event()
_SIGNAL_NAME: List[str] = []


def job_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"


def restart_count() -> int:
    try:
        return int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0)
    except ValueError:
        return 0


def stop_requested() -> bool:
    return _STOP.is_set()


def install_signal_handlers() -> None:
    """Main process only: USR1/TERM set the stop flag and raise StopRequested once."""

    def handler(signum, _frame):
        first = not _STOP.is_set()
        _STOP.set()
        _SIGNAL_NAME.append(signal.Signals(signum).name)
        if first:
            raise StopRequested(signal.Signals(signum).name)

    for sig in (getattr(signal, "SIGUSR1", None), signal.SIGTERM):
        if sig is not None:
            signal.signal(sig, handler)


def _worker_bootstrap(user_init: Optional[Callable], init_args: Tuple, torch_threads: int) -> None:
    # Workers never handle requeue signals themselves; the main process terminates them.
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import torch

        torch.set_num_threads(int(torch_threads))
    except ImportError:  # pragma: no cover
        pass
    if user_init is not None:
        user_init(*init_args)


# --------------------------------------------------------------------------------------
# Unit directories
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitDir:
    final: Path

    @property
    def done(self) -> bool:
        return (self.final / "DONE").exists()

    def tmp_path(self, job: Optional[str] = None) -> Path:
        return self.final.parent / f"{TMP_PREFIX}{job or job_id()}_{self.final.name}"

    def begin(self, job: Optional[str] = None) -> Path:
        tmp = self.tmp_path(job)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        return tmp

    def commit(self, tmp: Path, job: Optional[str] = None) -> None:
        if self.final.exists():
            if self.done:
                raise RuntimeError(f"Unit already DONE, refusing to overwrite: {self.final}")
            shutil.rmtree(self.final)
        os.rename(tmp, self.final)
        write_text(self.final / "DONE", f"{utc_now()} job={job or job_id()}\n")


def cleanup_stale_tmp(root: Path) -> List[str]:
    """Remove every _tmp_* directory below root (call once at job start, before any work)."""
    removed: List[str] = []
    root = Path(root)
    if not root.exists():
        return removed
    for dirpath, dirnames, _ in os.walk(root):
        for d in list(dirnames):
            if d.startswith(TMP_PREFIX):
                shutil.rmtree(Path(dirpath) / d, ignore_errors=True)
                removed.append(str(Path(dirpath) / d))
                dirnames.remove(d)
    return removed


# --------------------------------------------------------------------------------------
# Spawn pool with cooperative stop and worker-death detection
# --------------------------------------------------------------------------------------
#
# multiprocessing.Pool never notices a worker that dies inside a task (OOM kill, segfault in
# TFLite, os._exit): the task's result never arrives and the pool waits forever. This pool
# gives every worker its own pipe and runs ONE task per worker at a time, so the parent always
# knows which task a dead worker was running; that task fails with the exit code and the
# worker is replaced.

def remove_stale_tmp_files(directory: Path) -> int:
    """Delete '<name>.tmp<pid>' leftovers of interrupted atomic writes in one directory."""
    n = 0
    if Path(directory).is_dir():
        for p in Path(directory).iterdir():
            if p.is_file() and re.search(r"\.tmp\w*$", p.name):
                p.unlink()
                n += 1
    return n


@dataclass
class TaskOutcome:
    index: int
    ok: bool
    result: Any = None
    error: str = ""
    exitcode: Optional[int] = None


def describe_exitcode(code: Optional[int]) -> str:
    if code is None:
        return "unknown exit code"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        hint = {"SIGKILL": " - killed, most likely by the out-of-memory killer",
                "SIGSEGV": " - segmentation fault (native code, e.g. TFLite)",
                "SIGBUS": " - bus error", "SIGABRT": " - aborted by native code"}.get(name, "")
        return f"exit code {code} ({name}{hint})"
    return f"exit code {code}"


def _send(conn, msg: Any) -> bool:
    try:
        conn.send(msg)
        return True
    except (OSError, EOFError, ValueError):
        return False


def _worker_main(conn, fn: Callable, user_init: Optional[Callable], init_args: Tuple, torch_threads: int,
                 max_tasks: int) -> None:
    """Worker loop: ready -> (task -> reply)* ; exits after max_tasks tasks (0 = never)."""
    try:
        _worker_bootstrap(user_init, init_args, torch_threads)
    except BaseException:
        _send(conn, ("init_error", None, traceback.format_exc()))
        return
    if not _send(conn, ("ready", None, None)):
        return
    n_done = 0
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        idx, blob = msg
        try:
            reply = ("ok", idx, pickle.dumps(fn(pickle.loads(blob)), protocol=pickle.HIGHEST_PROTOCOL))
        except BaseException:  # the task's own failure, including SystemExit raised by library code
            reply = ("error", idx, traceback.format_exc())
        if not _send(conn, reply):
            return
        n_done += 1
        if max_tasks and n_done >= max_tasks:
            return


class _Worker:
    def __init__(self, ctx, wid: int, args: Tuple) -> None:
        self.wid = wid
        self.conn, child = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(target=_worker_main, args=(child, *args), name=f"pamwsl-worker-{wid}", daemon=True)
        self.proc.start()
        child.close()
        self.ready = False
        self.task: Optional[int] = None
        self.n_done = 0
        self.max_tasks = int(args[-1])

    @property
    def retiring(self) -> bool:
        return bool(self.max_tasks) and self.n_done >= self.max_tasks

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass

    def kill(self) -> None:
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(5)
        self.close()


def run_pool(fn: Callable, tasks: Sequence[Any], workers: int, initializer: Optional[Callable] = None,
             initargs: Tuple = (), maxtasksperchild: Optional[int] = None, torch_threads: int = 1,
             poll_seconds: float = 1.0, log: Callable[[str], None] = print,
             on_done: Optional[Callable[[TaskOutcome], Optional[Sequence[Any]]]] = None) -> List[TaskOutcome]:
    """Run fn(task) for every task in 'spawn' worker processes; failures are collected, not raised.

    * A task that raises -> TaskOutcome(ok=False, error=traceback).
    * A worker that dies while running a task (OOM kill, segfault, os._exit) -> that task fails
      with `exitcode` set, the worker is replaced and the other tasks continue (no hang).
    * A failing initializer (or workers that keep dying before they are ready) -> all tasks not
      yet started fail with that error.
    * `on_done(outcome)` may return extra tasks to submit.
    * On a stop request (USR1/TERM) all workers are terminated and StopRequested propagates.
    """
    from multiprocessing.connection import wait as mp_wait

    outcomes: Dict[int, TaskOutcome] = {}
    queue: deque = deque()
    counter = itertools.count()

    def add(task: Any) -> None:
        queue.append((next(counter), task))

    for t in tasks:
        add(t)
    if not queue:
        return []
    ctx = mp.get_context("spawn")
    n_workers = max(1, int(workers))
    wargs = (fn, initializer, tuple(initargs), int(torch_threads), int(maxtasksperchild or 0))
    live: List[_Worker] = []
    wids = itertools.count()
    startup_deaths = 0
    max_startup_deaths = max(3, n_workers)
    fatal: Optional[str] = None

    def finish(idx: int, ok: bool, result: Any = None, error: str = "", exitcode: Optional[int] = None) -> None:
        out = TaskOutcome(index=idx, ok=ok, result=result, error=error, exitcode=exitcode)
        outcomes[idx] = out
        if not ok:
            last = error.strip().splitlines()[-1] if error.strip() else "?"
            log(f"[pool] task {idx} failed: {last}")
        if on_done is not None:
            for extra in on_done(out) or []:
                add(extra)

    def drain(w: _Worker) -> None:
        nonlocal fatal
        while True:
            try:
                if not w.conn.poll():
                    return
                kind, idx, payload = w.conn.recv()
            except (EOFError, OSError):
                return
            if kind == "ready":
                w.ready = True
            elif kind == "init_error":
                if fatal is None:
                    fatal = f"worker initializer failed:\n{payload}"
                    log(f"[pool] worker {w.wid}: initializer failed")
            elif kind in ("ok", "error"):
                if idx != w.task:
                    log(f"[pool] worker {w.wid} answered task {idx} while running {w.task}")
                w.task = None
                w.n_done += 1
                if kind == "error":
                    finish(idx, False, error=payload)
                else:
                    try:
                        res = pickle.loads(payload)
                    except Exception:
                        finish(idx, False, error="result could not be unpickled:\n" + traceback.format_exc())
                    else:
                        finish(idx, True, result=res)

    try:
        while (queue and fatal is None) or any(w.task is not None for w in live):
            if _STOP.is_set():
                raise StopRequested("stop flag set")
            if fatal is None:
                busy = sum(w.task is not None for w in live)
                active = [w for w in live if not w.retiring]
                want = min(n_workers, busy + len(queue))
                for _ in range(max(0, want - len(active))):
                    live.append(_Worker(ctx, next(wids), wargs))
                for w in live:
                    if queue and w.ready and w.task is None and not w.retiring and w.proc.is_alive():
                        idx, task = queue.popleft()
                        blob = pickle.dumps(task, protocol=pickle.HIGHEST_PROTOCOL)  # parent-side errors raise
                        if _send(w.conn, (idx, blob)):
                            w.task = idx
                        else:
                            queue.appendleft((idx, task))  # the worker just died; handled below
            mp_wait([w.conn for w in live] + [w.proc.sentinel for w in live], timeout=poll_seconds)
            still: List[_Worker] = []
            for w in live:
                alive = w.proc.is_alive()   # read BEFORE draining: everything sent before death is drained
                drain(w)
                if alive:
                    still.append(w)
                    continue
                w.proc.join()
                code = w.proc.exitcode
                if w.task is not None:
                    msg = (f"worker {w.wid} (pid {w.proc.pid}) died while running task {w.task}: "
                           f"{describe_exitcode(code)}")
                    log(f"[pool] {msg}")
                    idx, w.task = w.task, None
                    finish(idx, False, error=msg, exitcode=code)
                elif not w.ready and fatal is None:
                    startup_deaths += 1
                    log(f"[pool] worker {w.wid} died during start-up: {describe_exitcode(code)}")
                    if startup_deaths >= max_startup_deaths:
                        fatal = f"{startup_deaths} workers died during start-up (last: {describe_exitcode(code)})"
                w.close()
            live = still
        if fatal is not None:
            while queue:
                idx, _ = queue.popleft()
                finish(idx, False, error=fatal)
        for w in live:
            _send(w.conn, None)
        for w in live:
            w.proc.join(10)
            w.kill()
    except BaseException:
        for w in live:
            w.kill()
        raise
    return [outcomes[i] for i in sorted(outcomes)]
