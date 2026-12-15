# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-05
# Summary   : Local job runner for long tool work (suggestion.txt S13).
#
#             One directory per job under JOBS_DIR (default ./jobs):
#                 job.json       id, kind, command, meta, created/started, pid
#                 run.log        stdout + stderr of the command
#                 progress.json  written by the job itself (stage, fraction, ETA)
#                 .exit          exit code, written by the shell wrapper
#                 .cancelled     marker written by cancel()
#
#             Status is read from those files, never kept only in memory, so
#             a job survives a Streamlit rerun, a closed browser tab and an app
#             restart: a job whose process is gone without an .exit is
#             "interrupted". Jobs run one at a time, oldest first, each in its
#             own process group so cancel() stops everything it started.
#
#             Generic: nothing here knows about MD. md_run.py builds the
#             command and reads the outputs.
# =============================================================================

import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

JOBS_DIR = Path(os.environ.get("PARORA_JOBS_DIR", "./jobs"))
MAX_RUNNING = 1
FINAL = ("done", "failed", "cancelled", "interrupted")

_lock = threading.Lock()
_procs: dict = {}            # id -> Popen, for jobs started by this process
_scheduler = None


def _read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    tmp.replace(path)


def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    # A child of this process that exited is a zombie until reaped.
    for p in list(_procs.values()):
        if p.pid == int(pid) and p.poll() is not None:
            return False
    return True


def _dirs() -> list:
    if not JOBS_DIR.exists():
        return []
    # Dot-names: macOS AppleDouble sidecars on exFAT/SMB volumes (CLAUDE.md).
    return sorted(d for d in JOBS_DIR.iterdir() if d.is_dir() and not d.name.startswith("."))


def new_job(kind: str) -> tuple:
    """Reserve the next id and its directory: (job_id, Path)."""
    with _lock:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        n = 1 + max([int(d.name[3:]) for d in _dirs()
                     if d.name.startswith("job") and d.name[3:].isdigit()] or [0])
        job_id = f"job{n:03d}"
        path = JOBS_DIR / job_id
        path.mkdir()
        _write(path / "job.json", {"id": job_id, "kind": kind, "created": time.time()})
        return job_id, path


def submit(job_id: str, cmd: list, meta: dict = None) -> dict:
    """Queue a reserved job; it starts when nothing else is running."""
    path = JOBS_DIR / job_id
    info = _read(path / "job.json", {})
    info.update({"cmd": [str(c) for c in cmd], "meta": meta or {}, "queued": time.time()})
    _write(path / "job.json", info)
    _ensure_scheduler()
    _tick()
    return status(job_id)


def _start(path: Path, info: dict) -> None:
    cmd = " ".join(shlex.quote(c) for c in info["cmd"])
    wrapper = f"{cmd} >> run.log 2>&1; echo $? > .exit"
    proc = subprocess.Popen(["/bin/sh", "-c", wrapper], cwd=str(path),
                            start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    _procs[info["id"]] = proc
    info.update({"pid": proc.pid, "started": time.time()})
    _write(path / "job.json", info)


def _tick() -> None:
    """Start the oldest queued job when fewer than MAX_RUNNING run."""
    with _lock:
        states = [(d, status_of(d)) for d in _dirs()]
        running = sum(1 for _, s in states if s["status"] == "running")
        for d, s in states:
            if running >= MAX_RUNNING:
                break
            if s["status"] == "queued":
                _start(d, _read(d / "job.json", {}))
                running += 1


def _loop() -> None:
    while True:
        try:
            _tick()
        except Exception:
            pass
        time.sleep(2)


def _ensure_scheduler() -> None:
    global _scheduler
    if _scheduler is None or not _scheduler.is_alive():
        _scheduler = threading.Thread(target=_loop, name="parora-jobs", daemon=True)
        _scheduler.start()


def status_of(path: Path) -> dict:
    info = _read(path / "job.json", {}) or {}
    info.setdefault("id", path.name)
    info["dir"] = str(path)
    info["progress"] = _read(path / "progress.json", {}) or {}
    exit_file = path / ".exit"
    if (path / ".cancelled").exists():
        info["status"] = "cancelled"
    elif exit_file.exists():
        try:
            rc = int(exit_file.read_text().strip() or "1")
        except ValueError:
            rc = 1
        info["returncode"] = rc
        info["status"] = "done" if rc == 0 else "failed"
        info.setdefault("ended", exit_file.stat().st_mtime)
    elif info.get("started"):
        info["status"] = "running" if _alive(info.get("pid")) else "interrupted"
    elif info.get("cmd"):
        info["status"] = "queued"
    else:
        info["status"] = "reserved"          # new_job() without submit() yet
    end = info.get("ended") or time.time()
    if info.get("started"):
        info["elapsed_s"] = round(end - info["started"])
    return info


def status(job_id: str) -> dict:
    path = JOBS_DIR / job_id
    if not (path / "job.json").exists():
        return {}
    _ensure_scheduler()
    return status_of(path)


def list_jobs() -> list:
    _ensure_scheduler()
    return [status_of(d) for d in _dirs()]


def latest(kind: str = "", final_only: bool = False) -> dict:
    """The newest job (of `kind`), or {}."""
    for j in reversed(list_jobs()):
        if (not kind or j.get("kind") == kind) and j["status"] != "reserved" \
                and (not final_only or j["status"] in FINAL):
            return j
    return {}


def cancel(job_id: str) -> dict:
    """Stop a queued or running job; its files are kept."""
    path = JOBS_DIR / job_id
    s = status(job_id)
    if not s or s["status"] in FINAL:
        return s
    (path / ".cancelled").write_text(str(time.time()))
    pid = s.get("pid")
    if s["status"] == "running" and pid:
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except OSError:
            pass

        def _hard_kill():
            time.sleep(5)
            try:
                os.killpg(int(pid), signal.SIGKILL)
            except OSError:
                pass
            p = _procs.pop(job_id, None)
            if p:
                p.poll()
        threading.Thread(target=_hard_kill, daemon=True).start()
    return status(job_id)


def log_tail(job_id: str, lines: int = 15) -> str:
    try:
        text = (JOBS_DIR / job_id / "run.log").read_text(errors="replace")
    except OSError:
        return ""
    return "\n".join(text.rstrip().splitlines()[-lines:])
