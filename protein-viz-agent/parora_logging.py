# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-09-15
# Summary : Shared logging setup for all three PARORA entry points
#           (app.py, server.py, app_lite.py). Writes a rotating file under
#           logs/ plus stdout (so `docker logs` / a terminal running run.sh
#           shows it live), with one line per event: timestamp, level,
#           component, session tag, message.
#
#           Idempotent by design -- safe to call setup_logging() more than
#           once in the same process without duplicating handlers or log
#           lines. This matters specifically for Streamlit (app.py,
#           app_lite.py): Streamlit re-executes the whole script top to
#           bottom on every chat message, so a naive addHandler() call at
#           module level would attach a new file handler -- and duplicate
#           every subsequent log line -- on every single turn.
#
#           PARORA_LOG_LEVEL (env var) controls verbosity; default INFO.
#           PARORA_LOG_DIR (env var) overrides where the file lands; default
#           "<this file's directory>/logs".
#
#           S22 -- structured turn records. Every log line carries a session
#           tag: "<session id>#<turn>" inside a chat turn, "<session id>"
#           outside one, "-" when no session is in scope. While a turn runs,
#           a TurnCapture (turn_scope) collects the turn's log lines, every
#           logged exception with its traceback, and each model call's timing
#           and token counts; the agent core (parora_agent/persist.py) turns
#           that into one JSON record per turn, written here by
#           write_turn_record() to logs/turns/<date>.jsonl.
#           PARORA_TURN_LOG=0 stops those files; PARORA_TURN_LOG_DAYS (default
#           30) is how many days of them are kept. Read them with
#           evals/turns.py.
# =============================================================================

import contextlib
import contextvars
import datetime as _dt
import json
import logging
import os
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

_DEFAULT_LOG_DIR = Path(__file__).parent / "logs"
_LOG_DIR = Path(os.getenv("PARORA_LOG_DIR", str(_DEFAULT_LOG_DIR)))
_LOG_FILE = _LOG_DIR / "parora.log"
_LEVEL = getattr(logging, os.getenv("PARORA_LOG_LEVEL", "INFO").upper(), logging.INFO)
_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] [%(sess)s] %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"

# A turn keeps at most this many log lines, each cut to this many characters:
# a research run narrates hundreds of lines, and the record is for reading.
_EVENT_MAX, _EVENT_CHARS = 600, 1500


# ── Session tag on every line ─────────────────────────────────────────────────

_turn_var: contextvars.ContextVar = contextvars.ContextVar("parora_turn", default=None)
_session_lookup = None          # () -> session id or None, set by the agent core


def set_session_lookup(fn) -> None:
    """How to find the current session's id outside a turn (the core's state)."""
    global _session_lookup
    _session_lookup = fn


def session_tag() -> str:
    t = _turn_var.get()
    if t is not None:
        return t.tag
    if _session_lookup is not None:
        try:
            return _session_lookup() or "-"
        except Exception:                               # noqa: BLE001
            return "-"
    return "-"


class _SessionFilter(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "sess"):
            record.sess = session_tag()
        return True


# ── One turn's capture ────────────────────────────────────────────────────────

class TurnCapture:
    """What one chat turn logged: lines, exceptions, model calls, tool calls."""

    def __init__(self, session: str, seq: int):
        self.session, self.seq = session, seq
        self.tag = f"{session}#{seq}"
        self.t0 = time.time()
        self.events, self.errors, self.llm, self.calls = [], [], [], []
        self.dropped = 0

    def ms(self) -> int:
        return int((time.time() - self.t0) * 1000)


@contextlib.contextmanager
def turn_scope(turn: TurnCapture):
    """Make `turn` the current capture for this context (and threads copied from it)."""
    tok = _turn_var.set(turn)
    try:
        yield turn
    finally:
        _turn_var.reset(tok)


def current_turn():
    return _turn_var.get()


def note_llm(entry: dict) -> None:
    """One model call's timing / token counts, into the running turn if any."""
    t = _turn_var.get()
    if t is not None:
        t.llm.append({"at_ms": t.ms(), **entry})


def note_call(event: dict) -> None:
    """One tool-call decision (the agent's _trace event), into the running turn."""
    t = _turn_var.get()
    if t is not None:
        t.calls.append(event)


class _CaptureHandler(logging.Handler):
    """Copies the running turn's log lines (and tracebacks) into its capture."""

    _fmt = logging.Formatter()

    def emit(self, record):
        t = _turn_var.get()
        if t is None:
            return
        try:
            msg = record.getMessage()
            if record.exc_info:
                t.errors.append({
                    "at_ms": t.ms(), "logger": record.name, "level": record.levelname,
                    "message": msg[:_EVENT_CHARS],
                    "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                    "traceback": self._fmt.formatException(record.exc_info)})
            if len(t.events) >= _EVENT_MAX:
                t.dropped += 1
                return
            t.events.append({"at_ms": t.ms(), "level": record.levelname,
                             "logger": record.name.rsplit(".", 1)[-1],
                             "msg": msg[:_EVENT_CHARS]})
        except Exception:                               # noqa: BLE001
            pass


# ── The per-turn JSON lines files ─────────────────────────────────────────────

_write_lock = threading.Lock()
_pruned_on = None


def turn_log_on() -> bool:
    return os.environ.get("PARORA_TURN_LOG", "1").strip().lower() not in ("0", "false", "off", "no")


def turn_log_days() -> int:
    try:
        return max(1, int(os.environ.get("PARORA_TURN_LOG_DAYS", "30")))
    except ValueError:
        return 30


def turns_dir() -> Path:
    # Read per call: the eval harness sets PARORA_LOG_DIR after import.
    return Path(os.getenv("PARORA_LOG_DIR", str(_DEFAULT_LOG_DIR))) / "turns"


def prune_turn_logs(days: int = None) -> list:
    """Delete turns/<date>.jsonl files older than `days` days; returns their names."""
    days = days or turn_log_days()
    cutoff = (_dt.date.today() - _dt.timedelta(days=days)).isoformat()
    gone = []
    d = turns_dir()
    if not d.is_dir():
        return gone
    for p in d.iterdir():
        # Skip ._ AppleDouble sidecars on exFAT/SMB volumes.
        if p.name.startswith(".") or p.suffix != ".jsonl":
            continue
        if p.stem < cutoff:
            try:
                p.unlink()
                gone.append(p.name)
            except OSError:
                pass
    return gone


def write_turn_record(rec: dict) -> None:
    """Append one turn record to turns/<date of its start>.jsonl. Never raises."""
    global _pruned_on
    if not turn_log_on():
        return
    try:
        d = turns_dir()
        d.mkdir(parents=True, exist_ok=True)
        day = str(rec.get("at", ""))[:10] or _dt.date.today().isoformat()
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with _write_lock:
            with open(d / f"{day}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            today = _dt.date.today().isoformat()
            if _pruned_on != today:
                _pruned_on = today
                gone = prune_turn_logs()
                if gone:
                    logging.getLogger("parora.logging_setup").info(
                        "Turn logs past %d days deleted: %s", turn_log_days(), ", ".join(gone))
    except Exception as e:                              # noqa: BLE001
        logging.getLogger("parora.logging_setup").warning("Turn record not written: %s", e)


# ── Setup ─────────────────────────────────────────────────────────────────────

def setup_logging(component: str) -> logging.Logger:
    """
    Configure (once) and return the logger for one entry point.

    Args:
        component: Short name for this process -- "app", "server", or
                   "app_lite" -- used as the logger name and shown in every
                   line so a shared log file (or shared `docker logs`
                   stream) can be told apart by source.

    Returns:
        A logger under the "parora" namespace, safe to call repeatedly.
    """
    root = logging.getLogger("parora")
    root.setLevel(_LEVEL)

    if not root.handlers:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
        sess = _SessionFilter()

        file_handler = RotatingFileHandler(
            _LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(sess)
        root.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.addFilter(sess)
        root.addHandler(console_handler)

        root.addHandler(_CaptureHandler())

        # This module's own logger, not the component's -- announced once,
        # from whichever entry point happens to initialize logging first.
        root.propagate = False
        logging.getLogger("parora.logging_setup").info(
            "Logging initialized -> %s (level=%s)", _LOG_FILE, logging.getLevelName(_LEVEL)
        )

    return logging.getLogger(f"parora.{component}")
