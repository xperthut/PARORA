# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Imports, model/Ollama config (configure), storage dirs, session defaults (init_session).

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

import base64
import copy
import filecmp
import functools
import os
import json
import logging
import math
import re
import shutil
import sys
import threading
import time
import uuid
import requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
from ollama import Client, ResponseError
from analysis_tools import (
    summarize_chains_from_universe,
    list_residues_from_universe,
    bfactor_summary_from_universe,
    measure_distance_from_universe,
    nearby_residues_from_universe,
    measure_angle_from_universe,
    measure_dihedral_from_universe,
    contact_detection_from_universe,
    salt_bridge_detection_from_universe,
    hydrogen_bond_detection_from_universe,
    HBOND_MIN_DISTANCE,
    nearby_residues_from_universe,
    measure_angle_from_universe,
    measure_dihedral_from_universe,
)

from parora_agent.runtime import state
from parora_agent import runtime as rt

# MDAnalysis is optional — structural analysis features degrade gracefully
mda = None
try:
    import MDAnalysis as mda  # type: ignore[no-redef]
    MDA_AVAILABLE = True
except ImportError:
    MDA_AVAILABLE = False

# PyMOL ray tracing is optional. pymol_render never imports pymol itself — it
# shells out to a PyMOL-capable interpreter — so this import is safe even when
# PyMOL is absent from the Streamlit environment.
try:
    import pymol_render
    PYMOL_AVAILABLE = pymol_render.pymol_available()
except Exception:
    pymol_render = None
    PYMOL_AVAILABLE = False

# Sequence browsing parses PDB records directly, with no MDAnalysis dependency,
# so the residue picker keeps working when MDAnalysis fails to import.
import sequence_utils as squ

# Composition report (chains, residues, ligands, cofactors). Parses PDB records
# directly, so it needs neither MDAnalysis nor a network call.
import structure_report as srep

# Non-covalent interaction detection — salt bridges, hydrogen bonds,
# disulfides, stacking, cation-pi, metal coordination.
import interactions as ixn

# Secondary structure (DSSP, optional external binary) and fold/topology
# classification (CATH/SCOP via PDBe's SIFTS REST API).
import topology as topo

# Structure-based fold/homology search (Foldseek, optional external binary +
# reference database) — the fallback when CATH/SCOP has nothing to key on.
import structure_search as fsk

# Zero-shot mutation-effect scoring with ESM-2 (optional: torch lives in a
# separate interpreter, driven as a subprocess — same pattern as PyMOL).
import esm_tools as esm

# Binding-pocket / druggability detection (fpocket, optional external binary)
# — candidate sites from the fold itself, bound ligand or not.
import pockets as pkt

# S14 science backends, each optional and each discovered at runtime:
# per-residue conservation (MMseqs2 + a local sequence database), ligand
# docking (AutoDock Vina/Meeko/RDKit in their own env), structure prediction
# (ESMFold in the torch env ESM-2 already uses), ΔΔG from a real force field
# (FoldX or Rosetta, licensed — never installed automatically) and the
# literature (Europe PMC over HTTP, no binary at all).
import conservation as cons
import ddg
import docking as dk
import esmfold as ef
import literature as lit

# S15: workflow recipes — named step lists that become the plan directly.
import recipes as rcp

# Geometric measurement — distances, angles, contact shells. Reads coordinates
# from the PDB records directly, so it works without MDAnalysis.
import measure as mz

# Rigid-body superposition. Imports MDAnalysis/Biopython defensively and
# reports its own availability, so the module is always safe to import.
import superpose as sup

# Structure preparation — one NMR state instead of twenty, one conformation
# instead of two, the cryoprotectant gone, hydrogens present or deliberately
# absent, and a list of what is still wrong. Pure PDB-record editing, so it
# works wherever the app does; `reduce` is used for hydrogens.
import prepare as prp

# Quantum chemistry: cut a QM region out of a structure and write the input
# for Gaussian, ORCA or Psi4; and ONIOM QM/MM on top of an Amber topology.
import oniom
import quantum as qm

# Simulation setup — Amber topology (it runs tleap and antechamber for real),
# GROMACS run files and Rosetta job files.
import simulation as sim

# Jobs (S13): a disk-backed queue that runs minimisation / short MD with
# OpenMM in a worker process, and MDAnalysis analysis of the trajectory.
import jobs
import md_run

# Membrane embedding — orient a membrane protein across the bilayer and pack
# lipids around it with PACKMOL-Memgen. Shells out to AmberTools rather than
# importing it, and reports its own availability, so the import is always safe.
import membrane as mem

# Protein-level lookup: a name ("insulin receptor", "EGFR", "P06213") resolved
# through UniProt to every PDB structure of that protein, with what each one
# covers, at what resolution, with which ligands. The layer above the viewer:
# it answers "which file do I want" before anything is loaded.
import Protein_accession as pacc

from parora_logging import setup_logging
import parora_logging as _plog
from parora_config import get_config
from rag_grounding import DocRanker, all_examples, format_grounding

log = setup_logging("app")


def _session_id_lookup():
    """This session's id, for the session tag on log lines outside a turn (S22).
    Only where a session is in scope: a bound FastAPI session or a live
    Streamlit script run — never st.session_state from a stray thread."""
    if rt._bound.get() is None and not rt.in_streamlit():
        return None
    return state.get("session_id")


_plog.set_session_lookup(_session_id_lookup)


# ── Model + Ollama host: driven by config.yaml, env vars still win ────────────
ENTRY_POINT = "app"             # which config.yaml entry point (configure())
_CFG = get_config("app")
OLLAMA_HOST = _CFG["ollama_host"]
MODEL = _CFG["model"]

# Ollama allocates a KV cache for the whole context it is given, and when
# num_ctx is left unset it uses the model's full trained window (32,768 for
# qwen2.5:7b). config.yaml's default of 16k is still far more than a turn of
# this app ever uses and keeps the KV cache modest on top of the model's
# quantized weights.
def _ollama_options(cfg: dict) -> dict:
    opts = {"temperature": cfg["temperature"], "num_ctx": cfg["num_ctx"]}
    if cfg["num_predict"] > 0:       # cap a reply that never ends (config.yaml)
        opts["num_predict"] = cfg["num_predict"]
    return opts


class _FallbackClient:
    """
    Ollama client that moves to a second server when the first cannot be
    reached (OLLAMA_FALLBACK_HOST): a remote GPU box that drops off the Wi-Fi
    sends the call to the local Ollama instead of failing the request. Only a
    failed connection switches — a reached server that answers slowly still
    runs into the request timeout. After a switch the fallback is used for
    STICK seconds, so each call does not pay the connect timeout again.
    `fallbacks` counts calls served by the fallback (the eval reports it:
    those calls' latency is the other machine's).
    """
    STICK = 120

    def __init__(self, primary: Client, fallback: Client, hosts: tuple):
        self.primary, self.fallback, self.hosts = primary, fallback, hosts
        self.fallbacks, self._until = 0, 0.0

    def chat(self, *a, **kw):
        if time.time() < self._until:
            self.fallbacks += 1
            self.last_host = self.hosts[1]
            return self.fallback.chat(*a, **kw)
        try:
            self.last_host = self.hosts[0]
            return self.primary.chat(*a, **kw)
        except (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout) as e:
            log.warning("Ollama at %s unreachable (%s) — using %s for %d s",
                        self.hosts[0], type(e).__name__, self.hosts[1], self.STICK)
            self._until = time.time() + self.STICK
            self.fallbacks += 1
            self.last_host = self.hosts[1]
            return self.fallback.chat(*a, **kw)

    def __getattr__(self, name):
        return getattr(self.primary, name)


class _RetryClient:
    """
    Sends a call again, unchanged, when Ollama aborted the reply as a token
    loop ("prediction aborted, token repeat limit reached", HTTP 500). At
    temperature 0 qwen2.5:14b now and then repeats one token until the server
    stops it; the same request sent again usually completes (recipe-overview
    failed this way once in the 212-case run of 20261217-234924 and passed 3/3
    alone). Only this error is retried, and the retry is the identical request,
    so model input for every other call stays byte-identical. `retries` counts
    them.
    """
    TRIES = 2

    def __init__(self, inner, host: str = ""):
        self.inner, self.retries, self.host = inner, 0, host

    def chat(self, *a, **kw):
        t0, tries = time.monotonic(), 0
        try:
            for attempt in range(self.TRIES):
                tries = attempt + 1
                try:
                    resp = self.inner.chat(*a, **kw)
                    _note_llm_call(self, kw, resp, t0, tries, None)
                    return resp
                except ResponseError as e:
                    if "repeat limit" not in str(e) or attempt == self.TRIES - 1:
                        raise
                    self.retries += 1
                    log.warning("Ollama aborted a token loop (%s) — sending the call again", e)
        except Exception as e:
            _note_llm_call(self, kw, None, t0, tries, e)
            raise

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _llm_caller() -> str:
    """Which part of the agent made a model call: the first agent module up the stack."""
    f = sys._getframe(2)
    while f is not None:
        name = f.f_globals.get("__name__", "")
        if name.startswith("parora_agent.") and name != "parora_agent.config":
            return name.rsplit(".", 1)[-1]
        f = f.f_back
    return "?"


def _note_llm_call(client, kw: dict, resp, t0: float, tries: int, err) -> None:
    """S22: one model call's timing and token counts into the running turn's
    record. Reads the response only; never touches what is sent. Never raises."""
    if _plog.current_turn() is None:
        return
    try:
        def get(k):
            v = getattr(resp, k, None)
            if v is None and isinstance(resp, dict):
                v = resp.get(k)
            return v

        def ms(k):
            v = get(k)
            return round(v / 1e6) if isinstance(v, (int, float)) else None

        entry = {"caller": _llm_caller(), "model": kw.get("model"),
                 "host": getattr(client.inner, "last_host", None) or client.host,
                 "ms": int((time.monotonic() - t0) * 1000), "tries": tries,
                 "tools_offered": len(kw.get("tools") or []),
                 "messages": len(kw.get("messages") or [])}
        if resp is not None:
            entry.update({"prompt_tokens": get("prompt_eval_count"),
                          "eval_tokens": get("eval_count"),
                          "load_ms": ms("load_duration"),
                          "prompt_ms": ms("prompt_eval_duration"),
                          "eval_ms": ms("eval_duration"),
                          "done_reason": get("done_reason")})
        if err is not None:
            entry["error"] = f"{type(err).__name__}: {err}"[:500]
        _plog.note_llm(entry)
    except Exception:                                   # noqa: BLE001
        pass


def _ollama_client(cfg: dict):
    # Per-call time limit (httpx read timeout): a stuck call fails as an
    # "Ollama error" reply instead of holding the request for an hour. Connecting
    # gets 10 s: a host that is gone otherwise holds the call for the full limit.
    t = cfg["request_timeout"]
    timeout = httpx.Timeout(t if t > 0 else None, connect=10)
    primary = Client(host=cfg["ollama_host"], timeout=timeout)
    fb = cfg.get("fallback_host") or ""
    if not fb or fb.rstrip("/") == cfg["ollama_host"].rstrip("/"):
        return _RetryClient(primary, cfg["ollama_host"])
    return _RetryClient(_FallbackClient(primary, Client(host=fb, timeout=timeout),
                                        (cfg["ollama_host"], fb)), cfg["ollama_host"])


OLLAMA_OPTIONS = _ollama_options(_CFG)
REQUEST_TIMEOUT = _CFG["request_timeout"]

# Hold the model in memory between messages, so a pause in the conversation
# does not cost a reload from disk on the next one.
KEEP_ALIVE = _CFG["keep_alive"]

# Reasoning models (qwen3) think before every tool call unless told not to;
# None leaves the flag unsent for models that have no thinking mode.
THINK = _CFG["think"]
ollama_client = _ollama_client(_CFG)


def configure(entry_point: str = "app") -> None:
    """Use config.yaml's settings for `entry_point` ("app", "app_lite", "server")."""
    global _CFG, OLLAMA_HOST, MODEL, OLLAMA_OPTIONS, KEEP_ALIVE, THINK, ollama_client, \
        REQUEST_TIMEOUT, ENTRY_POINT
    ENTRY_POINT = entry_point
    _CFG = get_config(entry_point)
    OLLAMA_HOST = _CFG["ollama_host"]
    MODEL = _CFG["model"]
    OLLAMA_OPTIONS = _ollama_options(_CFG)
    REQUEST_TIMEOUT = _CFG["request_timeout"]
    KEEP_ALIVE = _CFG["keep_alive"]
    THINK = _CFG["think"]
    ollama_client = _ollama_client(_CFG)



@rt.cache_resource(show_spinner=False)
def _log_startup_once() -> bool:
    """
    Log one summary of what's actually available in this environment.

    Runs exactly once per process -- st.cache_resource, not a plain module
    global, because Streamlit re-executes this whole script on every chat
    message, and a plain global would be reset (and this would re-log) on
    every single turn.
    """
    log.info("PARORA app.py starting -- model=%s ollama_host=%s", MODEL, OLLAMA_HOST)
    log.info("MDAnalysis available: %s", MDA_AVAILABLE)
    log.info("PyMOL available: %s (PYMOL_PYTHON=%s)",
             PYMOL_AVAILABLE, os.getenv("PYMOL_PYTHON", "<not set>"))
    amber = mem.find_backend()
    if amber["ready"]:
        log.info("AmberTools backend ready: amberhome=%s", amber["amberhome"])
    else:
        log.warning("AmberTools backend not ready: %s", amber["detail"] or "not found")
    return True


_log_startup_once()

# ── Storage ───────────────────────────────────────────────────────────────────
# PDB files downloaded during the session are cached here to avoid re-fetching
STRUCTURES_DIR = Path("./structures")
STRUCTURES_DIR.mkdir(exist_ok=True)

# Membrane builds get their own directory per job: PACKMOL-Memgen writes a
# dozen intermediate files into its working directory and reuses them by name,
# so two builds sharing a directory would read each other's leftovers.
MEMBRANES_DIR = Path("./membranes")
MEMBRANES_DIR.mkdir(exist_ok=True)

# Cleaned-up structures, and the leap scripts generated alongside them.
PREPARED_DIR = Path("./prepared")
PREPARED_DIR.mkdir(exist_ok=True)

# One directory per simulation setup: topology, coordinates, run inputs and
# the ligand parameters they depend on all have to travel together.
SIMULATIONS_DIR = Path("./simulations")
SIMULATIONS_DIR.mkdir(exist_ok=True)

# ── Session state defaults ────────────────────────────────────────────────────
# Initialise every key on first run; subsequent reruns leave existing values.
_confirm_env = os.environ.get("PARORA_CONFIRM", "auto").strip().lower()
defaults = {
    "messages":      [],        # chat history shown in the left panel
    "debug_logs":    [],        # internal tool-call trace for the debug expander
    "structures":    [],        # every loaded structure — see register_structure()
    "active_sid":    None,      # sid of the structure analysis tools operate on
    "pdb_id":        None,      # active PDB accession
    "pdb_path":      None,      # local path of the downloaded .pdb file
    "universe":      None,      # MDAnalysis Universe object (lazy-loaded)
    "selections":    {},        # name → NGL selection string (named selections)
    "representations": [],      # list of {type, selection, color, transparency}
    "background":    "black",   # NGL viewer background colour
    "camera_target": None,      # NGL selection to zoom/focus on after load
    "render_path":   None,      # path of the most recent PyMOL ray-traced PNG
    "render_msg":    None,      # status line from the most recent render
    "superpose_msg": None,      # result line from the most recent superposition
    "measurements":  [],        # distances drawn in the viewer — see _remember_measurement
    "interactions":  [],        # detected interactions drawn in the viewer
    "interaction_msg": None,    # report text from the most recent scan
    "protein_query":   "",      # last protein name looked up
    "protein_hits":    [],      # UniProt entries matching that name
    "protein_profile": None,    # full profile of the chosen UniProt entry
    "protein_msg":     None,    # status line from the most recent lookup
    "prepared":        {},      # pdb_id → {path, report, finding} for cleaned copies
    "prepare_msg":     None,    # status line from the most recent preparation
    "qm_region":       None,    # the most recent QM region and its inputs
    "oniom_model":     None,    # the most recent ONIOM layering
    "ligand_params":   {},      # (structure, code) → {mol2, frcmod, charge, note}
    "amber_build":     None,    # the most recent tleap result
    "job_watch":       {},      # job id → {request, analyze, notified} — see _jobs_poll_ui (S13)
    "membrane_job":    None,    # the running or finished membrane build
    "membrane_msg":    None,    # status line from the most recent membrane step
    "oriented":        {},      # pdb_id → {path, info, source} for oriented copies
    "focus":           None,    # the protein the conversation is about — see set_focus
    "annotations":     [],      # text labels pinned to regions — see tool_add_label
    "label_msg":       None,    # status line from the most recent labelling action
    "active_only":     False,   # draw only the active structure — see _viewer_payload
    "viewer_seq":      0,       # last viewer event applied — see handle_viewer_event
    "toolbar_open":    None,    # (top, sub) of the open toolbar dialog — see _toolbar_dialog
    "facts":           [],      # every successful agent tool result — see _remember (S5)
    "request_no":      0,       # chat requests run_agent has handled
    "offered_tools":   [],      # tool schemas offered so far, append-only — see _offer_tools (S10)
    "last_tools":      [],      # tools the previous request ran (S10)
    "last_workflow":   None,    # previous request's plan / calls, for save_recipe (S15)
    "undo_stack":      [],      # scene before each changing request — see _push_undo (S9)
    "project":         None,    # {slug, name} of the saved project — see persist.py (S17)
    # When to ask before acting — see _confirm_reason (S9): "always", "auto"
    # (writes the request did not name) or "never".
    "confirm_before":  (_confirm_env if _confirm_env in ("always", "auto", "never")
                        else "auto"),
}


def init_session() -> None:
    """
    Give the current session every key it lacks. Under Streamlit run this on
    every rerun (it leaves existing values); elsewhere once per new session.
    Values are deep-copied: this module is imported once per process, so a
    shared default list would leak one session's chat into the next.
    """
    for k, v in defaults.items():
        if k not in state:
            state[k] = copy.deepcopy(v)
    session_id()


def session_id() -> str:
    """
    This session's id (S22): 8 hex characters, made on first use. It tags
    every parora.log line ("<id>#<turn>") and every turn record, so a prose
    line can be tied to its turn. Not the FastAPI cookie (that is a
    credential and is never logged), and not kept with a project — a
    reopened project is a new session's work.
    """
    sid = state.get("session_id")
    if not sid:
        sid = state["session_id"] = uuid.uuid4().hex[:8]
    return sid


__all__ = [n for n in list(globals()) if not n.startswith("__")]
