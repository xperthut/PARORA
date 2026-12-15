# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : Structure prediction (S14.3) — ESMFold, run locally.
#
#             Streamlit-side bridge to fold_worker.py, which runs in the
#             torch + transformers interpreter ESM-2 already needs
#             (ESM_PYTHON / a conda env named *esm*/*torch*). Nothing here
#             imports torch.
#
#             For a sequence with no experimental PDB entry and no AlphaFold
#             DB model, this is the last resort PARORA has — and it is
#             labelled as a prediction everywhere: pLDDT per residue goes in
#             the B-factor column (AlphaFold DB convention, so the viewer's
#             B-factor colouring shows confidence), and app.py reports the
#             pTM and the low-confidence stretches with the model.
#
#             ESMFold is a single-sequence predictor: no MSA, no templates,
#             no database search, nothing uploaded. The checkpoint
#             (facebook/esmfold_v1, ~8.4 GB) must already be in the Hugging
#             Face cache; it runs with HF_HUB_OFFLINE=1 and is never fetched
#             silently.
# =============================================================================

import json
import os
import re
import subprocess
import sys
from pathlib import Path

RESULT_MARKER = "__ESMFOLD_RESULT__"
WORKER = Path(__file__).parent / "fold_worker.py"
DEFAULT_MODEL = "facebook/esmfold_v1"
PREDICTED_DIR = Path("./predicted")

MAX_RESIDUES = 700
# Trunk attention chunking: slower, far less memory. Only long sequences need it.
CHUNK_OVER = 200
CHUNK_SIZE = 64

# pLDDT bands, as the AlphaFold DB documents them.
BANDS = [(90, "very high (pLDDT ≥ 90)"), (70, "confident (70-90)"),
         (50, "low (50-70)"), (0, "very low (< 50)")]
CONFIDENT = 70.0

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def model_name() -> str:
    return os.getenv("ESMFOLD_MODEL", DEFAULT_MODEL)


_cached = {}
_PROBE = (
    "import sys, torch, transformers\n"
    "from transformers import EsmForProteinFolding\n"
    "from huggingface_hub import try_to_load_from_cache as t\n"
    "ok = all(isinstance(t(sys.argv[1], f), str)\n"
    "         for f in ('config.json', 'pytorch_model.bin'))\n"
    "print('ok' if ok else 'nomodel')\n"
)


def find_python(force_rescan: bool = False):
    """
    (interpreter, model_cached) for an environment that can run ESMFold.

    Same candidates as esm_tools.find_esm_python — the checkpoint is
    different, so it is probed separately.
    """
    key = model_name()
    if key in _cached and not force_rescan:
        return _cached[key]
    import esm_tools as esm      # shares the env discovery, imports no torch

    candidates = [os.getenv("ESMFOLD_PYTHON"), os.getenv("ESM_PYTHON"), sys.executable]
    candidates += esm._conda_candidates()
    fallback = (None, False)
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe, "-c", _PROBE, key], capture_output=True,
                               text=True, timeout=120)
        except Exception:
            continue
        out = r.stdout.strip()
        if r.returncode == 0 and out == "ok":
            _cached[key] = (exe, True)
            return _cached[key]
        if r.returncode == 0 and out == "nomodel" and fallback[0] is None:
            fallback = (exe, False)
    _cached[key] = fallback
    return fallback


def available() -> bool:
    exe, cached = find_python()
    return exe is not None and cached


def unavailable_reason() -> str:
    exe, cached = find_python()
    if exe is None:
        return ("Structure prediction unavailable — no Python environment with torch + "
                "transformers was found. Set ESMFOLD_PYTHON (or ESM_PYTHON), or install "
                "one: conda create -n esm -c conda-forge python=3.11 pytorch transformers "
                "(bash run.sh does this for you).")
    return (f"Structure prediction unavailable — the {model_name()} checkpoint (~8.4 GB) is "
            f"not in the Hugging Face cache (interpreter: {exe}). Download it once with "
            "'bash setup_tools.sh' or 'bash run.sh'; it then runs fully offline.")


def clean_sequence(text: str) -> tuple:
    """
    (sequence, note) from whatever the user pasted: FASTA, spaces, lower case.

    Non-standard letters become 'X'; ESMFold folds them as unknown residues.
    """
    body = "\n".join(l for l in (text or "").splitlines() if not l.startswith(">"))
    raw = re.sub(r"[^A-Za-z]", "", body).upper()
    seq = "".join(c if c in AMINO_ACIDS else "X" for c in raw)
    n_x = seq.count("X")
    note = (f"{n_x} residue(s) of the sequence are not standard amino acids and were folded "
            "as unknown (X)" if n_x else "")
    return seq, note


def band(plddt: float) -> str:
    for cutoff, text in BANDS:
        if plddt >= cutoff:
            return text
    return BANDS[-1][1]


def low_confidence_ranges(plddt: list, cutoff: float = CONFIDENT) -> list:
    """[(start, end)] 1-based residue ranges scoring below cutoff."""
    out, start = [], None
    for i, p in enumerate(plddt, 1):
        if p < cutoff and start is None:
            start = i
        elif p >= cutoff and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(plddt)))
    return out


def predict(sequence: str, out_path, timeout: int = 3600) -> tuple:
    """
    Fold one sequence with ESMFold and write the model to out_path.

    Returns:
        (ok, message, result). result = {path, plddt, mean_plddt, ptm,
        device, seconds, model, length}.
    """
    exe, cached = find_python()
    if exe is None or not cached:
        return False, unavailable_reason(), {}
    seq, _ = clean_sequence(sequence)
    if len(seq) < 10:
        return False, "Sequence too short to fold (fewer than 10 residues).", {}
    if len(seq) > MAX_RESIDUES:
        return False, (f"Sequence is {len(seq)} residues; this local ESMFold path is limited to "
                       f"{MAX_RESIDUES} (the folding trunk's memory grows with the square of "
                       "the length). Fold a domain, or use a GPU service for the full chain."), {}
    job = {"sequence": seq, "model": model_name()}
    if len(seq) > CHUNK_OVER:
        job["chunk_size"] = CHUNK_SIZE
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    try:
        proc = subprocess.run([exe, str(WORKER)], input=json.dumps(job), capture_output=True,
                              text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, f"ESMFold timed out after {timeout} s.", {}
    res = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                res = json.loads(line[len(RESULT_MARKER):])
            except ValueError:
                res = None
            break
    if res is None:
        tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-4:])
        return False, f"ESMFold produced no result (exit {proc.returncode}). {tail}", {}
    if not res.get("ok"):
        return False, f"ESMFold failed: {res.get('error', 'unknown error')}", {}

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plddt = res["plddt"]
    header = [
        f"REMARK   PREDICTED MODEL - ESMFold ({res['model']}), single sequence, no MSA, "
        "no templates.",
        f"REMARK   Mean pLDDT {sum(plddt) / len(plddt):.1f}, pTM {res.get('ptm')}; pLDDT "
        "(0-100) is in the B-factor column.",
        "REMARK   This is a computational prediction, not an experimental structure.",
    ]
    out_path.write_text("\n".join(header) + "\n" + res["pdb"])
    return True, "", {"path": str(out_path), "plddt": plddt,
                      "mean_plddt": round(sum(plddt) / len(plddt), 1),
                      "ptm": res.get("ptm"), "device": res.get("device"),
                      "seconds": res.get("seconds"), "model": res["model"],
                      "length": len(seq), "sequence": seq}
