# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : ESMFold structure-prediction worker (S14.3). Runs inside the
#             torch + transformers interpreter (NOT the Streamlit env), reads
#             a JSON job on stdin, folds one sequence, writes a PDB, and
#             prints the result on a single RESULT_MARKER line.
#
#             ESMFold (Lin et al. 2023, Science): the ESM-2 3B language model
#             plus a folding head — no MSA, no templates, so one sequence is
#             enough and nothing is searched or uploaded. The pLDDT per
#             residue (0-100, the model's own confidence) is written into the
#             B-factor column, which is what the AlphaFold DB does too, so
#             the viewer's B-factor colouring reads it as confidence.
#
#             Invoked as a subprocess by esmfold.py, same pattern as
#             esm_worker.py. Runs offline (HF_HUB_OFFLINE, set by the caller).
#             Keep Python 3.10-compatible.
# =============================================================================

import json
import sys
import time

RESULT_MARKER = "__ESMFOLD_RESULT__"
# The folding trunk's attention is quadratic in length; past this a laptop
# runs out of memory rather than slowly finishing.
MAX_RESIDUES = 700


def _emit(obj):
    print(RESULT_MARKER + json.dumps(obj))
    sys.stdout.flush()


def _rescale_bfactors(pdb: str) -> str:
    """
    pLDDT from 0-1 to 0-100 in the B-factor column.

    transformers writes the model's own 0-1 confidence there; the AlphaFold
    DB writes 0-100, and PARORA's B-factor tools and colouring read the
    AlphaFold convention.
    """
    out = []
    for line in pdb.splitlines(True):
        if line.startswith(("ATOM  ", "HETATM")):
            try:
                b = float(line[60:66]) * 100.0
                line = line[:60] + f"{min(b, 999.99):6.2f}" + line[66:]
            except ValueError:
                pass
        out.append(line)
    return "".join(out)


def fold(job):
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    seq = job["sequence"].upper()
    model_name = job.get("model", "facebook/esmfold_v1")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = EsmForProteinFolding.from_pretrained(model_name, low_cpu_mem_usage=True)
    model.eval()
    # ESMFold's own guidance for low memory: chunk the trunk's attention and
    # keep the LM in float16 where the device supports it. CPU float16 is
    # slower than float32, so only the GPU paths are halved.
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    model.to(device)
    if device == "cuda":
        model.esm = model.esm.half()
        torch.backends.cuda.matmul.allow_tf32 = True
    chunk = job.get("chunk_size")
    if chunk:
        model.trunk.set_chunk_size(int(chunk))

    started = time.time()
    inputs = tok([seq], return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    pdb = _rescale_bfactors(model.output_to_pdb(out)[0])
    plddt = out["plddt"][0, :, 1].cpu().tolist()      # CA atom's pLDDT per residue
    ptm = float(out["ptm"].item()) if "ptm" in out else None
    return {"ok": True, "pdb": pdb, "plddt": [round(p * 100, 1) for p in plddt],
            "ptm": None if ptm is None else round(ptm, 3), "device": device,
            "seconds": round(time.time() - started, 1), "model": model_name}


def main():
    job = json.loads(sys.stdin.read())
    try:
        if len(job.get("sequence", "")) > MAX_RESIDUES:
            raise ValueError(f"sequence longer than {MAX_RESIDUES} residues")
        _emit(fold(job))
    except Exception as e:
        _emit({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
