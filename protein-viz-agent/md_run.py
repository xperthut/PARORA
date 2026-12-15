# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-05
# Summary   : Run and analyse short MD jobs (suggestion.txt S13).
#
#             simulation.py writes inputs; this module runs them. The engine is
#             OpenMM (pip package, OpenCL/CUDA when present, CPU otherwise),
#             driven by md_worker.py in its own process through jobs.py, on the
#             Amber topology tleap built (setup_amber / run_simulation).
#
#             Analysis reads that topology and the DCD with MDAnalysis:
#             backbone RMSD, CA RMSF, and for each ligand its RMSD after
#             fitting the protein, the pocket contacts it keeps and its
#             hydrogen-bond occupancy. "Stayed in the pocket" is a stated
#             threshold on those numbers, reported with them, never a free
#             judgement -- and a 100 ps run says little about binding, which
#             the result says too.
# =============================================================================

import json
import math
import sys
from pathlib import Path

import jobs

HERE = Path(__file__).parent
WORKER = HERE / "md_worker.py"
RATES = jobs.JOBS_DIR / "rates.json"
MAX_PS = 10000.0            # 10 ns: "short"; longer runs belong on a cluster
DEFAULT_PS = 100.0
HEAT_PS = 20.0
EQUIL_PS = 20.0
# ns/day x atoms, before this machine has measured its own (rates.json).
DEFAULT_RATE = {"CUDA": 2.0e7, "HIP": 1.5e7, "OpenCL": 4.0e6, "CPU": 4.0e5}
STAY_RMSD = 2.5             # A, median ligand RMSD over the last 20% of frames
STAY_CONTACTS = 0.5         # fraction of starting pocket contacts kept
CONTACT_A = 4.5
SOLVENT = ("WAT", "HOH", "Na+", "Cl-", "K+")


def available() -> str:
    """"" when OpenMM imports here, else why not."""
    try:
        import openmm  # noqa: F401
        return ""
    except Exception as e:
        return f"OpenMM is not installed in this environment ({e}); pip install openmm"


def best_platform() -> str:
    try:
        import openmm as mm
        names = {mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())}
    except Exception:
        return "CPU"
    return next((n for n in ("CUDA", "HIP", "OpenCL", "CPU") if n in names), "CPU")


def _rate(platform: str) -> float:
    measured = (jobs._read(RATES, {}) or {}).get(platform)
    return float(measured or DEFAULT_RATE.get(platform, DEFAULT_RATE["CPU"]))


def record_rate(job: dict) -> None:
    """Keep this machine's measured speed so the next estimate is its own."""
    prog = job.get("progress") or {}
    if job.get("kind") != "md" or not prog.get("ns_per_day") or not prog.get("atoms"):
        return
    rates = jobs._read(RATES, {}) or {}
    rates[prog.get("platform", "CPU")] = round(prog["ns_per_day"] * prog["atoms"])
    jobs._write(RATES, rates)


def estimate(atoms: int, protocol: str, ps: float, build_needed: bool) -> dict:
    """Rough wall time in seconds, and the numbers it came from."""
    platform = best_platform()
    md_ps = 0.0 if protocol == "minimize" else HEAT_PS + EQUIL_PS + ps
    ns_day = _rate(platform) / max(atoms, 1)
    seconds = (md_ps / 1000.0) / ns_day * 86400 if md_ps else 0.0
    seconds += 10 + atoms / 2000.0                  # load + two minimisations
    seconds += 60 if build_needed else 0            # tleap
    return {"seconds": round(seconds), "platform": platform, "ns_per_day": round(ns_day, 1),
            "atoms": atoms, "md_ps": md_ps}


def human_time(seconds) -> str:
    if seconds is None:
        return "unknown"
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


def start(name: str, build: dict, protocol: str, ps: float, temperature: float,
          pressure: float, ligands: list, source_pdb: str) -> dict:
    """Write spec.json and queue md_worker.py; returns the job status."""
    job_id, path = jobs.new_job("md")
    spec = {"structure": name, "prmtop": str(Path(build["prmtop"]).resolve()),
            "inpcrd": str(Path(build["inpcrd"]).resolve()), "protocol": protocol,
            "picoseconds": ps, "heat_ps": HEAT_PS, "equil_ps": EQUIL_PS,
            "temperature": temperature, "pressure": pressure, "timestep_fs": 2.0,
            "frames": 100, "min_iterations": 2000, "ligands": ligands,
            "source_pdb": str(Path(source_pdb).resolve()), "atoms": build.get("atoms")}
    jobs._write(path / "spec.json", spec)
    return jobs.submit(job_id, [sys.executable, str(WORKER.resolve()), str(path.resolve())],
                       {"structure": name, "protocol": protocol, "picoseconds": ps,
                        "ligands": ligands})


def describe(job: dict) -> str:
    """One line: id, what, state, progress."""
    meta = job.get("meta") or {}
    prog = job.get("progress") or {}
    what = (f"{meta.get('protocol', job.get('kind'))} of {meta.get('structure', '?')}"
            + (f", {meta['picoseconds']:g} ps" if meta.get("protocol") == "md" else ""))
    line = f"{job['id']} ({what}): {job['status']}"
    if job["status"] == "running":
        line += f", stage {prog.get('stage', 'starting')} {100 * prog.get('fraction', 0):.0f}%"
        if prog.get("eta_s") is not None:
            line += f", ~{human_time(prog['eta_s'])} left"
        if prog.get("ns_per_day"):
            line += f" ({prog['ns_per_day']:g} ns/day on {prog.get('platform', '?')})"
    elif job.get("elapsed_s") is not None and job["status"] != "queued":
        line += f" after {human_time(job['elapsed_s'])}"
    if job["status"] == "failed" and prog.get("error"):
        line += f" — {prog['error']}"
    return line


# ═══════════════════════════════════════════════════════════════════════════════
# Analysis
# ═══════════════════════════════════════════════════════════════════════════════

_SAME = {"HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS", "CYM": "CYS",
         "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}


def _source_residues(pdb: str) -> list:
    """[(resname, chain, resseq+icode)] of polymer residues, in file order."""
    out, last = [], None
    try:
        lines = Path(pdb).read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        key = (line[17:20].strip(), line[21].strip(), line[22:27].strip())
        if key != last:
            out.append(key)
            last = key
    return out


def residue_labels(u, source_pdb: str) -> dict:
    """
    topology resid -> "A/ARG12" in the source file's numbering.

    tleap numbers residues 1..N with no chains; the source file's polymer
    residues come in the same order, so they map one to one when the names
    agree. Returns {} when they do not, and callers then say the numbers are
    the topology's own.
    """
    prot = [r for r in u.select_atoms("protein").residues]
    src = _source_residues(source_pdb)
    if len(prot) != len(src):
        return {}
    labels = {}
    for r, (name, chain, num) in zip(prot, src):
        if _SAME.get(r.resname, r.resname)[:3] != _SAME.get(name, name)[:3]:
            return {}
        labels[int(r.resid)] = f"{chain + '/' if chain else ''}{name}{num}"
    return labels


def analyze(job: dict, ligand: str = "") -> dict:
    """Numbers from a finished MD job; writes analysis.json beside it."""
    import numpy as np
    import MDAnalysis as mda
    from MDAnalysis.analysis import align, rms

    path = Path(job["dir"])
    spec = jobs._read(path / "spec.json", {}) or {}
    result = jobs._read(path / "result.json", {}) or {}
    out = {"job": job["id"], "structure": spec.get("structure"),
           "protocol": spec.get("protocol"), "platform": result.get("platform"),
           "energy_kcal": {k: round(result[k], 1) for k in
                           ("start_energy", "minimized_energy", "final_energy") if k in result}}
    if spec.get("protocol") == "minimize" or not (path / "traj.dcd").exists():
        out["files"] = [str(path / f) for f in ("minimized.pdb", "final.pdb")
                        if (path / f).exists()]
        jobs._write(path / "analysis.json", out)
        return out

    u = mda.Universe(spec["prmtop"], str(path / "traj.dcd"), format="DCD")
    labels = residue_labels(u, spec.get("source_pdb", ""))
    out["residue_numbering"] = "source file" if labels else "topology (1..N, no chains)"

    def label(res):
        return labels.get(int(res.resid), f"{res.resname}{res.resid}")

    n = len(u.trajectory)
    frame_ps = result.get("frame_ps") or (spec.get("picoseconds", 0) / max(n, 1))
    out.update({"frames": n, "simulated_ps": spec.get("picoseconds"),
                "frame_ps": round(frame_ps, 3)})
    codes = [ligand.upper()] if ligand else list(spec.get("ligands") or [])
    lig_sel = {c: f"resname {c} and not name H*" for c in codes
               if len(u.select_atoms(f"resname {c}"))}
    rmsd = rms.RMSD(u, u, select="protein and backbone", ref_frame=0,
                    groupselections=list(lig_sel.values())).run()
    r = rmsd.results.rmsd                       # frame, time, backbone, ligands...
    tail = slice(int(0.8 * n), n)
    out["backbone_rmsd_A"] = {"final": round(float(r[-1, 2]), 2),
                              "mean_last20": round(float(r[tail, 2].mean()), 2),
                              "max": round(float(r[:, 2].max()), 2)}

    # RMSF needs the frames superposed first; in memory, the DCD is unchanged.
    align.AlignTraj(u, u, select="protein and name CA", in_memory=True).run()
    ca = u.select_atoms("protein and name CA")
    rmsf = rms.RMSF(ca).run().results.rmsf
    order = np.argsort(rmsf)[::-1][:8]
    out["rmsf_A"] = {"mean": round(float(rmsf.mean()), 2),
                     "most_flexible": [[label(ca[i].residue), round(float(rmsf[i]), 2)]
                                       for i in order]}

    out["ligands"] = {}
    for k, (code, sel) in enumerate(lig_sel.items()):
        lig = u.select_atoms(sel)
        lr = r[:, 3 + k]
        u.trajectory[0]
        pocket = u.select_atoms(f"protein and around {CONTACT_A} ({sel})").residues
        kept = []
        for ts in u.trajectory:
            near = u.select_atoms(f"protein and around {CONTACT_A} ({sel})").residues
            kept.append(len(set(near.resids) & set(pocket.resids)) / max(len(pocket), 1))
        kept = np.array(kept)
        med = float(np.median(lr[tail]))
        frac = float(kept[tail].mean())
        info = {"rmsd_A": {"median_last20": round(med, 2), "max": round(float(lr.max()), 2),
                           "final": round(float(lr[-1]), 2)},
                "pocket_residues": [label(x) for x in pocket],
                "contacts_kept_last20": round(frac, 2),
                "stayed": bool(med < STAY_RMSD and frac >= STAY_CONTACTS),
                "criterion": f"median ligand RMSD over the last 20% of frames < {STAY_RMSD} Å "
                             f"(protein backbone fitted) and ≥ {STAY_CONTACTS:.0%} of the "
                             f"starting pocket contacts (≤ {CONTACT_A} Å) kept"}
        try:
            from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis as HBA
            h = HBA(u, between=[f"resname {code}", "protein"], d_a_cutoff=3.5,
                    d_h_a_angle_cutoff=130).run()
            occ = {}
            for _, d, hh, a, *_ in h.results.hbonds:
                d_at, a_at = u.atoms[int(d)], u.atoms[int(a)]
                partner = a_at if d_at.resname == code else d_at
                mine = d_at if partner is a_at else a_at
                key = f"{mine.name}–{label(partner.residue)} {partner.name}"
                occ[key] = occ.get(key, 0) + 1
            info["hbond_occupancy"] = sorted(([k2, round(v / n, 2)] for k2, v in occ.items()),
                                             key=lambda x: -x[1])[:6]
        except Exception as e:
            info["hbond_occupancy_error"] = str(e)
        out["ligands"][code] = info

    try:
        import csv
        rows = list(csv.DictReader((path / "md.csv").open()))
        temps = [float(r2['Temperature (K)']) for r2 in rows]
        dens = [float(r2['Density (g/mL)']) for r2 in rows]
        out["mean_temperature_K"] = round(sum(temps) / len(temps), 1)
        out["mean_density_g_ml"] = round(sum(dens) / len(dens), 3)
    except Exception:
        pass
    out["files"] = [str(path / f) for f in ("final.pdb", "minimized.pdb", "traj.dcd", "md.csv")
                    if (path / f).exists()]
    jobs._write(path / "analysis.json", out)
    return out


def summary_lines(a: dict) -> list:
    """The analysis as plain sentences, every number taken from `a`."""
    lines = []
    if a.get("protocol") == "minimize" or "backbone_rmsd_A" not in a:
        e = a.get("energy_kcal", {})
        if "minimized_energy" in e:
            lines.append(f"Minimised {a['structure']} ({a.get('platform')}): potential energy "
                         f"{e.get('start_energy', float('nan')):,.1f} → "
                         f"{e['minimized_energy']:,.1f} kcal/mol.")
        return lines
    b = a["backbone_rmsd_A"]
    lines.append(f"{a['job']}: {a['simulated_ps']:g} ps production of {a['structure']}, "
                 f"{a['frames']} frames ({a.get('platform')}). Backbone RMSD from the first "
                 f"frame: {b['mean_last20']:.2f} Å mean over the last 20%, {b['max']:.2f} Å max.")
    if "mean_temperature_K" in a:
        lines.append(f"Mean temperature {a['mean_temperature_K']:g} K, density "
                     f"{a['mean_density_g_ml']:g} g/mL.")
    f = a["rmsf_A"]
    lines.append("Most flexible residues (CA RMSF): " + ", ".join(
        f"{r} {v:.2f} Å" for r, v in f["most_flexible"][:5])
        + f"; mean {f['mean']:.2f} Å."
        + ("" if a.get("residue_numbering") == "source file"
           else " Residue numbers are the topology's own (1..N), not the PDB file's."))
    for code, L in a.get("ligands", {}).items():
        verdict = "stayed in its pocket" if L["stayed"] else "did NOT stay in its pocket"
        lines.append(f"{code} {verdict}: median RMSD {L['rmsd_A']['median_last20']:.2f} Å over "
                     f"the last 20% (max {L['rmsd_A']['max']:.2f} Å), "
                     f"{L['contacts_kept_last20']:.0%} of its {len(L['pocket_residues'])} "
                     f"starting pocket residues still in contact. Criterion: {L['criterion']}.")
        if L.get("hbond_occupancy"):
            lines.append(f"{code} H-bonds (fraction of frames): " + ", ".join(
                f"{k} {v:.0%}" for k, v in L["hbond_occupancy"][:4]) + ".")
    if a.get("simulated_ps", 0) < 1000:
        lines.append(f"Caveat: {a['simulated_ps']:g} ps is a stability check of the starting "
                     f"pose, not a measure of binding affinity or of slow motions.")
    return lines
