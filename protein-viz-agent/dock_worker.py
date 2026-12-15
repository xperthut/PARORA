# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : AutoDock Vina docking worker (S14.2). Runs inside the docking
#             interpreter (vina + meeko + rdkit, NOT the Streamlit env), reads
#             a JSON job on stdin, docks one ligand into one box, and prints
#             the result on a single RESULT_MARKER line.
#
#             Receptor: Meeko's mk_prepare_receptor (template matching adds
#             polar hydrogens, Gasteiger charges; residues that match no
#             template are deleted and reported). Ligand: RDKit 3D embedding
#             from SMILES (ETKDGv3 + MMFF), Meeko PDBQT. Docking: Vina 1.2
#             Python API (Eberhardt et al. 2021), vina scoring function.
#             Redocking a ligand the file already has: the top pose's
#             symmetry-aware heavy-atom RMSD to the crystal pose, no fitting.
#
#             Invoked as a subprocess by docking.py, same pattern as
#             esm_worker.py / pymol_worker.py. Keep Python 3.10-compatible.
# =============================================================================

import json
import os
import re
import subprocess
import sys
from pathlib import Path

RESULT_MARKER = "__DOCK_RESULT__"


def _emit(obj):
    print(RESULT_MARKER + json.dumps(obj))
    sys.stdout.flush()


def _prepare_receptor(pdb: Path, out_base: Path) -> dict:
    """Receptor PDBQT via mk_prepare_receptor; returns {pdbqt, deleted, log}."""
    script = Path(sys.executable).parent / "mk_prepare_receptor.py"
    cmd = [sys.executable, str(script), "--read_pdb", str(pdb), "-o", str(out_base), "-p",
           "--delete_bad_res", "--default_altloc", "A"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    log = (r.stdout + "\n" + r.stderr).strip()
    pdbqt = Path(str(out_base) + ".pdbqt")
    if not pdbqt.exists():
        raise RuntimeError("receptor preparation failed: " + " | ".join(log.splitlines()[-4:]))
    # Meeko names residues it could not template as "A:123" in its log.
    deleted = sorted(set(re.findall(r"\b([A-Za-z0-9]{1,2}:-?\d+[A-Z]?)\b",
                                    "\n".join(l for l in log.splitlines()
                                              if "delet" in l.lower() or "no template" in l.lower()
                                              or "unmatched" in l.lower()))))
    return {"pdbqt": str(pdbqt), "deleted": deleted, "log": log[-1500:]}


def _prepare_ligand(smiles: str, seed: int):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not read the SMILES '{smiles}'")
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:      # salts / counter-ions: dock the largest piece
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(molh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(molh, params) != 0:
            raise ValueError("RDKit could not build 3D coordinates for this ligand")
    try:
        AllChem.MMFFOptimizeMolecule(molh, maxIters=2000)
    except Exception:
        pass
    setups = MoleculePreparation().prepare(molh)
    text, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(f"Meeko could not write the ligand: {err}")
    return mol, text


def _pose_mols(poses_pdbqt: str):
    """RDKit molecules (with hydrogens as docked), one per pose."""
    from meeko import PDBQTMolecule, RDKitMolCreate
    from rdkit import Chem

    pmol = PDBQTMolecule(poses_pdbqt, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(pmol)
    mol = mols[0]
    out = []
    for conf in mol.GetConformers():
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(Chem.Conformer(conf), assignId=True)
        out.append(m)
    return out


def _crystal_rmsd(pose, crystal_pdb: str, template):
    """Symmetry-aware heavy-atom RMSD, no superposition; None if the crystal ligand cannot be matched."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    ref = Chem.MolFromPDBFile(crystal_pdb, removeHs=True, sanitize=False)
    if ref is None:
        return None
    try:
        # RemoveAllHs, not RemoveHs: a hydrogen written explicitly in the
        # SMILES ("[H]N=C(...)N" for benzamidine) survives RemoveHs and then
        # matches nothing in the deposited heavy-atom ligand.
        ref = AllChem.AssignBondOrdersFromTemplate(Chem.RemoveAllHs(template), ref)
        return float(rdMolAlign.CalcRMS(Chem.RemoveAllHs(pose), ref))
    except Exception:
        return None


def _pose_pdb_lines(pose, resname: str, chain: str = "L") -> list:
    """HETATM records for one pose (heavy atoms and polar H as docked)."""
    from rdkit import Chem

    conf = pose.GetConformer()
    lines, counts = [], {}
    for a in pose.GetAtoms():
        el = a.GetSymbol()
        counts[el] = counts.get(el, 0) + 1
        name = f"{el}{counts[el]}"[:4]
        p = conf.GetAtomPosition(a.GetIdx())
        lines.append("HETATM{:5d} {:<4s} {:>3s} {:1s}{:4d}    {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}"
                     "          {:>2s}\n".format(a.GetIdx() + 1, name if len(name) == 4 else " " + name,
                                                 resname[:3], chain, 1, p.x, p.y, p.z, 1.0, 0.0,
                                                 el.upper() if len(el) == 1 else el))
    return lines


def dock(job: dict) -> dict:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from vina import Vina

    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rec = _prepare_receptor(Path(job["receptor_pdb"]), out / "receptor")
    seed = int(job.get("seed", 42))
    template, lig_pdbqt = _prepare_ligand(job["smiles"], seed)
    (out / "ligand.pdbqt").write_text(lig_pdbqt)

    v = Vina(sf_name="vina", seed=seed, verbosity=0,
             cpu=int(job.get("cpu", 0)))
    v.set_receptor(rec["pdbqt"])
    v.set_ligand_from_string(lig_pdbqt)
    v.compute_vina_maps(center=list(job["center"]), box_size=list(job["size"]))
    n = int(job.get("n_poses", 9))
    v.dock(exhaustiveness=int(job.get("exhaustiveness", 8)), n_poses=n)
    poses = v.poses(n_poses=n)
    (out / "poses.pdbqt").write_text(poses)
    energies = v.energies(n_poses=n)

    mols = _pose_mols(poses)
    writer = Chem.SDWriter(str(out / "poses.sdf"))
    results = []
    for i, (m, e) in enumerate(zip(mols, energies), 1):
        m.SetProp("_Name", f"pose {i}")
        m.SetProp("vina_score_kcal_mol", f"{e[0]:.2f}")
        writer.write(m)
        rmsd = (_crystal_rmsd(m, job["crystal_ligand_pdb"], template)
                if job.get("crystal_ligand_pdb") else None)
        # energies() columns: total, inter, intra, torsions, -intra.
        results.append({"pose": i, "score": round(float(e[0]), 2),
                        "inter": round(float(e[1]), 2), "intra": round(float(e[2]), 2),
                        "crystal_rmsd": None if rmsd is None else round(rmsd, 2)})
    writer.close()

    resname = (job.get("resname") or "LIG")[:3].upper()
    receptor_lines = [l for l in Path(job["receptor_pdb"]).read_text().splitlines(True)
                      if l.startswith(("ATOM", "HETATM", "TER"))]
    complex_pdb = out / "complex_top_pose.pdb"
    complex_pdb.write_text(
        f"REMARK   Docked with AutoDock Vina {getattr(sys.modules['vina'], '__version__', '')}; "
        f"pose 1, score {results[0]['score']:.2f} kcal/mol (Vina score, not a measured "
        "affinity)\n" + "".join(receptor_lines) + "TER\n"
        + "".join(_pose_pdb_lines(mols[0], resname)) + "END\n")
    return {"ok": True, "poses": results, "deleted_residues": rec["deleted"],
            "ligand_heavy_atoms": template.GetNumHeavyAtoms(),
            "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(template)),
            "files": {"complex": str(complex_pdb), "poses_sdf": str(out / "poses.sdf"),
                      "poses_pdbqt": str(out / "poses.pdbqt"),
                      "receptor_pdbqt": rec["pdbqt"], "ligand_pdbqt": str(out / "ligand.pdbqt")}}


def main():
    job = json.loads(sys.stdin.read())
    try:
        _emit(dock(job))
    except Exception as e:
        _emit({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
