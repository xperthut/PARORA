# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-05
# Summary   : Runs one MD job (S13) as its own process, so the app can queue,
#             watch and cancel it without holding a Python thread on OpenMM.
#
#             Input is an Amber topology built by tleap (setup_amber /
#             run_simulation) and a JSON spec; output goes into the job
#             directory:
#                 minimized.pdb      solute after both minimisations
#                 traj.dcd           production frames (all atoms, unwrapped)
#                 md.csv             step, time, energies, T, volume, speed
#                 final.pdb          last frame
#                 progress.json      stage, fraction, ns/day, ETA (read by jobs.py)
#
#             Protocol, same shape as simulation.amber_mdin but short:
#               min_solvent  solute heavy atoms restrained, 10 kcal/mol/A^2
#               min_all      everything free
#               heat         0 -> T at constant volume, backbone restrained
#               equil        NPT, restraint 1 kcal/mol/A^2
#               production   NPT, unrestrained
#             2 fs, H-bond constraints, PME 10 A cutoff, Langevin middle
#             integrator 1/ps, Monte Carlo barostat. Conventional starting
#             points, written in the spec where they can be read.
#
#             Usage: python md_worker.py <job_dir>     (reads <job_dir>/spec.json)
# =============================================================================

import json
import sys
import time
from pathlib import Path

import openmm as mm
from openmm import app, unit

KCAL_A2 = unit.kilocalorie_per_mole / unit.angstrom ** 2
SOLVENT = {"WAT", "HOH", "Na+", "Cl-", "K+", "NA", "CL", "K", "MG", "Mg+", "CA", "Ca+",
           "ZN", "Zn+"}
BACKBONE = {"CA", "C", "N", "O"}


def _progress(job: Path, **fields) -> None:
    """Rewrite progress.json atomically: jobs.py reads it while this runs."""
    path = job / "progress.json"
    try:
        old = json.loads(path.read_text())
    except Exception:
        old = {}
    old.update(fields, updated=time.time())
    tmp = job / ".progress.tmp"
    tmp.write_text(json.dumps(old))
    tmp.replace(path)


def _platform(wanted: str = ""):
    """The fastest platform that works here, unless the spec names one."""
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    order = [wanted] if wanted in names else [n for n in ("CUDA", "HIP", "OpenCL", "CPU")
                                              if n in names]
    return [mm.Platform.getPlatformByName(n) for n in order]


def _k(value):
    """kcal/mol/A^2 -> OpenMM's kJ/mol/nm^2."""
    return (value * KCAL_A2).value_in_unit(unit.kilojoule_per_mole / unit.nanometer ** 2)


def _restraint(system, positions, atoms, param, k):
    """Harmonic positional restraint on `atoms`, strength in global `param`."""
    force = mm.CustomExternalForce(f"{param}*periodicdistance(x, y, z, x0, y0, z0)^2")
    force.addGlobalParameter(param, _k(k))
    for p in ("x0", "y0", "z0"):
        force.addPerParticleParameter(p)
    for i in atoms:
        force.addParticle(i, positions[i].value_in_unit(unit.nanometer))
    system.addForce(force)
    return force


def _write_pdb(sim, top, path, solute_only=True):
    state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
    pos = state.getPositions()
    if solute_only:
        model = app.Modeller(top, pos)
        model.delete([r for r in top.residues() if r.name in SOLVENT])
        top, pos = model.topology, model.positions
    with open(path, "w") as fh:
        app.PDBFile.writeFile(top, pos, fh, keepIds=True)


def run(job: Path) -> int:
    spec = json.loads((job / "spec.json").read_text())
    temp = float(spec.get("temperature", 300.0)) * unit.kelvin
    dt = float(spec.get("timestep_fs", 2.0)) * unit.femtoseconds
    steps_per_ps = int(round(1000.0 / float(spec.get("timestep_fs", 2.0))))
    protocol = spec.get("protocol", "md")
    heat_ps = float(spec.get("heat_ps", 20.0))
    equil_ps = float(spec.get("equil_ps", 20.0))
    prod_ps = float(spec.get("picoseconds", 100.0))
    frames = max(10, int(spec.get("frames", 100)))
    max_iter = int(spec.get("min_iterations", 2000))

    _progress(job, stage="loading", fraction=0.0)
    prmtop = app.AmberPrmtopFile(spec["prmtop"])
    inpcrd = app.AmberInpcrdFile(spec["inpcrd"])
    top = prmtop.topology
    positions = inpcrd.getPositions()
    solute = [a.index for a in top.atoms()
              if a.residue.name not in SOLVENT and a.element is not None
              and a.element.symbol != "H"]
    backbone = [a.index for a in top.atoms()
                if a.residue.name not in SOLVENT and a.name in BACKBONE]

    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                                 constraints=app.HBonds, rigidWater=True)
    _restraint(system, positions, solute, "k_solute", 10.0)
    _restraint(system, positions, backbone, "k_bb", 0.0)
    barostat = None
    if protocol != "minimize":
        barostat = mm.MonteCarloBarostat(float(spec.get("pressure", 1.0)) * unit.bar, temp, 25)
        barostat.setFrequency(0)                 # off until equilibration
        system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(temp, 1.0 / unit.picosecond, dt)

    sim, err = None, ""
    for platform in _platform(spec.get("platform", "")):
        try:
            sim = app.Simulation(top, system, integrator, platform)
            break
        except Exception as e:                    # an OpenCL driver that will not build
            err = str(e)
            integrator = mm.LangevinMiddleIntegrator(temp, 1.0 / unit.picosecond, dt)
    if sim is None:
        raise RuntimeError(f"No OpenMM platform worked: {err}")
    plat = sim.context.getPlatform().getName()
    sim.context.setPositions(positions)
    if inpcrd.boxVectors is not None:
        sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
    _progress(job, platform=plat, atoms=top.getNumAtoms())

    def energy():
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
            unit.kilocalorie_per_mole)

    report = {"platform": plat, "atoms": top.getNumAtoms(), "start_energy": energy()}
    _progress(job, stage="min_solvent", fraction=0.02)
    sim.minimizeEnergy(maxIterations=max_iter)
    report["min_solvent_energy"] = energy()
    _progress(job, stage="min_all", fraction=0.05)
    sim.context.setParameter("k_solute", 0.0)
    sim.minimizeEnergy(maxIterations=max_iter)
    report["minimized_energy"] = energy()
    _write_pdb(sim, top, job / "minimized.pdb")
    if protocol == "minimize":
        _write_pdb(sim, top, job / "final.pdb")
        report["status"] = "done"
        (job / "result.json").write_text(json.dumps(report, indent=1))
        _progress(job, stage="done", fraction=1.0)
        return 0

    sim.context.setParameter("k_bb", _k(10.0))      # heat with the backbone held

    total = (heat_ps + equil_ps + prod_ps) * steps_per_ps
    done = [0]
    t_start = [time.time(), 0]

    def advance(n, stage):
        chunk = max(1, steps_per_ps * 2)         # 2 ps between progress updates
        left = n
        while left > 0:
            k = min(chunk, left)
            sim.step(k)
            left -= k
            done[0] += k
            el = time.time() - t_start[0]
            rate = (done[0] - t_start[1]) / el if el > 0 else 0   # steps/s
            ns_day = rate * float(spec.get("timestep_fs", 2.0)) * 1e-6 * 86400
            eta = (total - done[0]) / rate if rate else None
            _progress(job, stage=stage, fraction=0.05 + 0.95 * done[0] / total,
                      ns_per_day=round(ns_day, 2), eta_s=round(eta) if eta else None,
                      simulated_ps=round(done[0] / steps_per_ps, 1))

    # Heat 0 -> T in 10 steps at constant volume.
    heat_steps = int(heat_ps * steps_per_ps)
    sim.context.setVelocitiesToTemperature(5 * unit.kelvin)
    for i in range(1, 11):
        integrator.setTemperature(temp * i / 10.0)
        advance(heat_steps // 10, "heat")
    # Equilibrate at constant pressure with a weak backbone restraint.
    barostat.setFrequency(25)
    sim.context.reinitialize(preserveState=True)
    sim.context.setParameter("k_bb", _k(1.0))
    advance(int(equil_ps * steps_per_ps), "equil")
    # Production, unrestrained.
    sim.context.setParameter("k_bb", 0.0)
    prod_steps = int(prod_ps * steps_per_ps)
    interval = max(1, prod_steps // frames)
    sim.reporters.append(app.DCDReporter(str(job / "traj.dcd"), interval,
                                         enforcePeriodicBox=False))
    sim.reporters.append(app.StateDataReporter(
        str(job / "md.csv"), interval, step=True, time=True, potentialEnergy=True,
        kineticEnergy=True, temperature=True, volume=True, density=True, speed=True))
    advance(prod_steps, "production")
    _write_pdb(sim, top, job / "final.pdb")
    report.update({"status": "done", "simulated_ps": prod_ps, "frames": prod_steps // interval,
                   "frame_ps": interval / steps_per_ps,
                   "final_energy": energy()})
    (job / "result.json").write_text(json.dumps(report, indent=1))
    _progress(job, stage="done", fraction=1.0, eta_s=0)
    return 0


if __name__ == "__main__":
    job_dir = Path(sys.argv[1]).resolve()
    try:
        sys.exit(run(job_dir))
    except Exception as exc:
        _progress(job_dir, stage="failed", error=f"{type(exc).__name__}: {exc}")
        raise
