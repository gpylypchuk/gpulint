"""Dinámica molecular real con OpenMM: dipéptido de alanina (ACE-ALA-NME) en solvente implícito.

amber14 (ff14SB) + GBn2, 300 K, LangevinMiddleIntegrator (fricción 1/ps, dt 2 fs, enlaces con H restringidos), sin
cutoff. PDB: alanine-dipeptide-implicit.pdb de los tests del repo de OpenMM
(https://github.com/openmm/openmm, wrappers/python/tests/systems/), copiado en experiments/data/.

Corre en un venv aparte con OpenMM (en la PC: ~/venvs/md; no necesita torch). Uso:
  python experiments/md_openmm.py bench [--workers 6]       # ns/día por réplica y en total
  python experiments/md_openmm.py torsiones                 # términos de torsión de φ (para elegir el bug)
  python experiments/md_openmm.py run --ps 400 --equil 20 --workers 6 [--double 5]
Salida de run: results/md_runs.json (escalares por corrida + metadatos), results/md_dihedrals.npz (φ, ψ por corrida)
y results/md_classic.json (test clásico de fuerzas). El análisis (bandas, veredictos, figura) está en
experiments/md_analisis.py.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "experiments" / "data" / "alanine-dipeptide-implicit.pdb"
T_K, FRICTION_PS, DT_PS = 300.0, 1.0, 0.002
STEPS_PER_FRAME = 500          # un cuadro (φ, ψ, energía, temperatura) por ps
# Bug plantado: ver BUG_DOC. Se define en bug_torsion().
BUG_DOC = ""


def phi_psi_atoms(top):
    """Índices (C_ACE, N, CA, C, N_NME) para φ = C-N-CA-C y ψ = N-CA-C-N."""
    res = list(top.residues())
    get = lambda r, name: next(a.index for a in r.atoms() if a.name == name)
    ace, ala, nme = res
    return get(ace, "C"), get(ala, "N"), get(ala, "CA"), get(ala, "C"), get(nme, "N")


def build(bug: str = ""):
    import openmm.app as app
    import openmm.unit as u
    pdb = app.PDBFile(str(PDB))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    if bug:
        BUGS[bug](system, pdb.topology)
    return system, pdb.topology, pdb.positions


def phi_torsions(system, top):
    import openmm as mm
    c0, n, ca, c, _ = phi_psi_atoms(top)
    f = next(f for f in system.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    out = []
    for i in range(f.getNumTorsions()):
        a, b, cc, d, per, phase, k = f.getTorsionParameters(i)
        if {a, b, cc, d} == {c0, n, ca, c}:
            out.append((i, per, phase, k))
    return f, out


def bug_torsion(system, top):
    """φ (C-N-CA-C), término de periodicidad 2: ff14SB da k = 0.27 kcal/mol (1.12968 kJ/mol); el bug lo copia con los
    dígitos transpuestos, 0.72 kcal/mol (3.01248 kJ/mol). El término n=3 (0.42 kcal/mol) no cambia."""
    import openmm.unit as u
    f, terms = phi_torsions(system, top)
    i, per, phase, k = next(t for t in terms if t[1] == 2)
    a, b, c, d, *_ = f.getTorsionParameters(i)
    f.setTorsionParameters(i, a, b, c, d, per, phase, BUG_K * u.kilojoule_per_mole)


BUG_K = 0.72 * 4.184   # kJ/mol
BUGS = {"phi_k2": bug_torsion}


def dihedral(p, i, j, k, l):
    b0, b1, b2 = p[i] - p[j], p[k] - p[j], p[l] - p[k]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def make_sim(precision, bug, seed):
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    system, top, pos = build(bug)
    integ = mm.LangevinMiddleIntegrator(T_K * u.kelvin, FRICTION_PS / u.picosecond, DT_PS * u.picoseconds)
    integ.setRandomNumberSeed(seed + 1)
    plat = mm.Platform.getPlatformByName("CUDA")
    sim = app.Simulation(top, system, integ, plat, {"Precision": precision})
    sim.context.setPositions(pos)
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(T_K * u.kelvin, seed + 1)
    return sim, system, top


def dof(system):
    import openmm as mm
    n = system.getNumParticles()
    cm = any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())
    return 3 * n - system.getNumConstraints() - (3 if cm else 0)


def one_run(task):
    """task = (label, precision, bug, seed, equil_ps, prod_ps) -> dict con φ, ψ y escalares."""
    import openmm.unit as u
    label, precision, bug, seed, equil_ps, prod_ps = task
    sim, system, top = make_sim(precision, bug, seed)
    idx = phi_psi_atoms(top)
    t0 = time.perf_counter()
    sim.step(int(round(equil_ps / DT_PS)))
    kB = u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
    nd = dof(system)
    phi, psi, epot, temp = [], [], [], []
    for _ in range(int(round(prod_ps / (STEPS_PER_FRAME * DT_PS)))):
        sim.step(STEPS_PER_FRAME)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        p = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        phi.append(dihedral(p, *idx[:4])); psi.append(dihedral(p, *idx[1:]))
        epot.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        temp.append(2 * st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole) / (nd * kB))
    wall = time.perf_counter() - t0
    return dict(label=label, precision=precision, bug=bug, seed=seed, equil_ps=equil_ps, prod_ps=prod_ps,
                wall_s=wall, ns_per_day=(equil_ps + prod_ps) / 1000 / (wall / 86400),
                epot_mean=float(np.mean(epot)), temp_mean=float(np.mean(temp)),
                phi=np.asarray(phi, np.float32), psi=np.asarray(psi, np.float32))


def forces(precision, bug, positions):
    import openmm as mm
    import openmm.unit as u
    system, top, _ = build(bug)
    integ = mm.VerletIntegrator(DT_PS * u.picoseconds)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPositions(positions)
    return ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)


def classic(cands):
    """Test clásico: fuerzas del candidato vs. referencia (mixed, parámetros correctos) en las mismas posiciones,
    allclose rtol=atol=1e-2. Estados: la estructura del PDB minimizada y el final de 20 ps de la referencia (semilla 0)."""
    import openmm.unit as u
    sim, _, _ = make_sim("mixed", "", 0)
    states = {"minimizada": sim.context.getState(getPositions=True).getPositions(asNumpy=True)}
    sim.step(int(round(20 / DT_PS)))
    states["t=20ps"] = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
    out = {}
    for name, (prec, bug) in cands.items():
        rows = {}
        for sname, pos in states.items():
            fr, fc = forces("mixed", "", pos), forces(prec, bug, pos)
            err = np.abs(fc - fr)
            rows[sname] = dict(max_abs_err=float(err.max()), max_abs_ref=float(np.abs(fr).max()),
                               passed=bool(np.allclose(fc, fr, rtol=1e-2, atol=1e-2)))
        out[name] = dict(states=rows, passed=all(r["passed"] for r in rows.values()))
    return out


def bench(workers):
    ps = 20
    for w in (1, workers):
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(w) as pool:
            res = pool.map(one_run, [("bench", "mixed", "", s, 0, ps) for s in range(w)])
        wall = time.perf_counter() - t0
        print(f"workers={w}: ns/día por réplica (solo dinámica) {np.mean([r['ns_per_day'] for r in res]):.0f}; "
              f"total con creación de contexto {w * ps / 1000 / (wall / 86400):.0f} ns/día; wall {wall:.1f} s", flush=True)


def run(prod_ps, equil_ps, workers, n_double):
    tasks = [("ref", "mixed", "", s, equil_ps, prod_ps) for s in range(30)]
    tasks += [("single", "single", "", 100 + s, equil_ps, prod_ps) for s in range(5)]
    tasks += [("bug:phi_k2", "mixed", "phi_k2", 200 + s, equil_ps, prod_ps) for s in range(5)]
    tasks += [("double", "double", "", 300 + s, equil_ps, prod_ps) for s in range(n_double)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        res = []
        for r in pool.imap(one_run, tasks):
            res.append(r)
            print(f"{r['label']:11s} seed={r['seed']:3d} {r['ns_per_day']:6.0f} ns/día  Epot={r['epot_mean']:8.2f}  "
                  f"T={r['temp_mean']:6.2f}  ({time.perf_counter() - t0:5.0f} s)", flush=True)
    np.savez_compressed(ROOT / "results" / "md_dihedrals.npz",
                        **{f"{r['label']}|{r['seed']}|phi": r["phi"] for r in res},
                        **{f"{r['label']}|{r['seed']}|psi": r["psi"] for r in res})
    meta = dict(pdb="experiments/data/alanine-dipeptide-implicit.pdb (openmm/openmm, wrappers/python/tests/systems)",
                forcefield="amber14-all.xml + implicit/gbn2.xml", T_K=T_K, friction_per_ps=FRICTION_PS, dt_ps=DT_PS,
                constraints="HBonds", nonbonded="NoCutoff", equil_ps=equil_ps, prod_ps=prod_ps,
                frame_ps=STEPS_PER_FRAME * DT_PS, workers=workers, wall_total_s=time.perf_counter() - t0,
                bug=dict(phi_k2=f"φ (C-N-CA-C) término n=2: k = 0.72 kcal/mol ({BUG_K:.5f} kJ/mol) en vez de 0.27 kcal/mol (ff14SB)"))
    runs = [{k: v for k, v in r.items() if k not in ("phi", "psi")} for r in res]
    json.dump(dict(meta=meta, runs=runs), open(ROOT / "results" / "md_runs.json", "w"), indent=1)
    cl = classic({"single": ("single", ""), "bug:phi_k2": ("mixed", "phi_k2"), "double": ("double", "")})
    json.dump(cl, open(ROOT / "results" / "md_classic.json", "w"), indent=1)
    print(json.dumps(cl, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "torsiones", "run"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ps", type=float, default=400)
    ap.add_argument("--equil", type=float, default=20)
    ap.add_argument("--double", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "bench":
        bench(a.workers)
    elif a.cmd == "torsiones":
        system, top, _ = build()
        _, terms = phi_torsions(system, top)
        for t in terms:
            print("torsión", t)
    else:
        run(a.ps, a.equil, a.workers, a.double)
