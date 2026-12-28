"""Judge built loops, as built and after minimization, by the criteria in README.md.

    python study/score_loops.py MIRROR BUILT OUTPUT [--jobs 4] [--gpus 2]

BUILT is the output of `build_loops.py`. Each loop is put into the structure, joined to both
ends whatever the distance, prepared, typed with CHARMM36 and minimized with OpenMM while the
rest of the protein is held. The deposited coordinates of every hidden loop go the same way, as
the method `deposited`: no builder can be expected to do better. OUTPUT gets one line of JSON for
each loop and method.
"""

import argparse
import dataclasses
import json
import multiprocessing
import os
import time
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import BACKBONE, load, loop_mask, residues_of
from crimm_core._native import neighbors
from crimm_core.structure import Atoms, Links, Residues
from select_entries import METALS

NEAR = 12.0  # Angstrom; a chain with no atom this close to the loop is left out
FREE = 2  # residues on either side of the loop that may move freely
HOLD = 5000.0  # kJ/mol/nm^2 on every other heavy atom
CLASH = 2.5  # Angstrom between heavy atoms more than two bonds apart
CLASH_POLAR = 2.2  # between two of N, O: the deposited loops have hydrogen bonds down to 2.3
OPEN = 2.0  # Angstrom; a C-N longer than this is pulled together before atoms may repel
STEPS = 3000
IDEAL = {"CA-C-N": 116.6, "C-N-CA": 121.7}
TWISTED = 30.0  # degrees from planar


def insert(s: cc.Structure, loop: dict, built: list[dict]) -> cc.Structure:
    """The structure with the residues of a loop, joined to the residues at both ends."""
    s = s[~loop_mask(s, loop)]
    chain = s.chains.id.tolist().index(loop["chain"])
    element = [name[0] if name[:2] != "SE" else "Se" for r in built for name in r["atoms"]]
    names = [name for r in built for name in r["atoms"]]
    n, m = len(names), len(built)
    counts = [len(r["atoms"]) for r in built]
    numbers = np.array([r["number"] for r in built])
    residues = Residues.concatenate(
        [
            s.residues,
            Residues(
                name=np.array([r["name"] for r in built]),
                chain=np.full(m, chain),
                seq_id=numbers,
                auth_seq_id=numbers,
                ins_code=np.full(m, ""),
            ),
        ]
    )
    # place every residue: by chain, and within this chain by number (caps and ligands have none)
    order = np.lexsort((np.arange(len(residues)), residues.seq_id, residues.chain))
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    atoms = Atoms.concatenate(
        [
            s.atoms,
            Atoms(
                name=np.array(names),
                element=np.array(element),
                altloc=np.full(n, ""),
                residue=np.repeat(len(s.residues) + np.arange(m), counts),
                occupancy=np.ones(n),
                b_iso=np.zeros(n),
                charge=np.zeros(n, s.atoms.charge.dtype),
                serial=np.zeros(n, s.atoms.serial.dtype),
            ),
        ]
    )
    rows = np.argsort(place[atoms.residue], kind="stable")
    new_row = np.empty(len(rows), np.int64)
    new_row[rows] = np.arange(len(rows))
    xyz = np.concatenate([s.xyz[0], [x for r in built for x in r["atoms"].values()]])
    out = dataclasses.replace(
        s,
        atoms=atoms[rows].replace(residue=place[atoms.residue[rows]]),
        residues=residues[order],
        xyz=xyz[rows][None],
        links=s.links.replace(a=new_row[s.links.a], b=new_row[s.links.b]),
    )
    ends = [(loop["start"] - 1, "C", loop["start"], "N"), (loop["end"], "C", loop["end"] + 1, "N")]
    pairs = [(atom(out, loop, i, a), atom(out, loop, j, b)) for i, a, j, b in ends]
    a, b = np.array(pairs).T
    seams = Links(a, b, np.full(2, "covale"), np.ones(2, bool))
    return dataclasses.replace(out, links=Links.concatenate([out.links, seams]))


def atom(s: cc.Structure, loop: dict, number: int, name: str) -> int:
    found = np.flatnonzero(s.mask(chain=loop["chain"], seq_id=number, atom=name))
    if len(found) != 1:
        raise LookupError(f"residue {number} has no {name}")
    return int(found[0])


def nearby(s: cc.Structure, loop: dict) -> cc.Structure:
    """Only the chains near the loop."""
    mine = loop_mask(s, loop, margin=1)
    close = np.unique(neighbors(s.xyz[0][mine], s.xyz[0], NEAR)[:, 1])
    chains = np.unique(s.residues.chain[s.atoms.residue[close]])
    return s[np.isin(s.residues.chain[s.atoms.residue], chains)]


# ------------------------------------------------------------------------------- measures


def angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def torsion(a, b, c, d) -> float:
    axis = (c - b) / np.linalg.norm(c - b)
    u, v = a - b, d - c
    u, v = u - u @ axis * axis, v - v @ axis * axis
    return float(np.degrees(np.arctan2(np.cross(axis, u) @ v, u @ v)))


def measure(top: cc.Topology, xyz: np.ndarray, loop: dict, truth, cis_known=()) -> dict:
    """The criteria of README.md for the loop in one set of coordinates. `cis_known` are the
    numbers of residues after a peptide that is cis in the template."""
    s = top.structure
    mask = s.mask(chain=loop["chain"])
    where = dict(
        zip(
            zip(
                s.residues.seq_id[s.atoms.residue[mask]].tolist(),
                s.atoms.name[mask].tolist(),
                strict=True,
            ),
            np.flatnonzero(mask).tolist(),
            strict=True,
        )
    )
    rows = np.unique(s.atoms.residue[mask])
    name = dict(zip(s.residues.seq_id[rows].tolist(), s.residues.name[rows].tolist(), strict=True))

    def at(number, atom_name):
        return xyz[where[number, atom_name]]

    first, last = loop["start"], loop["end"]
    out = {"seams": [], "angles_off": []}
    for i in (first - 1, last):
        ca, c, n, next_ca = at(i, "CA"), at(i, "C"), at(i + 1, "N"), at(i + 1, "CA")
        out["seams"].append(round(float(np.linalg.norm(c - n)), 3))
        out["angles_off"].append(round(abs(angle(ca, c, n) - IDEAL["CA-C-N"]), 1))
        out["angles_off"].append(round(abs(angle(c, n, next_ca) - IDEAL["C-N-CA"]), 1))
    twists = [
        (i + 1, torsion(at(i, "CA"), at(i, "C"), at(i + 1, "N"), at(i + 1, "CA")))
        for i in range(first - 1, last + 1)
    ]
    out["twisted"] = sum(TWISTED < abs(w) < 180 - TWISTED for _, w in twists)
    cis = [i for i, w in twists if abs(w) <= TWISTED]
    out["cis"] = [i for i in cis if name[i] != "PRO"]
    out["cis_proline"] = [i for i in cis if name[i] == "PRO"]
    out["mirrored"] = sum(
        np.dot(
            np.cross(at(i, "N") - at(i, "CA"), at(i, "C") - at(i, "CA")), at(i, "CB") - at(i, "CA")
        )
        < 0
        for i in range(first, last + 1)
        if (i, "CB") in where
    )
    phi = [
        torsion(at(i - 1, "C"), at(i, "N"), at(i, "CA"), at(i, "C"))
        for i in range(first, last + 1)
        if name[i] != "GLY"
    ]
    out["positive_phi"], out["phi"] = sum(p > 0 for p in phi), len(phi)

    heavy = ~np.isin(s.atoms.element, ("H", *METALS))  # a bond to a metal is short, not a clash
    mine = np.flatnonzero(loop_mask(s, loop) & heavy)
    pairs = neighbors(xyz[mine], xyz, CLASH)
    i, j = mine[pairs[:, 0]], pairs[:, 1]
    bonded = np.concatenate([top.bond_index, top.angles[:, [0, 2]]]).astype(np.int64)
    known = np.r_[bonded[:, 0] * len(s) + bonded[:, 1], bonded[:, 1] * len(s) + bonded[:, 0]]
    clash = heavy[j] & (i != j) & ~np.isin(i * len(s) + j, known)
    polar = np.isin(s.atoms.element, ("N", "O"))
    distance = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    clash &= (distance < CLASH_POLAR) | ~(polar[i] & polar[j])
    inside = np.isin(j, mine)
    out["clashes"] = len({(min(p), max(p)) for p in zip(i[clash], j[clash], strict=True)})
    out["clashes_outside"] = int((clash & ~inside).sum())
    if truth:
        off = [
            np.sum((at(n, a) - x) ** 2)
            for n, atoms in truth.items()
            for a, x in atoms.items()
            if a in BACKBONE
        ]
        out["rmsd"] = round(float(np.sqrt(np.mean(off))), 3)
    out["closed"] = all(1.2 <= d <= 1.5 for d in out["seams"]) and max(out["angles_off"]) <= 15
    out["free"] = out["clashes"] == 0
    new_cis = set(out["cis"]) - set(cis_known)
    out["plausible"] = not (out["twisted"] or out["mirrored"] or new_cis)
    return out


def guards(s: cc.Structure, loop: dict, cis_known) -> tuple[list, list]:
    """Atoms of the peptides to keep trans, and of the residues to keep L."""
    where = {}
    for i in np.flatnonzero(loop_mask(s, loop, margin=1)).tolist():
        where[int(s.residues.seq_id[s.atoms.residue[i]]), str(s.atoms.name[i])] = i
    peptides = [
        [where[n - 1, "CA"], where[n - 1, "C"], where[n, "N"], where[n, "CA"]]
        for n in range(loop["start"], loop["end"] + 2)
        if n not in cis_known
    ]
    centers = [
        [where[n, a] for a in ("CA", "N", "C", "CB")]
        for n in range(loop["start"], loop["end"] + 1)
        if (n, "CB") in where
    ]
    return peptides, centers


def minimize(system: cc.System, free, gpu: int, guard=None) -> tuple[np.ndarray, float]:
    """Coordinates and energy (kcal/mol) after minimization with all but `free` held.

    With `guard`, in stages: if an end is open, bonded terms with the guards; everything with the
    guards; everything without them. The last is the plain minimization from a better start.
    """
    import openmm
    from crimm_core.adaptors.openmm import to_openmm
    from openmm import unit

    made = to_openmm(system, cutoff=12.0, switch=10.0)
    for force in made.system.getForces():
        if force.getName() in ("nonbonded", "lennard-jones"):
            force.setForceGroup(1)
    hold = openmm.CustomExternalForce(f"{HOLD}*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for axis in "xyz":
        hold.addPerParticleParameter(f"{axis}0")
    start = system.structure.xyz[0] / 10
    for i in np.flatnonzero((system.structure.atoms.element != "H") & ~free).tolist():
        hold.addParticle(i, start[i])
    made.system.addForce(hold)
    if guard:
        peptides, centers = guard
        trans = openmm.CustomTorsionForce("200*(1+cos(theta))")
        for atoms in peptides:
            trans.addTorsion(*atoms, [])
        left = openmm.CustomCompoundBondForce(
            4,
            "5e7*min(0, volume-0.002)^2;"  # nm^3; an ideal residue has 0.0026
            "volume = ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx);"
            "ax=x2-x1; ay=y2-y1; az=z2-z1; bx=x3-x1; by=y3-y1; bz=z3-z1; cx=x4-x1; cy=y4-y1;"
            "cz=z4-z1",
        )
        for atoms in centers:
            left.addBond(atoms, [])
        for force in (trans, left):
            force.setForceGroup(2)
            made.system.addForce(force)
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("CUDA")
    properties = {"DeviceIndex": str(gpu), "Precision": "mixed"}
    context = openmm.Context(made.system, integrator, platform, properties)
    context.setPositions(start)
    stages = [{0, 1, 2}, {0, 1}] if guard else [{0, 1}]
    if guard and max(np.linalg.norm(start[c] - start[n]) for _, c, n, _ in peptides) > OPEN / 10:
        stages.insert(0, {0, 2})
    for groups in stages:
        integrator.setIntegrationForceGroups(groups)
        openmm.LocalEnergyMinimizer.minimize(context, 10.0, STEPS)
    state = context.getState(getPositions=True, getEnergy=True, groups={0, 1})
    xyz = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), float)
    return xyz, float(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))


# ------------------------------------------------------------------------------- one loop


def typed(s: cc.Structure, loop: dict) -> tuple[cc.System, list[str]]:
    """The structure prepared and typed, and what was left out for lack of a template.

    Ligands are taken out first, so that a residue one was bound to becomes a normal residue
    again; then other residues, unless they are close to the loop in sequence."""
    ff = cc.ForceField.charmm36()
    system = ff.assign(cc.prepare(s.topology()).apply())
    left_out = []
    if len(system.undefined):
        t = system.structure
        names = np.unique(t.residues.name[system.undefined])
        foreign = np.isin(s.residues.name, names) & (s.residues.seq_id == 0)
        left_out += np.unique(s.residues.name[foreign]).tolist()
        s = s[~foreign[s.atoms.residue]]
        system = ff.assign(cc.prepare(s.topology()).apply())
    for _ in range(3):  # a neighbour may become unknown when a residue goes
        if len(system.undefined) == 0:
            break
        t = system.structure
        close = np.unique(t.atoms.residue[loop_mask(t, loop, margin=FREE + 1)])
        if np.isin(system.undefined, close).any():
            break
        for r in system.undefined.tolist():
            left_out.append(t.label(r))
            chain, number = t.chains.id[t.residues.chain[r]], t.residues.seq_id[r]
            s = s[~s.mask(chain=chain, seq_id=number, residue=t.residues.name[r])]
        system = ff.assign(cc.prepare(s.topology()).apply())
    return system, left_out


def relax(system: cc.System, loop: dict, free: np.ndarray) -> cc.Minimized:
    """The same with crimm-core's own minimizer, on one core."""
    s = system.structure
    held = (s.atoms.element != "H") & ~free
    built = loop_mask(s, loop)
    return cc.minimize(system, hold=held, strength=HOLD / 418.4, built=built, steps=STEPS)


def judge(s: cc.Structure, loop: dict, method: str, built, truth, gpu: int) -> dict:
    wanted = loop["end"] - loop["start"] + 1
    if len(built) != wanted:
        return {"failed": f"{len(built)} of {wanted} residues"}
    joined = nearby(insert(s, loop, built), loop)
    first = measure(joined.topology(), joined.xyz[0], loop, truth)
    # inside a copied loop a cis peptide is the template's; at its ends it is the builder's
    inside = range(loop["start"] + 1, loop["end"] + 1)
    known = [i for i in first["cis"] + first["cis_proline"] if i in inside or method == "deposited"]
    known = () if method == "arc" else known
    out = {"built": measure(joined.topology(), joined.xyz[0], loop, truth, known)}
    try:
        system, out["left_out"] = typed(joined, loop)
        t = system.structure
        free = loop_mask(t, loop, margin=FREE)
        if gpu < 0:
            start = time.time()
            done = relax(system, loop, free)
            xyz = done.structure.xyz[0]
            out["own"] = measure(system.topology, xyz, loop, truth, known)
            out["own_issues"] = {i.code: i.count for i in done.issues}
            # a loop that needs the guard to keep its shape is not a plausible one
            out["own"]["plausible"] &= "strained" not in out["own_issues"]
            out["own_seconds"], out["atoms"] = round(time.time() - start, 1), len(t)
            return out
        xyz, energy = minimize(system, free, gpu)
        out["minimized"] = measure(system.topology, xyz, loop, truth, known)
        out["energy"] = round(energy, 1)
        guarded, energy = minimize(system, free, gpu, guards(t, loop, known))
        out["guarded"] = measure(system.topology, guarded, loop, truth, known)
        out["guarded_energy"] = round(energy, 1)
        held = (t.atoms.element != "H") & ~free
        moved = np.sqrt(((xyz - t.xyz[0])[held] ** 2).sum(axis=1).mean())
        out["rest_moved"] = round(float(moved), 3)
    except Exception as error:
        out["failed"] = f"{type(error).__name__}: {str(error)[:300]}"
    return out


def score(task) -> list[dict]:
    mirror, path, gpus = task
    gpu = multiprocessing.current_process()._identity[0] % gpus if gpus else -1
    rows = json.loads(path.read_text())
    s = load(mirror, rows[0]["loop"]["id"])
    out, seen = [], set()
    for row in rows:
        loop, truth, methods = row["loop"], None, [row]
        if loop["kind"] == "hidden":
            native = residues_of(s, loop)
            truth = {r["number"]: r["atoms"] for r in native}
            if loop["start"] not in seen:
                seen.add(loop["start"])
                methods = [{"method": "deposited", "residues": native, "loop": loop}, row]
        for one in methods:
            start = time.time()
            result = {"loop": loop, "method": one["method"], "source": one.get("source", {})}
            if "crash" in one:
                result["crash"] = one["crash"]
            if one.get("residues"):
                try:
                    result |= judge(s, loop, one["method"], one["residues"], truth, gpu)
                except Exception as error:
                    result["failed"] = f"{type(error).__name__}: {str(error)[:300]}"
            else:
                result["failed"] = (
                    "not built: " + one.get("error", "; ".join(one["warnings"]))[:300]
                )
            out.append(result | {"seconds": round(time.time() - start, 1)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("built", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=1, help="0: crimm-core's own minimizer")
    parser.add_argument("--only", nargs="*", help="entries")
    args = parser.parse_args()
    paths = sorted(args.built.glob("*.json"), key=os.path.getsize, reverse=True)
    paths = [p for p in paths if not args.only or p.name[:4] in args.only]
    tasks = [(args.mirror, p, args.gpus) for p in paths]
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.jobs) as pool, open(args.output, "w") as file:
        for n, rows in enumerate(pool.imap_unordered(score, tasks), start=1):
            file.writelines(json.dumps(row, default=lambda x: x.item()) + "\n" for row in rows)
            file.flush()
            print(f"{n}/{len(tasks)} {rows[0]['loop']['id']}", flush=True)


if __name__ == "__main__":
    main()
