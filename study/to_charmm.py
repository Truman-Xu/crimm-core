"""Take the entries into CHARMM by two routes, and see how far each one gets.

    python study/to_charmm.py MIRROR OUTPUT --cgenff PROGRAM [--jobs 10] [--only 1abc ...]

- `core`: crimm-core prepares, assigns CHARMM36 and CGenFF, and writes files that CHARMM reads;
- `crimm`: crimm gets the same atoms (`to_crimm`), generates topology and loads it with its own
  PyCHARMM adaptor. A ligand or chain that crimm cannot type is left out and noted.

- `mended`: as `crimm`, but the CT3 caps are turned so that their N is opposite the O. crimm puts
  them at a fixed angle, often onto the O. This shows what that one bug costs.

Gaps are not built: a broken chain becomes segments with neutral caps, and so do both routes' real
ends, to keep them comparable. Crystal water stays. Everything after loading is the same for both
and is measured on what CHARMM holds. CHARMM may end the process, so each entry and route has its
own, which writes OUTPUT/<entry>_<route>/result.json after every stage. Needs crimm, PyCHARMM
(CHARMM_LIB_DIR), CGenFF, and the network for crimm's ligands.
"""

import argparse
import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import entries
from crimm_core._native import neighbors
from crimm_core.elements import METALS

ROUTES = ("core", "crimm", "mended")
STAGES = ("read", "prepared", "typed", "loaded", "energy", "minimized", "intact")
SECONDS = 1800
SAME = 0.01  # Angstrom; an atom that CHARMM has here is the observed one
FLAT = 1.0  # cubic Angstrom; a chiral carbon has about 2.6, a flat atom no hand
OVERLAP = 0.8  # Angstrom between heavy atoms; shorter than any bond
HOLD = 5.0  # kcal/mol/A^2 on heavy atoms
STEPS = {"sd": 200, "abnr": 300}
# criteria, fixed before any result
MOVED = 0.5  # Angstrom, RMSD of the observed heavy atoms
STRAIN = 1.0  # kcal/mol for each atom, in any one bonded term
BONDED = ("BOND", "ANGL", "UREY", "DIHE", "IMPR", "CMAP")
CENTERS = (
    ("CA", "N", "C", "CB"),
    ("C4'", "C5'", "O4'", "C3'"),
    ("C3'", "C4'", "O3'", "C2'"),
    ("C1'", "O4'", "C2'", "N9"),
    ("C1'", "O4'", "C2'", "N1"),
)


class Record:
    """The result so far, on disk after every stage."""

    def __init__(self, path: Path, entry: str, route: str):
        self.path, self.start = path, time.time()
        self.data = {"id": entry, "route": route, "stage": "", "notes": {}}

    def reach(self, stage: str, **facts) -> None:
        self.data |= {"stage": stage, "seconds": round(time.time() - self.start, 1)}
        self.data["notes"] |= facts
        self.save()

    def note(self, **facts) -> None:
        self.data["notes"] |= facts
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, default=lambda x: x.item()))


def load(mirror: Path, entry: str) -> cc.Structure:
    s = cc.read(mirror / entry[1:3] / f"{entry}.cif").model(0)
    if s.assemblies:
        s = s.assembly(s.assemblies[0].id)
    s = s.conformer()
    return s[~np.isin(s.atoms.element, ("H", "D"))]


# ---------------------------------------------------------------------------- the two routes


def typed(s: cc.Structure, rec: Record, program: str) -> cc.System:
    """Prepared and typed; what has no parameters is left out by name."""
    from crimm_core.adaptors.cgenff import with_cgenff

    directory = rec.path.parent
    ff, left_out, penalties = cc.ForceField.charmm36(), [], {}
    for _ in range(4):  # leaving a residue out can leave its neighbour in an unknown state
        ready = cc.prepare(s.topology(), termini="cap").apply()
        rec.reach("prepared", issues={i.code: i.count for i in ready.issues})
        system = ff.assign(ready)
        if len(system.undefined):
            ff, notes = with_cgenff(ff, ready, system.undefined, program, directory)
            penalties |= notes
            system = ff.assign(ready)
        rec.note(ligands=penalties, left_out=left_out)
        if len(system.undefined) == 0:
            break
        t = system.structure
        gone = np.zeros(len(s), bool)
        for r in system.undefined.tolist():
            left_out.append(t.label(r))
            chain = t.chains.id[t.residues.chain[r]]
            same = {"chain": chain, "auth_seq_id": t.residues.auth_seq_id[r]}
            gone |= s.mask(residue=t.residues.name[r], **same)
        if not gone.any():
            raise RuntimeError(f"undefined, and not in the file: {left_out[-3:]}")
        s = s[~gone]
    rec.note(system_issues={i.code: i.count for i in system.issues})
    system.require_complete()
    charge = float(system.particles.charge.sum())
    rec.reach("typed", atoms=len(system.structure), charge=charge)
    return system


def by_core(s: cc.Structure, rec: Record, program: str) -> int:
    from crimm_core.adaptors import charmm
    from pycharmm import lingo

    system, directory = typed(s, rec, program), rec.path.parent
    charmm.export(system, directory)
    os.chdir(directory)
    lingo.charmm_script("stream load.str")
    return len(system.structure)


def by_crimm(s: cc.Structure, rec: Record, program: str, mend: bool = False) -> int:
    from crimm.Adaptors import pyCHARMMAdaptors as pca
    from crimm.Modeller import TopologyGenerator
    from crimm.StructEntities.OrganizedModel import OrganizedModel
    from crimm_core.adaptors.crimm import to_crimm

    model = OrganizedModel(to_crimm(s.topology()).models[0], fetch_web_data=False)
    left_out, seen = [], {}
    tester = TopologyGenerator(cgenff_excutable_path=program).cgenff_loader
    for chain in list(model.ligand + model.co_solvent + model.phos_ligand):
        for residue in chain.copy():  # CGenFF adds hydrogens to what it is given
            if residue.resname not in seen:
                try:
                    tester.generate(residue)
                    seen[residue.resname] = ""
                except Exception as error:
                    seen[residue.resname] = f"{type(error).__name__}: {str(error)[:200]}"
        failed = [r for r in chain if seen[r.resname]]
        for residue in failed:
            left_out.append(f"{chain.id}/{residue.resname}")
            chain.detach_child(residue.id)
        if len(chain) == 0:
            model.detach_child(chain.id)
    rec.note(ligands=seen, left_out=left_out)
    topology = TopologyGenerator(cgenff_excutable_path=program)
    topology.generate_model(model, coerce=True, QUIET=True, allow_segments=True)
    rec.reach("prepared")
    if mend:
        mend_caps(model)
    for chain in [c for c in model if getattr(c, "topology", None) is None]:
        left_out.append(f"{chain.id} ({getattr(chain, 'chain_type', 'chain')})")
        model.detach_child(chain.id)
    rec.note(left_out=left_out)
    atoms = [a for a in model.get_atoms()]
    untyped = [a for a in atoms if getattr(a, "topo_definition", None) is None]
    if untyped:
        raise RuntimeError(f"{len(untyped)} atoms without type, such as {untyped[0].get_full_id()}")
    charge = float(sum(chain.total_charge for chain in model))
    rec.reach("typed", atoms=len(atoms), charge=charge)
    pca.load_model(model)
    # CGenFF gives halogens a lone pair, which CHARMM counts as an atom
    pairs = sum(len(getattr(r, "lone_pair_dict", None) or ()) for r in model.get_residues())
    return sum(1 for _ in model.get_atoms()) + pairs


def mend_caps(model) -> None:
    """Turn every CT3 cap about CA-C until its N is opposite the O."""
    for residue in model.get_residues():
        if not all(n in residue for n in ("CA", "C", "O", "NT", "CAT")):
            continue
        ca, c, o, n = (np.array(residue[x].coord, float) for x in ("CA", "C", "O", "NT"))
        axis = (c - ca) / np.linalg.norm(c - ca)
        u, v = o - c, n - c
        u, v = u - u @ axis * axis, v - v @ axis * axis
        angle = np.pi - np.arctan2(np.cross(u, v) @ axis, u @ v)
        for name in ("NT", "HNT", "CAT", "HT1", "HT2", "HT3"):
            if name in residue:
                x = np.array(residue[name].coord, float) - c
                along = x @ axis * axis
                x = along + (x - along) * np.cos(angle) + np.cross(axis, x) * np.sin(angle)
                residue[name].coord = x + c


# --------------------------------------------------------------------------- inside CHARMM


def held() -> dict:
    """The atoms that CHARMM has."""
    from pycharmm import SelectAtoms, coor, psf

    everything = SelectAtoms().all_atoms()
    return {
        "segment": np.array([x.strip() for x in everything.get_seg_ids()]),
        "number": np.array([x.strip() for x in everything.get_res_ids()]),
        "residue": np.array([x.strip() for x in everything.get_res_names()]),
        "name": np.array([x.strip() for x in everything.get_atom_types()]),
        "mass": np.array(psf.get_amass()),
        "charge": np.array(psf.get_charges()),
        "xyz": coor.get_positions().to_numpy(dtype=float),
    }


def energies() -> dict[str, float]:
    from pycharmm import energy

    energy.show()
    row = energy.get_energy().iloc[0].to_dict()
    return {str(k).strip(): float(v) for k, v in row.items()}


def shape(atoms: dict, xyz: np.ndarray) -> dict:
    """The signed volume at every center, and which peptides are cis."""
    where = {
        key: i
        for i, key in enumerate(zip(atoms["segment"].tolist(), atoms["number"].tolist(),
                                    atoms["name"].tolist(), strict=True))
    }  # fmt: skip
    places = zip(atoms["segment"].tolist(), atoms["number"].tolist(), strict=True)
    order = list(dict.fromkeys(places))
    hands, cis = {}, {}
    for place in order:
        for names in CENTERS:
            rows = [where.get((*place, n)) for n in names]
            if None not in rows:
                a, b, c, d = xyz[rows]
                hands[(*place, *names)] = float(np.dot(np.cross(b - a, c - a), d - a))
    for (s1, n1), (s2, n2) in itertools.pairwise(order):
        peptide = ((s1, n1, "CA"), (s1, n1, "C"), (s2, n2, "N"), (s2, n2, "CA"))
        rows = [where.get(k) for k in peptide]
        if s1 == s2 and None not in rows:
            a, b, c, d = xyz[rows]
            if np.linalg.norm(b - c) < 2:
                cis[s2, n2] = bool(np.dot(np.cross(a - b, c - b), np.cross(b - c, d - c)) < 0)
    return {"hands": hands, "cis": cis}


def simulate(s: cc.Structure, rec: Record, expected: int) -> None:
    import pycharmm
    from pycharmm import cons_harm, minimize

    atoms = held()
    n, charge = len(atoms["mass"]), float(atoms["charge"].sum())
    xyz = s.xyz[0]
    pairs = neighbors(xyz, atoms["xyz"], SAME)
    arrived = np.zeros(len(s), bool)
    arrived[pairs[:, 0]] = True
    observed = np.unique(pairs[:, 1])
    names, counts = np.unique(s.residues.name[s.atoms.residue[~arrived]], return_counts=True)
    rec.note(
        charmm_atoms=n,
        charmm_charge=charge,
        input_atoms=len(s),
        absent=dict(zip(names.tolist(), counts.tolist(), strict=True)),
        segments=len(set(atoms["segment"].tolist())),
        unplaced=int((np.abs(atoms["xyz"]) > 9000).any(axis=1).sum()),
    )
    if n != expected or abs(charge - rec.data["notes"]["charge"]) > 0.01:
        raise RuntimeError(f"CHARMM has {n} atoms of {expected}, charge {charge:.3f}")
    if rec.data["notes"]["unplaced"]:
        raise RuntimeError("atoms without coordinates")
    # minimization would push overlapping atoms apart and hide the fault
    heavy = np.flatnonzero(atoms["mass"] > 2.0)
    close = neighbors(atoms["xyz"][heavy], atoms["xyz"][heavy], OVERLAP)
    close = heavy[close[close[:, 0] < close[:, 1]]]
    if len(close):
        label = [f"{atoms['residue'][i]}{atoms['number'][i]}/{atoms['name'][i]}" for i in close[0]]
        raise RuntimeError(f"{len(close)} pairs of heavy atoms overlap, such as {label}")
    rec.reach("loaded")

    pycharmm.NonBondedScript(
        cutnb=14.0, ctonnb=10.0, ctofnb=12.0, eps=1.0, cdie=True, atom=True, vatom=True,
        fswitch=True, vfswitch=True,
    ).run()  # fmt: skip
    before = energies()
    rec.note(before=before)
    if not all(np.isfinite(v) for v in before.values()):
        raise RuntimeError("energy is not finite")
    rec.reach("energy")

    heavy = pycharmm.SelectAtoms().all_atoms() & ~pycharmm.SelectAtoms().all_hydrogen_atoms()
    cons_harm.setup_absolute(selection=heavy, force_const=HOLD)
    minimize.run_sd(nstep=STEPS["sd"], tolenr=1e-3, tolgrd=1e-3)
    minimize.run_abnr(nstep=STEPS["abnr"], tolenr=1e-3, tolgrd=1e-3)
    cons_harm.turn_off()
    after = energies()
    strained = {k: v / n for k, v in after.items() if k in BONDED and v / n > STRAIN}
    last = held()["xyz"]
    moved = np.linalg.norm(last - atoms["xyz"], axis=1)
    old, new = shape(atoms, atoms["xyz"]), shape(atoms, last)
    changed = {
        "cis": ["/".join(k) for k in old["cis"] if old["cis"][k] != new["cis"][k]],
        "hands": [
            "/".join(k)
            for k, v in old["hands"].items()
            if abs(v) > FLAT and v * new["hands"][k] < 0
        ],
    }
    rmsd = float(np.sqrt((moved[observed] ** 2).mean()))
    rec.note(after=after, strained=strained, moved=rmsd, moved_most=float(moved[observed].max()),
             changed=changed)  # fmt: skip
    if not all(np.isfinite(v) for v in after.values()):
        raise RuntimeError("energy is not finite after minimization")
    if after.get("VDW", 0.0) > 0 or strained:
        raise RuntimeError(f"strained: VDW {after.get('VDW')}, {strained}")
    rec.reach("minimized")
    if rmsd > MOVED or changed["hands"] or changed["cis"]:
        raise RuntimeError(f"changed: moved {rmsd:.2f} A, {changed}")
    rec.reach("intact")


def one(mirror: Path, entry: str, route: str, output: Path, program: str) -> None:
    rec = Record(output / "result.json", entry, route)
    rec.save()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = load(mirror, entry)
            metals = int(np.isin(s.atoms.element, METALS).sum())
            rec.reach("read", heavy=len(s), metals=metals)
            if route == "core":
                expected = by_core(s, rec, program)
            else:
                expected = by_crimm(s, rec, program, mend=route == "mended")
            simulate(s, rec, expected)
    except Exception as error:
        import traceback

        frame = traceback.extract_tb(error.__traceback__)[-1]
        rec.data["error"] = f"{type(error).__name__}: {str(error)[:600]}"
        rec.data["at"] = f"{Path(frame.filename).name}:{frame.name}"
        rec.save()
    sys.stdout.flush()
    os._exit(0)  # CHARMM's own shutdown dumps core


def run(task) -> str:
    mirror, entry, route, output, program = task
    directory = output / f"{entry}_{route}"
    if (directory / "done").exists():
        return ""
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, __file__, str(mirror), str(output), "--cgenff", program]
    command += ["--one", entry, route]
    why = ""
    with open(directory / "log", "w") as log:
        try:
            done = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=SECONDS, check=False
            )
            if done.returncode:
                why = f"process ended with {done.returncode}"
        except subprocess.TimeoutExpired:
            why = f"not finished in {SECONDS} s"
    path = directory / "result.json"
    data = json.loads(path.read_text())
    if why:
        text = (directory / "log").read_text(errors="replace")
        lines = [x.strip() for x in text.splitlines() if "WARNING" in x or "ERROR" in x.upper()]
        data["error"] = f"{why}: {' | '.join(lines[-3:])[:400]}"
        data["at"] = "CHARMM"
        path.write_text(json.dumps(data))
    (directory / "done").touch()
    return f"{entry} {route}: {data['stage']} {data.get('error', '')[:110]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cgenff", required=True)
    parser.add_argument("--split", default="work")
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.one:
        entry, route = args.one
        one(args.mirror, entry, route, output / f"{entry}_{route}", args.cgenff)
    chosen = [e for e in entries(args.split) if not args.only or e in args.only]
    tasks = [(args.mirror, e, r, output, args.cgenff) for e in chosen for r in ROUTES]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for n, line in enumerate(pool.map(run, tasks), start=1):
            if line:
                print(f"{n}/{len(tasks)} {line}", flush=True)


if __name__ == "__main__":
    main()
