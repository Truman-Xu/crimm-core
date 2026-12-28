"""Relax the prepared entries with crimm-core's own minimizer, as step 4 did with CHARMM.

    python study/relax.py MIRROR OUTPUT --cgenff PROGRAM [--jobs 14] [--only 1abc ...]

Heavy atoms are held with 5 kcal/mol/A^2, as in step 4. Each system is minimized with the guard of
stereochemistry and without it. The hand of the residues is measured with the function of
`to_charmm.py`, not with the minimizer's own. OUTPUT gets one line of JSON for each entry.
"""

import argparse
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import entries
from to_charmm import FLAT, HOLD, Record, load, shape, typed


def as_atoms(system: cc.System) -> dict:
    """The columns `shape` wants. Residues are numbered through, so names cannot clash."""
    s = system.structure
    return {
        "segment": system.topology.segments[s.atoms.residue].astype(str),
        "number": s.atoms.residue.astype(str),
        "name": s.atoms.name,
    }


def compare(system: cc.System, x: np.ndarray) -> dict:
    atoms = as_atoms(system)
    old, new = shape(atoms, system.structure.xyz[0]), shape(atoms, x)
    label = system.structure.label
    return {
        "hands": [
            f"{label(int(k[1]))} {k[2]}"
            for k, v in old["hands"].items()
            if abs(v) > FLAT and v * new["hands"][k] < 0
        ],
        "cis": [label(int(k[1])) for k in old["cis"] if old["cis"][k] != new["cis"][k]],
    }


def relax(task) -> dict:
    mirror, entry, program = task
    out = {"id": entry}
    with tempfile.TemporaryDirectory() as directory:
        try:
            system = typed(load(mirror, entry), Record(Path(directory) / "r", entry, ""), program)
            heavy = system.structure.atoms.element != "H"
            out["atoms"] = len(heavy)
            for name, guard in (("guarded", True), ("plain", False)):
                start = time.time()
                done = cc.minimize(system, hold=heavy, strength=HOLD, guard=guard, steps=500)
                x = done.structure.xyz[0]
                out[name] = {
                    "seconds": round(time.time() - start, 1),
                    "steps": done.steps,
                    "gradient": round(done.gradient, 3),
                    "before": done.before,
                    "after": done.after,
                    "moved": round(float(np.sqrt((done.moved[heavy] ** 2).mean())), 3),
                    "issues": {i.code: i.count for i in done.issues},
                } | compare(system, x)
        except Exception as error:
            out["error"] = f"{type(error).__name__}: {str(error)[:200]}"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cgenff", required=True)
    parser.add_argument("--jobs", type=int, default=14)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    tasks = [
        (args.mirror, e, args.cgenff) for e in entries("work") if not args.only or e in args.only
    ]
    with multiprocessing.Pool(args.jobs) as pool, open(args.output, "w") as file:
        for row in pool.imap_unordered(relax, tasks):
            file.write(json.dumps(row, default=lambda x: x.item()) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
