"""crimm_core.loops on the hidden loops of step 3: is a loop built, and how far off is it?

    python study/check_loops.py MIRROR LOOPS OUTPUT [--jobs 20]

LOOPS is the output of `build_loops.py`; only the names of the homologs it found are used, so
that both builders have the same templates to choose from. Other copies of the protein in the
entry are taken out, because they hold the answer. Each loop is built from the homologs and, apart
from that, with an arc.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
from common import BACKBONE, load, loops
from crimm_core.loops import Stretch, _entity, build_loops


def templates_for(directory: Path, loop: dict) -> list[str]:
    path = directory / f"{loop['id']}_{loop['chain']}_hidden.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    names = [
        r.get("source", {}).get("template", "")[:4].lower()
        for r in rows
        if r["method"] == "homology" and r["loop"]["start"] == loop["start"]
    ]
    return [n for n in dict.fromkeys(names) if n]


def check(task) -> dict:
    mirror, directory, loop = task
    out = {k: loop[k] for k in ("id", "chain", "start", "end")}
    try:
        s = load(mirror, loop["id"])
        place = Stretch(loop["chain"], loop["start"], loop["end"])
        same = np.flatnonzero(s.chains.entity == _entity(s, place.chain))
        twins = [c for c in s.chains.id[same].tolist() if c != place.chain]
        truth = _coordinates(s, place)
        s = s[~s.mask(chain=twins) & ~place.mask(s)] if twins else s[~place.mask(s)]
        found = [load(mirror, n) for n in templates_for(directory, loop)]
        for name, given, longest in (("homology", found, 0), ("arc", [], 99)):
            start = time.time()
            built, report = build_loops(
                s, given, longest_guess=longest, wanted=lambda p: p == place
            )
            row = {"templates": len(given), "refused": report[0].refused if report else ["no gap"]}
            if report and report[0].built:
                x = _coordinates(built, place)
                off = np.array([x[k] - v for k, v in truth.items() if k in x])
                row |= {
                    "rmsd": float(np.sqrt((off**2).sum(axis=1).mean())),
                    "trust": report[0].trust,
                    "fit": report[0].fit,
                }
            out[name] = row | {"seconds": round(time.time() - start, 1)}
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {str(error)[:200]}"
    return out


def _coordinates(s, place) -> dict:
    rows = np.flatnonzero(place.mask(s) & s.mask(atom=BACKBONE))
    numbers = s.residues.seq_id[s.atoms.residue[rows]].tolist()
    keys = zip(numbers, s.atoms.name[rows].tolist(), strict=True)
    return dict(zip(keys, s.xyz[0][rows], strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("loops", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    tasks = [(args.mirror, args.loops, x) for x in loops() if x["kind"] == "hidden"]
    with multiprocessing.Pool(args.jobs) as pool, open(args.output, "w") as file:
        for row in pool.imap_unordered(check, tasks):
            file.write(json.dumps(row) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
