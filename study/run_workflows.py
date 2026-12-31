"""Run the workflows of step 5 over the entries and count what stops them.

    python study/run_workflows.py MIRROR OUTPUT TASK --templates LOOPS --models DIR
        [--cgenff PROGRAM] [--allow kind=procedure ...] [--profile loops] [--jobs 14]

OUTPUT gets a directory for each entry and `summary.jsonl`. For docking the largest ligand that is
not bonded to anything is taken, whatever it is. What md exports is read by CHARMM.
"""

import argparse
import json
import multiprocessing
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from common import entries
from crimm_core.review import PROFILES, TASKS, Finding, Review, parse_allow
from to_charmm import load
from workflows import dataset, docking, md, templates_for

LIGAND = 10  # heavy atoms at least
READ = """
from pycharmm import lingo, psf
lingo.charmm_script("stream load.str")
lingo.charmm_script("energy")
print("READ", psf.get_natom(), lingo.get_energy_value("ENER"), flush=True)
"""


def largest_ligand(s) -> str | None:
    """The chain of the largest free ligand."""
    ends = s.atoms.residue[s.topology().bond_index]
    linked = np.unique(ends[ends[:, 0] != ends[:, 1]])
    size = np.diff(s.atom_offsets)
    free = (s.residue_kind == "ligand") & (size >= LIGAND)
    free[linked] = False
    if not free.any() or not (s.residue_kind == "protein").any():
        return None
    return str(s.chains.id[s.residues.chain[int(np.argmax(np.where(free, size, 0)))]])


def read_by_charmm(directory: Path) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", READ], cwd=directory, capture_output=True, text=True, check=False
    )
    found = re.search(r"READ (\d+) (\S+)", done.stdout)
    return {"atoms": int(found[1]), "energy": float(found[2])} if found else {"atoms": 0}


def one(task) -> dict:
    mirror, entry, output, name, allow, options = task
    start, out = time.time(), {"id": entry}
    directory = output / entry
    directory.mkdir(parents=True, exist_ok=True)
    source = mirror / entry[1:3] / f"{entry}.cif"
    try:
        given = templates_for(mirror, options["templates"], options["models"], entry)
        out["templates"] = [p.stem for p in given]
        if name == "docking":
            chain = largest_ligand(load(mirror, entry))
            if chain is None:
                return out | {"skipped": "no free ligand"}
            prep = docking(source, directory, allow, given, chain)
        elif name == "md":
            prep = md(source, directory, allow, given, options["cgenff"])
        else:
            prep = dataset(source, directory, allow)
        review = prep.review
        if name == "dataset":  # the export adds to it
            review = Review(name, allow)
            saved = json.loads((directory / "review.json").read_text())["findings"]
            for f in saved:
                f.pop("open")
            review.findings = [Finding(**f) for f in saved]
        out["findings"] = [
            {"kind": f.kind, "where": f.where, "level": f.level, "chosen": f.chosen, "open": f.open}
            for f in review.findings
        ]
        out["state"] = "stopped" if review.open else "clear"
        if name == "md" and not review.open:
            out["written"] = len(prep.system.structure)
            out["charmm"] = read_by_charmm(directory)
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    return out | {"seconds": round(time.time() - start, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--cgenff")
    parser.add_argument("--allow", nargs="*", default=[])
    parser.add_argument("--profile", choices=PROFILES, default="")
    parser.add_argument("--jobs", type=int, default=14)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    allow = parse_allow(args.allow, args.profile)
    options = {"cgenff": args.cgenff, "templates": args.templates, "models": args.models}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    chosen = [e for e in entries("work") if not args.only or e in args.only]
    tasks = [(args.mirror, e, output, args.task, allow, options) for e in chosen]
    with (
        multiprocessing.Pool(args.jobs, maxtasksperchild=4) as pool,
        open(output / "summary.jsonl", "w") as file,
    ):
        for row in pool.imap_unordered(one, tasks):
            file.write(json.dumps(row) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
