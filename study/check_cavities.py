"""Compare ligand and centroid seeding on the docking work set, never the unseen set.

python study/check_cavities.py MIRROR results.jsonl --jobs 6
The ligand is removed before detection. Pose coverage is conditional on a known site,
not a test of blind pocket discovery. Other ligands can be cofactors, not leakage.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from common import entries
from crimm_core._native import neighbors
from crimm_core.adaptors import fpocket
from crimm_core.cavity import SPACING
from crimm_core.procedures import create_system
from run_workflows import largest_ligand
from to_charmm import load

METHODS = ("single", "multi", "adaptive", "probe")


def within(query, points, radius):
    mask = np.zeros(len(query), bool)
    if len(points):
        mask[neighbors(query, points, radius)[:, 0]] = True
    return mask


def one(args):
    mirror, entry = args
    result = {"id": entry}
    try:
        s = load(mirror, entry)
        chain = largest_ligand(s)
        if chain is None:
            return result | {"skipped": True}
        prep = create_system(s, "docking", assembly=None)
        direct = prep.select_pocket(ligand=chain, define_cavity=False)
        pose = direct.pose.xyz[0]
        receptor = direct.receptor
        protein = receptor.mask(kind="protein")
        xyz = receptor.xyz[0]
        contact = within(xyz, pose, 4.0) & protein
        other = receptor.mask(kind="ligand") & ~direct.pocket_atoms
        # Count only whole ligand residues outside the direct 6 Å shell.
        other &= ~receptor.whole_residues(direct.pocket_atoms)
        other &= np.diff(receptor.atom_offsets)[receptor.atoms.residue] >= 10
        result.update(
            chain=chain,
            ligand=str(direct.pose.residues.name[0]),
            atoms=len(pose),
            contacts=int(contact.sum()),
            direct=int((direct.pocket_atoms & protein).sum()),
            other=bool(other.any()),
        )
        center = pose.mean(axis=0)

        def record(name, selection):
            grid = selection.cavity
            mask = selection.pocket_atoms
            model = selection.pocket_model
            result[name] = dict(
                samples=len(grid),
                volume=model.volume if model else len(grid) * SPACING**3,
                rank=model.rank if model else None,
                coverage=float(within(pose, grid, 2.0).mean()),
                recall=float(mask[contact].mean()) if contact.any() else None,
                shell=int((mask & protein).sum()),
                extra_ligand=bool((mask & other).any()),
            )

        for method in METHODS:
            record(method + "_ligand", prep.select_pocket(ligand=chain, method=method))
            record(method + "_center", direct.select_pocket(center=center, method=method))
        models = fpocket.predict(receptor)
        result["models"] = len(models)
        for name, model in (
            ("fpocket_first", models[0] if models else None),
            ("fpocket_ligand", fpocket.nearest(models, pose)),
            ("fpocket_center", fpocket.nearest(models, center)),
        ):
            if model is None:
                result[name] = dict(
                    samples=0,
                    volume=0,
                    rank=None,
                    coverage=0,
                    recall=0 if contact.any() else None,
                    shell=0,
                    extra_ligand=False,
                )
            else:
                record(name, direct.select_pocket(model=model))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def report(rows):
    assert len(set(x["id"] for x in rows)) == len(rows)
    valid = [x for x in rows if not x.get("skipped") and "error" not in x]
    print(
        "entries, skipped, errors, eligible:",
        len(rows),
        sum(bool(x.get("skipped")) for x in rows),
        sum("error" in x for x in rows),
        len(valid),
    )
    print("with other distant ligands:", sum(x["other"] for x in valid))
    names = [f"{m}_{seed}" for m in METHODS for seed in ("ligand", "center")]
    print("method n nonempty >=80% <50%-nonempty meanCov meanRecall extraLigand medianShell")
    for name in [*names, "fpocket_first", "fpocket_ligand", "fpocket_center"]:
        v = [x[name] for x in rows if name in x]
        if not v:
            continue
        found = [x for x in v if x["samples"]]
        print(
            name,
            len(v),
            len(found),
            sum(x["coverage"] >= 0.8 for x in v),
            sum(x["coverage"] < 0.5 for x in found),
            round(np.mean([x["coverage"] for x in v]), 3),
            round(np.mean([x["recall"] for x in v if x["recall"] is not None]), 3),
            sum(x["extra_ligand"] for x in v),
            np.median([x["shell"] for x in found]) if found else "-",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with args.output.open("x") as out, Pool(args.jobs) as pool:
        for row in pool.imap_unordered(one, [(args.mirror, entry) for entry in entries("work")]):
            print(json.dumps(row), file=out, flush=True)
    report([json.loads(line) for line in args.output.read_text().splitlines()])
