"""Does crimm get the same structure from crimm-core as from its own parser?

    python study/compare_readers.py MIRROR [--split work] [--output FILE]

Reads every study entry both ways, compares atoms, residues, sequences and links, then lets
crimm generate topology from each. A difference in the second part that the first does not
explain would be a fault of the bridge. Needs crimm.
"""

import argparse
import collections
import csv
import json
import multiprocessing
import warnings
from pathlib import Path

import crimm_core as cc
import numpy as np
from crimm.IO import MMCIFParser
from crimm.Modeller import TopologyGenerator
from crimm.StructEntities.OrganizedModel import OrganizedModel
from crimm.Utils.StructureUtils import resolve_altlocs
from crimm_core.adaptors.crimm import to_crimm

SEQUENCE = ("reported_res", "missing_res", "can_seq", "known_seq", "author_chain_id")
FEW = 3  # examples kept of each difference


def read_with_core(path: Path):
    s = cc.read(path).model(0)
    s = s[~np.isin(s.atoms.element, "H")].conformer("first")
    return to_crimm(s.topology()).models[0]


def read_with_crimm(path: Path):
    parser = MMCIFParser(
        first_model_only=True,
        include_hydrogens=False,
        include_solvent=True,
        use_bio_assembly=False,
        QUIET=True,
    )
    model = parser.get_structure(str(path)).models[0]
    resolve_altlocs(model, altloc="first", QUIET=True)
    return model


def atoms(model) -> dict:
    return {
        (chain.id, residue.id, residue.resname, atom.name, atom.element): atom.coord
        for chain in model
        for residue in chain
        for atom in residue.get_atoms()
    }


def links(model, category: str) -> set:
    """Pairs of atoms by chain, residue and name. Not by alternate location: crimm keeps the
    label of the one chosen."""
    pairs = model.connect_atoms.get(category, [])
    return {tuple(sorted(str((*a.get_full_id()[2:4], a.name)) for a in p)) for p in pairs}


def differences(core, native) -> dict[str, list]:
    found = collections.defaultdict(list)
    a, b = atoms(core), atoms(native)
    found["atom only from crimm-core"] = sorted(a.keys() - b.keys(), key=str)
    found["atom only from crimm"] = sorted(b.keys() - a.keys(), key=str)
    found["atom moved"] = [k for k in a.keys() & b.keys() if np.abs(a[k] - b[k]).max() > 2e-3]
    for chain in core:
        if chain.id not in native:
            continue
        other = native[chain.id]
        if chain.chain_type != other.chain_type:
            found["chain type"].append((chain.id, chain.chain_type, other.chain_type))
        for name in SEQUENCE:
            if hasattr(other, name):
                pair = [str(getattr(c, name, None)).replace("\n", "") for c in (chain, other)]
                if pair[0] != pair[1]:
                    found[name].append((chain.id, *(p[:120] for p in pair)))
    for category in ("disulf", "covale", "metalc"):
        x, y = links(core, category), links(native, category)
        found[f"{category} only from crimm-core"] = sorted(x - y)
        found[f"{category} only from crimm"] = sorted(y - x)
    return {name: [len(items), *items[:FEW]] for name, items in found.items() if items}


def generate(model) -> str:
    """What crimm makes of the model: counts of the terms, or the error."""
    try:
        model = OrganizedModel(model)
        TopologyGenerator().generate_model(model, coerce=True, allow_segments=True)
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:200]}"
    counts = collections.Counter()
    for chain in model:
        if chain.topology is not None:
            counts.update({name: len(terms or []) for name, terms in chain.topology})
    disulfides = sum({a.name for a in bond} == {"SG"} for bond in model.topology.bonds or [])
    return f"ok {dict(counts)} disulfides={disulfides}"


def examine(path: Path) -> dict:
    warnings.simplefilter("ignore")
    out = {"id": path.name[:4]}
    models = {}
    for name, read in (("core", read_with_core), ("crimm", read_with_crimm)):
        try:
            models[name] = read(path)
        except Exception as error:
            out[f"{name} reading"] = f"{type(error).__name__}: {str(error)[:200]}"
    if len(models) == 2:
        out["differences"] = differences(models["core"], models["crimm"])
    for name, model in models.items():
        out[f"{name} topology"] = generate(model)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("--split", default="work")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    with open(Path(__file__).with_name("entries.csv")) as file:
        ids = [row["id"] for row in csv.DictReader(file) if row["split"] == args.split]
    paths = [args.mirror / i[1:3] / f"{i}.cif" for i in ids]
    with multiprocessing.Pool(args.jobs) as pool:
        results = list(pool.imap(examine, paths))
    if args.output:
        args.output.write_text(json.dumps(results, indent=1, default=str))

    counts = collections.Counter(n for r in results for n in r.get("differences", ()))
    print(f"{len(results)} entries")
    for name, count in counts.most_common():
        print(f"{count:5}  {name}")
    for name in ("core", "crimm"):
        failed = sum(f"{name} reading" in r for r in results)
        done = sum(r.get(f"{name} topology", "").startswith("ok") for r in results)
        print(f"{name}: {failed} not read, topology for {done}")
    same = sum(r.get("core topology") == r.get("crimm topology") for r in results)
    print(f"same topology or same error: {same}")


if __name__ == "__main__":
    main()
