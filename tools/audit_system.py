"""Prepare entries of a PDB mirror, apply CHARMM36, and check the result.

    python tools/audit_system.py <mirror> --every 300 --offset 150 --workers 12 > audit.jsonl

Writes one JSON line for each entry, and a summary to stderr. The mirror is laid out as
<mirror>/ab/1abc.cif(.gz).
"""

import argparse
import collections
import json
import multiprocessing
import sys
from pathlib import Path

import crimm_core as cc
import numpy as np
from crimm_core.elements import METALS
from crimm_core.structure import KINDS_OF_POLYMER

VALENCE = {"C": 4, "N": 3, "O": 2}


def flaws(top) -> dict[str, int]:
    """Things that no correctly prepared structure has."""
    s, bonds = top.structure, top.bonds
    n, element, charge = len(s), s.atoms.element, s.atoms.charge
    hydrogen = np.isin(element, ("H", "D"))
    built = s.atoms.serial == 0
    order = np.maximum(bonds.order, 1)
    total = np.bincount(bonds.a, order, n) + np.bincount(bonds.b, order, n)
    metal = np.isin(element, [*METALS, "B"])
    skipped = metal.copy()
    skipped[bonds.a[metal[bonds.b]]] = skipped[bonds.b[metal[bonds.a]]] = True
    left_alone = np.zeros(len(s.residues), bool)
    left_alone[np.r_[top.missing.residue, top.undefined, s.atoms.residue[top.unexpected]]] = True
    skipped |= left_alone[s.atoms.residue]
    wrong = np.zeros(n, bool)
    for symbol, valence in VALENCE.items():
        expected = valence + (charge if symbol != "C" else -np.abs(charge))
        wrong |= (element == symbol) & (total != expected) & ~skipped
    length = np.linalg.norm(s.xyz[0][bonds.a] - s.xyz[0][bonds.b], axis=1)
    to_hydrogen = (hydrogen[bonds.a] | hydrogen[bonds.b]) & (built[bonds.a] | built[bonds.b])
    names = set(zip(s.atoms.residue.tolist(), s.atoms.name.tolist(), strict=True))
    found = {
        "no coordinates": int((~np.isfinite(s.xyz[0])).any(axis=1).sum()),
        "valence": int(wrong.sum()),
        "hydrogen bond length": int((to_hydrogen & ((length < 0.85) | (length > 1.6))).sum()),
        "repeated name": n - len(names),
    }
    return {k: v for k, v in found.items() if v}


def audit(path: str) -> dict:
    record = {"id": Path(path).name.split(".")[0]}
    try:
        s = cc.read(path)
        s = (s.model(0) if s.n_models > 1 else s).conformer()
        ready = cc.prepare(s.topology()).apply()
        system = cc.ForceField.charmm36().assign(ready)
    except cc.CrimmError as error:
        return record | {"refused": str(error)}
    except Exception as error:  # a bug: the audit is there to find it
        return record | {"crashed": f"{type(error).__name__}: {error}"}
    s = ready.structure
    kind = s.residue_kind
    unknown = system.undefined
    whole = np.ones(int(ready.molecules.max()) + 1, bool)
    whole[ready.molecules[np.isin(s.atoms.residue, unknown)]] = False
    partial = np.bincount(ready.molecules, system.particles.charge)
    formal = np.bincount(ready.molecules, s.atoms.charge)
    return record | {
        "atoms": len(s),
        "polymer residues": int(np.isin(kind, KINDS_OF_POLYMER).sum()),
        "flaws": flaws(ready),
        "untyped": dict(
            collections.Counter(f"{kind[r]} {s.residues.name[r]}" for r in unknown.tolist())
        ),
        "charge differs": int((whole & (np.abs(partial - formal) > 0.01)).sum()),
        "missing terms": len(system.missing),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mirror", type=Path)
    parser.add_argument("--every", type=int, default=300)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--largest", type=float, default=40, help="skip larger files (MB)")
    options = parser.parse_args()
    paths = sorted(options.mirror.glob("??/*.cif*"))[options.offset :: options.every]
    small = [str(p) for p in paths if p.stat().st_size < options.largest * 1e6]
    totals: collections.Counter = collections.Counter()
    with multiprocessing.Pool(options.workers, maxtasksperchild=50) as pool:
        for record in pool.imap_unordered(audit, small):
            print(json.dumps(record), flush=True)
            totals["entries"] += 1
            totals["refused"] += "refused" in record
            totals["crashed"] += "crashed" in record
            if "atoms" not in record:
                continue
            totals["atoms"] += record["atoms"]
            totals["polymer residues"] += record["polymer residues"]
            totals["entries with a flaw"] += bool(record["flaws"])
            untyped = {
                k: n for k, n in record["untyped"].items() if k.split()[0] in KINDS_OF_POLYMER
            }
            totals["polymer residues untyped"] += sum(untyped.values())
            totals["entries with all of the polymer typed"] += not untyped
            totals["entries typed completely"] += not record["untyped"]
            totals["entries where charges differ"] += bool(record["charge differs"])
            totals["entries with missing terms"] += bool(record["missing terms"])
    print(f"{len(paths) - len(small)} larger files skipped", file=sys.stderr)
    for name, value in totals.items():
        print(f"{value:>12,}  {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
