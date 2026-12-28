"""What the scripts of the study share: its entries, and how a structure is read."""

import csv
from pathlib import Path

import crimm_core as cc
import numpy as np
from crimm_core.adaptors.crimm import AMINO_ACIDS as AMINO_ACIDS

HERE = Path(__file__).parent
BACKBONE = ("N", "CA", "C", "O")


def entries(split: str) -> list[str]:
    with open(HERE / "entries.csv") as file:
        return [row["id"] for row in csv.DictReader(file) if row["split"] == split]


def loops() -> list[dict]:
    with open(HERE / "loops.csv") as file:
        rows = list(csv.DictReader(file))
    return [r | {"start": int(r["start"]), "end": int(r["end"])} for r in rows]


def load(mirror: Path, entry: str) -> cc.Structure:
    """The first assembly, one conformer, without hydrogens and water."""
    s = cc.read(mirror / entry[1:3] / f"{entry}.cif").model(0)
    if s.assemblies:
        s = s.assembly(s.assemblies[0].id)
    s = s.conformer()
    return s[~np.isin(s.atoms.element, ("H", "D")) & ~s.mask(kind="water")]


def loop_mask(s: cc.Structure, loop: dict, margin: int = 0) -> np.ndarray:
    """The atoms of a loop, with `margin` residues on either side."""
    numbers = range(loop["start"] - margin, loop["end"] + margin + 1)
    return s.mask(chain=loop["chain"], seq_id=numbers)


def residues_of(s: cc.Structure, loop: dict) -> list[dict]:
    """The residues of a loop as plain data: number, component, and atoms by name."""
    out = []
    rows = np.unique(s.atoms.residue[loop_mask(s, loop)])
    for r in rows.tolist():
        atoms = slice(s.atom_offsets[r], s.atom_offsets[r + 1])
        out.append(
            {
                "number": int(s.residues.seq_id[r]),
                "name": str(s.residues.name[r]),
                "atoms": dict(
                    zip(s.atoms.name[atoms].tolist(), s.xyz[0][atoms].tolist(), strict=True)
                ),
            }
        )
    return out
