"""CGenFF parameters for the ligands of a prepared topology, from the licensed program.

    ff, notes = with_cgenff(ff, topology, residues, "path/to/cgenff", directory)

CGenFF works on whole molecules, so residues bonded to others are not for it.
"""

import re
import subprocess
from pathlib import Path

import numpy as np

from ..topology import Topology

PENALTY = re.compile(r"param penalty=\s*([\d.]+)\s*;\s*charge penalty=\s*([\d.]+)")
BOND_TYPES = {1: "1", 2: "2", 3: "3"}


def mol2(top: Topology, residue: int, name: str) -> str:
    """One residue in Tripos format, with the bond orders and hydrogens it has here."""
    s, bonds = top.structure, top.bonds
    first, last = int(s.atom_offsets[residue]), int(s.atom_offsets[residue + 1])
    mine = (bonds.a >= first) & (bonds.b < last)
    rows = zip(
        bonds.a[mine].tolist(), bonds.b[mine].tolist(), bonds.order[mine].tolist(), strict=True
    )
    atoms = [
        f"{i:<6d} {n:<8s} {x:9.4f} {y:9.4f} {z:9.4f} {e:<6s} 1 {name} 0.0"
        for i, (n, e, (x, y, z)) in enumerate(
            zip(
                s.atoms.name[first:last].tolist(),
                s.atoms.element[first:last].tolist(),
                s.xyz[0][first:last].tolist(),
                strict=True,
            ),
            1,
        )
    ]
    lines = [
        f"{i:<5d} {a - first + 1:<5d} {b - first + 1:<5d} {BOND_TYPES.get(order, 'un')}"
        for i, (a, b, order) in enumerate(rows, 1)
    ]
    count = f"{len(atoms)} {len(lines)} 1 0 0"
    head = ["@<TRIPOS>MOLECULE", name, count, "SMALL", "NO_CHARGES", ""]
    return "\n".join([*head, "@<TRIPOS>ATOM", *atoms, "@<TRIPOS>BOND", *lines, ""])


def with_cgenff(ff, top: Topology, residues, program: str, directory: Path):
    """The force field with a stream file for each kind of residue, and a note for each kind:
    its penalties, or why there is none."""
    s = top.structure
    linked = top.bonds.a[s.atoms.residue[top.bonds.a] != s.atoms.residue[top.bonds.b]]
    other = top.bonds.b[s.atoms.residue[top.bonds.a] != s.atoms.residue[top.bonds.b]]
    linked = set(s.atoms.residue[np.r_[linked, other]].tolist())
    files, notes, done = [], {}, {}
    for r in np.asarray(residues).tolist():
        component = str(s.residues.name[r])
        atoms = slice(s.atom_offsets[r], s.atom_offsets[r + 1])
        key = (component, tuple(s.atoms.name[atoms].tolist()))
        if r in linked:
            notes[component] = "bonded to another residue"
            continue
        if key in done:
            continue
        name = component if component not in notes else f"{component}{len(done)}"
        done[key] = name
        answer = subprocess.run(
            [program, "-a"],
            input=mol2(top, r, name),
            encoding="ascii",
            capture_output=True,
            check=False,
        )
        found = PENALTY.search(answer.stdout)
        if answer.returncode or not found:
            why = [x for x in answer.stderr.splitlines() if x.strip()]
            notes[name] = "CGenFF: " + (why[-1][:200] if why else "no parameters")
            continue
        if re.search(r"(?m)^LONEPAIR", answer.stdout):
            notes[name] = "lone pairs, which crimm-core does not support"
            continue
        path = directory / f"ligand_{name}.str".lower()
        path.write_text(answer.stdout)
        files.append(path)
        notes[name] = {"parameters": float(found[1]), "charges": float(found[2])}
    return (ff.read(*files) if files else ff), notes


class CGenFF:
    """The program as a source of parameters for `procedures.apply_force_field`.

    The stream files are kept in `directory` if it is given.
    """

    def __init__(self, program: str, directory=None):
        self.program, self.directory = str(program), directory

    def __call__(self, ff, topology: Topology, residues):
        import tempfile

        if self.directory is None:
            with tempfile.TemporaryDirectory() as folder:
                return with_cgenff(ff, topology, residues, self.program, Path(folder))
        Path(self.directory).mkdir(parents=True, exist_ok=True)
        return with_cgenff(ff, topology, residues, self.program, Path(self.directory))
