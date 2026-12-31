"""CHARMM: PSF, coordinate, topology and parameter files.

    from crimm_core.adaptors import charmm
    charmm.export(system, "run")     # then, in CHARMM: stream load.str

The parameter file has the values of this system only, each with its own atom types, so
that nothing depends on the order in which force-field files are read. NAMD, OpenMM and
other programs that take CHARMM files read them too.
"""

import re
from pathlib import Path

import numpy as np

from ..forcefield import System
from ..review import STOP, Finding
from . import Adaptor


def _relaxed(prep):
    if prep.relaxed is None:
        return Finding("not-relaxed", "CHARMM", "call relax_structure to check clashes", STOP)
    return None


inputs = Adaptor("charmm", "md", (_relaxed,))

SEGMENT_LETTERS = {"protein": "P", "dna": "N", "rna": "N", "hybrid": "N", "water": "W", "ion": "I"}
OTHER_LETTER = "L"
MAX_NAME = 8  # characters in the extended formats


def segments(system: System) -> np.ndarray:
    """A segment id for each residue: a letter for the kind, the chain, and a number for
    each unbroken stretch, such as PA1 and PA2."""
    s = system.structure
    stretch = system.topology.segments
    starts = np.r_[True, (np.diff(s.residues.chain) != 0) | (np.diff(stretch) != 0)]
    piece = np.cumsum(starts) - 1
    names: list[str] = []
    count: dict[str, int] = {}
    kinds = s.residue_kind
    for first in np.flatnonzero(starts).tolist():
        letter = SEGMENT_LETTERS.get(str(kinds[first]), OTHER_LETTER)
        chain = re.sub(r"\W", "", str(s.chains.id[s.residues.chain[first]]))
        stem = letter + chain
        count[stem] = count.get(stem, 0) + 1
        name = f"{stem}{count[stem]}"
        if len(name) > MAX_NAME or name in names:
            name = f"{letter}{len(names):07d}"
        names.append(name)
    return np.array(names)[piece]


LOAD = """* Load the topology, the parameters, the PSF and the coordinates
*

read rtf card name system.rtf
read param card flex name system.prm
read psf card xplor name system.psf
read coor card name system.crd

return
"""


def export(system: System, directory) -> Path:
    """Write system.psf, .crd, .rtf and .prm, and load.str, which reads them."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_psf(system, directory / "system.psf")
    write_crd(system, directory / "system.crd")
    write_rtf(system, directory / "system.rtf")
    write_prm(system, directory / "system.prm")
    (directory / "load.str").write_text(LOAD)
    return directory


def write_rtf(system: System, path=None) -> str:
    """The atom types and their masses. The residues are in the PSF."""
    lines = [f"* Atom types of {system.structure.info.id or 'structure'}", "*", "36 1", ""]
    lines += _masses(system)
    return _finish([*lines, "", "END"], path)


def write_prm(system: System, path=None) -> str:
    """The parameters of the system, in kcal/mol, Angstrom and degrees."""
    system.require_complete()
    p = system.particles
    _, first = np.unique(p.type, return_index=True)
    kinds = zip(
        *(x[first].tolist() for x in (p.type, p.epsilon, p.radius, p.epsilon_14, p.radius_14)),
        strict=True,
    )
    angles, impropers = system.angles, system.impropers
    lines = [f"* Parameters of {system.structure.info.id or 'structure'}", "*", ""]
    lines += ["ATOMS", *_masses(system), "", "BONDS"]
    lines += _by_type(system, system.bonds.atoms, system.bonds.k, system.bonds.r0)
    lines += ["", "ANGLES"]
    lines += _by_type(system, angles.atoms, angles.k, angles.theta0, angles.k_ub, angles.r_ub)
    lines += ["", "DIHEDRALS"]
    dihedrals = system.dihedrals
    lines += _by_type(system, dihedrals.atoms, dihedrals.k, dihedrals.n, dihedrals.delta)
    lines += ["", "IMPROPER"]
    lines += _by_type(system, impropers.atoms, impropers.k, impropers.n, impropers.psi0)
    lines += ["", "CMAP"]
    cmaps = system.cmaps
    seen = set()
    for types, k in zip(p.type[cmaps.atoms].tolist(), cmaps.map.tolist(), strict=True):
        if k not in seen:
            seen.add(k)
            lines.append(f"{' '.join(types)} {system.maps.shape[1]}")
            for row in system.maps[k].tolist():
                lines += [" ".join(f"{e:.6f}" for e in row[i : i + 5]) for i in range(0, 24, 5)]
    lines += [
        "",
        "NONBONDED nbxmod 5 atom cdiel fshift vatom vdistance vfswitch -",
        "cutnb 14.0 ctofnb 12.0 ctonnb 10.0 eps 1.0 e14fac 1.0 wmin 1.5",
    ]
    lines += [f"{t} 0.0 {-e:.6f} {r:.6f} 0.0 {-e4:.6f} {r4:.6f}" for t, e, r, e4, r4 in kinds]
    if system.pairs:
        lines += ["", "NBFIX"]
        lines += [f"{a} {b} {-e:.6f} {r:.6f}" for (a, b), (e, r) in system.pairs.items()]
    return _finish([*lines, "", "END"], path)


def _masses(system: System) -> list[str]:
    types, first = np.unique(system.particles.type, return_index=True)
    masses = system.particles.mass[first].tolist()
    return [f"MASS -1 {t} {m:.6f}" for t, m in zip(types.tolist(), masses, strict=True)]


def _by_type(system: System, atoms, *values) -> list[str]:
    """One line for each combination of atom types, read from either end, and values."""
    lines = {}
    columns = zip(*(v.tolist() for v in values), strict=True)
    for types, numbers in zip(system.particles.type[atoms].tolist(), columns, strict=True):
        key = " ".join(min(types, types[::-1]))
        lines[f"{key} " + " ".join(f"{v:g}" for v in numbers)] = None
    return sorted(lines)


def _finish(lines: list[str], path) -> str:
    text = "\n".join([*lines, ""])
    if path is not None:
        Path(path).write_text(text)
    return text


def _atom_order(system: System) -> np.ndarray:
    """Rows of the atoms as CHARMM wants them: charge groups in one piece."""
    residue = system.structure.atoms.residue
    return np.lexsort((np.arange(len(residue)), system.particles.group, residue))


def _names(system: System):
    """(segment, residue number, residue name) of each residue."""
    r = system.structure.residues
    numbers = np.char.add(r.auth_seq_id.astype(str), r.ins_code)
    names = np.array([t.split("+")[0] for t in system.template.tolist()], str)
    segment = segments(system)
    keys = np.char.add(np.char.add(segment, "/"), numbers)
    _, first, count = np.unique(keys, return_index=True, return_counts=True)
    for start in first[count > 1].tolist():  # a number used twice: count within the segment
        same = np.flatnonzero(segment == segment[start])
        numbers = numbers.astype("U12")
        numbers[same] = np.arange(1, len(same) + 1).astype(str)
    return segment, numbers, names


def write_psf(system: System, path=None) -> str:
    """The PSF in extended XPLOR format, which holds any number of atoms."""
    system.require_complete()
    order = _atom_order(system)
    row = np.empty(len(order), np.int64)
    row[order] = np.arange(1, len(order) + 1)
    s, p = system.structure, system.particles[order]
    residue = s.atoms.residue[order]
    segment, number, name = (column[residue] for column in _names(system))
    atoms = [
        f"{i:>10d} {a:<8s} {b:<8s} {c:<8s} {d:<8s} {t:<6s} {q:>14.6f}{m:>14.6f}{0:>8d}"
        for i, (a, b, c, d, t, q, m) in enumerate(
            zip(
                segment.tolist(), number.tolist(), name.tolist(), p.name.tolist(),
                p.type.tolist(), p.charge.tolist(), p.mass.tolist(), strict=True,
            ),
            1,
        )
    ]  # fmt: skip
    starts = np.flatnonzero(np.r_[True, np.diff(p.group) != 0])
    sizes = np.diff(np.r_[starts, len(order)])
    index = np.repeat(np.arange(len(starts)), sizes)
    total = np.bincount(index, np.abs(p.charge))
    net = np.bincount(index, p.charge)
    kind = np.where(total < 1e-6, 0, np.where(np.abs(net) < 1e-4, 1, 2))
    groups = np.stack([starts, kind, np.zeros_like(kind)], axis=1)
    distinct = np.unique(system.dihedrals.atoms.reshape(-1, 4), axis=0)
    parts = [
        "PSF EXT CMAP XPLOR",
        "",
        f"{1:>10d} !NTITLE",
        f"* {s.info.id or 'structure'}, written by crimm_core",
        "",
        f"{len(order):>10d} !NATOM",
        *atoms,
        "",
        _section("NBOND: bonds", row[system.bonds.atoms], 8),
        _section("NTHETA: angles", row[system.angles.atoms], 9),
        _section("NPHI: dihedrals", row[distinct.astype(np.int64)], 8),
        _section("NIMPHI: impropers", row[system.impropers.atoms], 8),
        _section("NDON: donors", np.empty((0, 2), int), 8),
        _section("NACC: acceptors", np.empty((0, 2), int), 8),
        f"{0:>10d} !NNB\n",
        _numbers(np.zeros(len(order), int), 8),
        f"{len(groups):>10d}{0:>10d} !NGRP NST2",
        _numbers(groups.ravel(), 9),
        f"{0:>10d}{0:>10d} !NUMLP NUMLPH",
        "",
        _section("NCRTERM: cross-terms", row[system.cmaps.atoms], 8),
    ]
    text = "\n".join(parts)
    if path is not None:
        Path(path).write_text(text)
    return text


def _section(title: str, rows: np.ndarray, per_line: int) -> str:
    return f"{len(rows):>10d} !{title}\n{_numbers(rows.ravel(), per_line)}"


def _numbers(values: np.ndarray, per_line: int) -> str:
    text = np.char.mod("%10d", values).tolist() if len(values) else []
    lines = ["".join(text[i : i + per_line]) for i in range(0, len(text), per_line)]
    return "\n".join([*lines, ""]) if lines else "\n"


def write_crd(system: System, path=None) -> str:
    """The coordinates in extended CARD format, in the order of the PSF."""
    order = _atom_order(system)
    s = system.structure
    residue = s.atoms.residue[order]
    segment, number, name = (column[residue] for column in _names(system))
    rows = zip(
        (residue + 1).tolist(), name.tolist(), system.particles.name[order].tolist(),
        s.xyz[0][order].tolist(), segment.tolist(), number.tolist(),
        s.atoms.b_iso[order].tolist(), strict=True,
    )  # fmt: skip
    lines = ["* " + (s.info.id or "structure"), "*", f"{len(order):>10d}  EXT"]
    lines += [
        f"{i:>10d}{r:>10d}  {n:<8s}  {a:<8s}{x:20.10f}{y:20.10f}{z:20.10f}"
        f"  {g:<8s}  {k:<8s}{b:20.10f}"
        for i, (r, n, a, (x, y, z), g, k, b) in enumerate(rows, 1)
    ]
    return _finish(lines, path)
