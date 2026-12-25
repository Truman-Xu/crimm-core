"""Add and remove atoms of a topology without deriving its bonds again."""

import dataclasses

import numpy as np

from .structure import Atoms, Residues, Structure
from .topology import Bonds, Breaks, Missing, Topology


@dataclasses.dataclass(frozen=True, eq=False)
class Addition:
    """Atoms to add. Bonds and residues refer to combined rows: the old ones first, then
    the new ones."""

    residue: np.ndarray
    name: np.ndarray
    element: np.ndarray
    xyz: np.ndarray
    bonds: Bonds
    residues: Residues | None = None  # new residues
    after: np.ndarray | None = None  # for each new residue, the position it takes: an old
    # row plus or minus less than a half


def edit(top: Topology, keep, new: Addition, position=None) -> tuple[Topology, np.ndarray]:
    """The topology with only the atoms in the mask `keep`, and with those of `new`.

    `position` sorts the atoms within their residues (default: old ones first). Returns the
    topology and, for each of its atoms, the combined row it had. Built atoms get serial 0.
    """
    s = top.structure
    n_old, n_new = len(s), len(new.name)
    n = n_old + n_new
    keep = np.r_[np.asarray(keep, bool), np.ones(n_new, bool)]
    residues, place = s.residues, np.arange(len(s.residues), dtype=float)
    if new.residues is not None:
        residues = Residues.concatenate([residues, new.residues])
        place = np.r_[place, new.after]
    residue = np.r_[s.atoms.residue, new.residue].astype(np.int64)
    position = np.arange(n) if position is None else np.asarray(position)
    rows = np.flatnonzero(keep)
    rows = rows[np.lexsort((rows, position[rows], place[residue[rows]]))]

    new_row = np.full(n, -1)
    new_row[rows] = np.arange(len(rows))
    kept, first, renumbered = np.unique(
        place[residue[rows]], return_index=True, return_inverse=True
    )
    kept_residues = residue[rows][first]
    residue_row = np.full(len(residues), -1)
    residue_row[kept_residues] = np.arange(len(kept))
    residues = residues[kept_residues]
    kept_chains, chain = np.unique(residues.chain, return_inverse=True)

    b_iso = np.bincount(s.atoms.residue, s.atoms.b_iso, len(s.residues)) / np.maximum(
        np.diff(s.atom_offsets), 1
    )
    b_iso = np.r_[b_iso, np.zeros(len(residue_row) - len(b_iso))][new.residue]
    atoms = Atoms.concatenate(
        [
            s.atoms,
            Atoms(
                name=new.name,
                element=new.element,
                altloc=np.full(n_new, ""),
                residue=new.residue,
                occupancy=np.ones(n_new),
                b_iso=b_iso,
                charge=np.zeros(n_new, s.atoms.charge.dtype),
                serial=np.zeros(n_new, s.atoms.serial.dtype),
            ),
        ]
    )[rows].replace(residue=renumbered)
    links = s.links
    links = links[(new_row[links.a] >= 0) & (new_row[links.b] >= 0)]
    structure: Structure = dataclasses.replace(
        s,
        atoms=atoms,
        residues=residues.replace(chain=chain),
        chains=s.chains[kept_chains],
        xyz=np.concatenate([s.xyz[0], new.xyz])[rows][None],
        links=links.replace(a=new_row[links.a], b=new_row[links.b]),
    )
    bonds = Bonds.concatenate([top.bonds, new.bonds])
    a, b = new_row[bonds.a], new_row[bonds.b]
    both = (a >= 0) & (b >= 0)
    bonds = bonds[both].replace(a=np.minimum(a, b)[both], b=np.maximum(a, b)[both])
    contacts = new_row[top.contacts]
    before, after = residue_row[top.breaks.before], residue_row[top.breaks.after]
    there = (before >= 0) & (after >= 0)
    missing = residue_row[top.missing.residue]
    undefined, unexpected = residue_row[top.undefined], new_row[top.unexpected]
    edited = dataclasses.replace(
        top,
        structure=structure,
        bonds=bonds,
        contacts=contacts[(contacts >= 0).all(axis=1)],
        breaks=Breaks(
            before[there], after[there], top.breaks.unobserved[there], top.breaks.distance[there]
        ),
        missing=Missing(missing, top.missing.name, top.missing.element)[missing >= 0],
        undefined=undefined[undefined >= 0],
        unexpected=unexpected[unexpected >= 0],
    )
    return edited, rows


def remove(top: Topology, atoms) -> Topology:
    """The topology without the atoms in a mask."""
    none, text = np.empty(0, np.int64), np.empty(0, "U4")
    bonds = Bonds(none, none, none.astype(np.int8), none.astype(bool), text)
    nothing = Addition(none, text, text, np.empty((0, 3)), bonds)
    return edit(top, ~np.asarray(atoms, bool), nothing)[0]
