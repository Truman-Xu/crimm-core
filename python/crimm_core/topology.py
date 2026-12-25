"""The molecular graph of a structure: what is bonded to what, and what is missing.

Bonds come from chemistry, not from a force field: the component definitions give those
inside a residue, the polymer sequence those between neighbours, and the file's own
struct_conn records the rest (disulfides, glycosylation, cyclic and branched peptides,
covalent ligands). A force field is applied to the finished graph, so a residue unknown to
a force field still has complete topology here.
"""

import dataclasses
import functools

import numpy as np

from ._native import connected_components, enumerate_paths
from .columns import Columns, dense, ranges
from .components import ComponentLibrary
from .errors import Issue, StructureError
from .structure import Structure

# Atoms that join residue i to i + 1: peptides, nucleic acids, peptide nucleic acids.
BACKBONE_LINKS = (("C", "N"), ("O3'", "P"), ("C'", "N1'"))
MAX_BACKBONE_BOND = 2.5  # Angstrom; ideal C-N is 1.33 and O3'-P 1.61
DISULFIDE_BOND = (1.5, 2.5)  # Angstrom; ideal 2.05. Closer sulfurs belong to overlapping models
MAX_HYDROGEN_BOND = 1.4  # Angstrom, covalent; ideal 0.9 to 1.35
HYDROGENS = ("H", "D")
MAX_HEAVY_NEIGHBORS = {"C": 4, "N": 4, "O": 2}
PHOSPHATE = ("P", "OP1", "OP2", "OP3")


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Bonds(Columns):
    a: np.ndarray  # atom rows, a < b
    b: np.ndarray
    order: np.ndarray  # 1 to 4; 0 if not known
    aromatic: np.ndarray
    kind: np.ndarray  # component, hydrogen, backbone, disulfide or link


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Missing(Columns):
    """Heavy atoms that a residue should have and the structure lacks."""

    residue: np.ndarray
    name: np.ndarray
    element: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Breaks(Columns):
    """Neighbouring residues of a polymer chain that are not bonded."""

    before: np.ndarray  # residue rows
    after: np.ndarray
    unobserved: np.ndarray  # number of residues without coordinates in between
    distance: np.ndarray  # of the atoms to be linked; NaN if one is absent


@dataclasses.dataclass(frozen=True, eq=False)
class Topology:
    structure: Structure
    bonds: Bonds
    contacts: np.ndarray  # (n, 2) atom rows of metal coordination; not bonds
    breaks: Breaks
    missing: Missing
    undefined: np.ndarray  # residues without a component definition
    unexpected: np.ndarray  # atoms that their component does not have
    issues: tuple[Issue, ...]

    def __repr__(self) -> str:
        return (
            f"<Topology of {self.structure.info.id or 'structure'}: {len(self.bonds)} bonds, "
            f"{len(self.breaks)} chain breaks, {len(self.missing)} missing heavy atoms>"
        )

    @functools.cached_property
    def bond_index(self) -> np.ndarray:
        """Bonds as an (n, 2) index array, each bond once."""
        return np.stack([self.bonds.a, self.bonds.b], axis=1).astype(np.int32)

    @functools.cached_property
    def _paths(self) -> tuple[np.ndarray, np.ndarray]:
        return enumerate_paths(len(self.structure), self.bond_index)

    @property
    def angles(self) -> np.ndarray:
        """Every bonded i-j-k once, as an (n, 3) index array."""
        return self._paths[0]

    @property
    def dihedrals(self) -> np.ndarray:
        """Every bonded i-j-k-l once, as an (n, 4) index array."""
        return self._paths[1]

    @functools.cached_property
    def molecules(self) -> np.ndarray:
        """The covalently connected molecule each atom belongs to."""
        return connected_components(len(self.structure), self.bond_index)

    @functools.cached_property
    def segments(self) -> np.ndarray:
        """The unbroken polymer stretch each residue belongs to; -1 outside polymers."""
        residues = self.structure.residues
        polymer = residues.seq_id > 0
        starts = np.r_[True, np.diff(residues.chain) != 0]
        starts[self.breaks.after] = True
        numbered = np.cumsum(starts & polymer) - 1
        return np.where(polymer, numbered, -1)


def build_topology(structure: Structure, components: ComponentLibrary | None = None) -> Topology:
    """Derive the molecular graph of a structure with one location per atom.

    `components` adds or replaces component definitions, e.g. for a ligand that is not in
    the CCD; otherwise the CCD is used, then the definitions in the file itself.
    Distances are taken from the first model.
    """
    s = structure
    if s.has_altlocs:
        raise StructureError(
            "the structure has alternate locations, so its bonds are ambiguous; "
            "choose one conformer first with structure.conformer()"
        )
    slots = _lay_out(s, components)
    issues = []
    attached = _extra_hydrogens(s, slots.unexpected)
    parts = [slots.component_bonds(), attached]
    unexpected = np.setdiff1d(slots.unexpected, attached.a)
    contacts, links = _linked(s, issues)
    backbone, breaks = _backbone(s, links)
    # Of bonds given twice the first stays, so a stated peptide bond counts as backbone.
    parts += [backbone, links, _unstated_disulfides(s, links, issues)]
    bonds = Bonds.concatenate(parts)
    low, high = np.minimum(bonds.a, bonds.b), np.maximum(bonds.a, bonds.b)
    _, first = dense(low, high)
    bonds = _without_impossible_links(s, bonds.replace(a=low, b=high)[np.sort(first)], issues)
    if len(slots.undefined):
        names = ", ".join(np.unique(s.residues.name[slots.undefined]).tolist()[:10])
        issues.append(
            Issue(
                "component-undefined",
                f"no definition, so no bonds inside: {names}",
                len(slots.undefined),
            )
        )
    if len(unexpected):
        issues.append(
            Issue(
                "atom-unexpected",
                "atoms their component does not have; left without bonds",
                len(unexpected),
            )
        )
    return Topology(
        structure=s,
        bonds=bonds,
        contacts=contacts,
        breaks=breaks,
        missing=_without_free_phosphate(s, slots.missing()),
        undefined=slots.undefined,
        unexpected=unexpected,
        issues=tuple(issues),
    )


def _lay_out(s: Structure, components: ComponentLibrary | None) -> "_Slots":
    """Match the residues to their definitions.

    The CCD goes before the file's own definitions, which lack charges and leaving atoms.
    But the CCD may have renamed atoms since the entry was written (QPJ in 7RBI), so a
    component whose atoms it does not know is taken from the file.
    """
    library = ComponentLibrary.gather(
        s.residues.name, components, ComponentLibrary.ccd(), s.components
    )
    slots = _Slots(s, library)
    strange = slots.unexpected[~np.isin(s.atoms.element[slots.unexpected], HYDROGENS)]
    if len(strange) == 0:
        return slots
    own = ComponentLibrary.gather(s.residues.name[s.atoms.residue[strange]], s.components)
    own = own.take(np.flatnonzero(np.diff(own.atom_offsets) > 0))
    if len(own) == 0:
        return slots
    other = _Slots(s, own | library)
    return other if len(other.unexpected) < len(slots.unexpected) else slots


class _Slots:
    """Every residue laid over its definition: one slot for each defined atom, holding the
    row of the atom or -1. Bonds and missing atoms are then lookups."""

    def __init__(self, s: Structure, library: ComponentLibrary):
        self.library = library
        self.component = library.find(s.residues.name)
        n_defined = np.diff(library.atom_offsets)
        self.undefined = np.flatnonzero(self.component < 0)
        self.count = np.where(self.component >= 0, n_defined[self.component], 0)
        self.base = np.cumsum(self.count) - self.count
        self.atom = np.full(int(self.count.sum()), -1, np.int64)

        position = self._positions(s)
        found = position >= 0
        self.atom[self.base[s.atoms.residue[found]] + position[found]] = np.flatnonzero(found)
        defined = self.component[s.atoms.residue] >= 0
        self.unexpected = np.flatnonzero(defined & ~found)

    def _positions(self, s: Structure) -> np.ndarray:
        """Where each atom stands in its component's definition; -1 if it does not."""
        defined = self.library.atoms
        names, code = np.unique(np.concatenate([defined.name, s.atoms.name]), return_inverse=True)
        n, span = len(defined), len(names)
        keys = defined.component.astype(np.int64) * span + code[:n]
        order = np.argsort(keys, kind="stable")
        component = self.component[s.atoms.residue]
        wanted = component * span + code[n:]
        at = np.searchsorted(keys[order], wanted)
        at = order[np.minimum(at, n - 1)] if n else np.zeros(len(wanted), np.int64)
        if n == 0:
            return np.full(len(wanted), -1)
        hit = (component >= 0) & (keys[at] == wanted)
        return np.where(hit, at - self.library.atom_offsets[component], -1)

    def component_bonds(self) -> Bonds:
        starts = self.library.bond_offsets
        known = np.flatnonzero(self.component >= 0)
        counts = np.diff(starts)[self.component[known]]
        bonds = self.library.bonds[ranges(starts[self.component[known]], counts)]
        base = np.repeat(self.base[known], counts)
        a, b = self.atom[base + bonds.a], self.atom[base + bonds.b]
        both = (a >= 0) & (b >= 0)
        return Bonds(
            a[both],
            b[both],
            bonds.order[both],
            bonds.aromatic[both],
            np.full(int(both.sum()), "component"),
        )

    def missing(self) -> Missing:
        known = np.flatnonzero(self.component >= 0)
        starts = self.library.atom_offsets[self.component[known]]
        atoms = self.library.atoms[ranges(starts, self.count[known])]
        residue = np.repeat(known, self.count[known])
        lost = (self.atom < 0) & ~atoms.leaving & ~np.isin(atoms.element, HYDROGENS)
        return Missing(residue[lost], atoms.name[lost], atoms.element[lost])


def _extra_hydrogens(s: Structure, unexpected: np.ndarray) -> Bonds:
    """Bonds of hydrogens that the definition does not name, to the closest heavy atom of
    their residue. Definitions describe one protonation state: a charged N-terminus, for
    one, carries H1 and H3 as well."""
    hydrogen = unexpected[np.isin(s.atoms.element[unexpected], HYDROGENS)]
    residue = s.atoms.residue[hydrogen]
    counts = np.diff(s.atom_offsets)[residue]
    i = np.repeat(np.arange(len(hydrogen)), counts)
    other = ranges(s.atom_offsets[residue], counts)
    distance = np.linalg.norm(s.xyz[0][hydrogen[i]] - s.xyz[0][other], axis=1)
    near = ~np.isin(s.atoms.element[other], HYDROGENS) & (distance <= MAX_HYDROGEN_BOND)
    i, other, distance = i[near], other[near], distance[near]
    order = np.lexsort((distance, i))
    i, other = i[order], other[order]
    closest = np.r_[True, np.diff(i) != 0][: len(i)]
    return _single_bonds(hydrogen[i[closest]], other[closest], "hydrogen")


def _without_free_phosphate(s: Structure, missing: Missing) -> Missing:
    """A nucleic acid may start with a 5' hydroxyl, so its first residue needs no
    phosphate. One that lacks only part of it is still reported."""
    first = s.residues.seq_id[missing.residue] == 1
    free = first & (_atom_of_residue(s, "P")[missing.residue] < 0)
    return missing[~(free & np.isin(missing.name, PHOSPHATE))]


def _single_bonds(a, b, kind) -> Bonds:
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    n = len(a)
    kind = np.full(n, kind) if isinstance(kind, str) else kind
    return Bonds(a, b, np.ones(n, np.int8), np.zeros(n, bool), kind)


def _linked(s: Structure, issues) -> tuple[np.ndarray, Bonds]:
    """Metal contacts, and the covalent bonds that the file states."""
    links = s.links
    metal = links[links.kind == "metalc"]
    covalent = links[
        ((links.kind == "disulf") | np.char.startswith(links.kind, "covale")) & (links.a != links.b)
    ]
    outside = int((~covalent.in_place).sum())
    if outside:
        issues.append(
            Issue(
                "link-to-symmetry-copy",
                "covalent links to a symmetry copy are left out",
                outside,
            )
        )
    covalent = covalent[covalent.in_place]
    kind = np.where(covalent.kind == "disulf", "disulfide", "link")
    return np.stack([metal.a, metal.b], axis=1), _single_bonds(covalent.a, covalent.b, kind)


def _without_impossible_links(s: Structure, bonds: Bonds, issues) -> Bonds:
    """Leave out stated links that give an atom more neighbours than its element allows.

    Overlapping molecules, and states of a reaction modelled on top of each other, get
    struct_conn records in the archive although they are not bonded (1O1E, 6IG1).
    """
    heavy = ~np.isin(s.atoms.element, HYDROGENS)
    counted = heavy[bonds.a] & heavy[bonds.b]
    degree = np.bincount(np.r_[bonds.a[counted], bonds.b[counted]], minlength=len(s))
    crowded = np.zeros(len(s), bool)
    for element, most in MAX_HEAVY_NEIGHBORS.items():
        crowded |= (s.atoms.element == element) & (degree > most)
    impossible = (bonds.kind == "link") & (crowded[bonds.a] | crowded[bonds.b])
    if impossible.any():
        issues.append(
            Issue(
                "link-impossible",
                "stated covalent links left out because an atom would have too many bonds",
                int(impossible.sum()),
            )
        )
    return bonds[~impossible]


def _backbone(s: Structure, links: Bonds) -> tuple[Bonds, Breaks]:
    """Bonds between consecutive polymer residues, and the places where there are none."""
    r, xyz = s.residues, s.xyz[0]
    before = np.flatnonzero(
        (np.diff(r.chain) == 0) & (r.seq_id[:-1] > 0) & (r.seq_id[1:] > r.seq_id[:-1])
    )
    skipped = r.seq_id[before + 1] - r.seq_id[before] - 1
    first = np.full(len(before), -1)
    second = np.full(len(before), -1)
    distance = np.full(len(before), np.nan)
    for name_a, name_b in BACKBONE_LINKS:
        a, b = _atom_of_residue(s, name_a)[before], _atom_of_residue(s, name_b)[before + 1]
        both = (a >= 0) & (b >= 0)
        gap = np.full(len(before), np.nan)
        gap[both] = np.linalg.norm(xyz[a[both]] - xyz[b[both]], axis=1)
        closer = both & ~(distance <= gap)
        first[closer], second[closer], distance[closer] = a[closer], b[closer], gap[closer]
    bonded = (skipped == 0) & (distance <= MAX_BACKBONE_BOND)
    # a stated link between the two residues joins them too, e.g. at a chromophore
    ends = s.atoms.residue[np.stack([links.a, links.b])]
    low, high = ends.min(axis=0), ends.max(axis=0)
    stated = np.isin(before, low[high == low + 1])
    broken = ~bonded & ~stated
    return (
        _single_bonds(first[bonded], second[bonded], "backbone"),
        Breaks(before[broken], before[broken] + 1, skipped[broken], distance[broken]),
    )


def _atom_of_residue(s: Structure, name: str) -> np.ndarray:
    """The atom called `name` in each residue; -1 where there is none."""
    rows = np.flatnonzero(s.atoms.name == name)
    out = np.full(len(s.residues), -1)
    out[s.atoms.residue[rows]] = rows
    return out


def _unstated_disulfides(s: Structure, links: Bonds, issues) -> Bonds:
    """Pairs of cysteine sulfurs at bonding distance that no record mentions."""
    sulfur = _atom_of_residue(s, "SG")
    sulfur = sulfur[(s.residues.name == "CYS") & (sulfur >= 0)]
    sulfur = sulfur[~np.isin(sulfur, np.concatenate([links.a, links.b]))]
    xyz = s.xyz[0][sulfur]
    order = np.argsort(xyz[:, 0], kind="stable")
    sulfur, xyz = sulfur[order], xyz[order]
    # sweep along x: only neighbours in the sorted order can be close
    stops = np.searchsorted(xyz[:, 0], xyz[:, 0] + DISULFIDE_BOND[1], side="right")
    here = np.arange(len(sulfur))
    counts = np.maximum(stops - here - 1, 0)
    i, j = np.repeat(here, counts), ranges(here + 1, counts)
    distance = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    close = (distance >= DISULFIDE_BOND[0]) & (distance <= DISULFIDE_BOND[1])
    if close.any():
        issues.append(
            Issue("disulfide-inferred", "disulfides found by distance only", int(close.sum()))
        )
    return _single_bonds(sulfur[i[close]], sulfur[j[close]], "disulfide")
