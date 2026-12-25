"""Make a structure complete: missing atoms, ends of chains, protonation, hydrogens.

    plan = cc.prepare(structure.topology())
    print(plan.decisions)                       # what would be done, and why
    plan = plan.choose(3, "neutral")            # change row 3
    ready = plan.apply()                        # a Topology with every atom in place

Nothing here refers to a force field.
"""

import dataclasses
import functools
from typing import Self

import numpy as np

from .completion import complete_heavy_atoms
from .components import ComponentLibrary
from .decisions import Decisions, Recorder
from .editing import Addition, edit, remove
from .errors import Issue, StructureError
from .hydrogens import Parents, place_hydrogens
from .layout import HYDROGENS, Layout, lay_out
from .protonation import Protonation, protonate
from .topology import Bonds, Topology, build_topology

ENDS = ("charged", "neutral", "cap")
STAND_INS = {"MSE": "MET", "UNK": "ALA"}
HYDROGEN_BOND_LENGTH = (0.6, 1.6)  # Angstrom; others in the file are placed again
CLASH = 1.6  # Angstrom between heavy atoms that are not bonded


def prepare(
    topology: Topology,
    *,
    ph: float = 7.0,
    termini: str = "charged",
    breaks: str = "cap",
    hydrogens: str = "keep",
    replace: dict[str, str] | None = None,
    pka: dict[int, float] | None = None,
) -> "Plan":
    """Decide how to complete a structure. Nothing is changed until `Plan.apply`.

    Parameters
    ----------
    ph
        Titratable groups are set to their state at this pH, by typical pKa values.
    termini
        For the ends of the sequence: "charged", "neutral" or "cap" (ACE and NME).
    breaks
        The same for ends that are there because residues were not observed.
    hydrogens
        "keep" uses the hydrogens in the file where they agree with the decisions, and
        reads the protonation from residues that have them all; "rebuild" ignores them.
    replace
        Components to build as another one. The default is selenomethionine as methionine
        and unknown amino acids as alanine; {} replaces nothing.
    pka
        Calculated pKa values, by residue row, used in place of the typical ones.
    """
    for name, value in (("termini", termini), ("breaks", breaks)):
        if value not in ENDS:
            raise ValueError(f"{name} must be one of {', '.join(ENDS)}, not {value!r}")
    if hydrogens not in ("keep", "rebuild"):
        raise ValueError(f"hydrogens must be 'keep' or 'rebuild', not {hydrogens!r}")
    if topology.structure.n_models > 1:
        raise StructureError("the structure has several models; choose one with structure.model(0)")
    replace = STAND_INS if replace is None else replace
    return Plan(topology, ph, termini, breaks, hydrogens, dict(replace), dict(pka or {}), {})


@dataclasses.dataclass(frozen=True, eq=False)
class Plan:
    """What preparation will do. A plan is a value: `choose` returns another one."""

    topology: Topology
    ph: float
    termini: str
    breaks: str
    hydrogens: str
    replace: dict[str, str]
    pka: dict[int, float]
    wishes: dict[tuple[int, str, str], str]

    def __repr__(self) -> str:
        kinds, counts = np.unique(self.decisions.kind, return_counts=True)
        listed = ", ".join(f"{n} {k}" for k, n in zip(kinds.tolist(), counts, strict=True))
        name = self.topology.structure.info.id or "structure"
        return f"<Plan for {name} at pH {self.ph:g}: {listed or 'nothing to decide'}>"

    def choose(self, rows, choice: str) -> Self:
        """Another plan in which these rows of `decisions` have this choice.

        `rows` is a row number, an index array or a mask. A `rebuild` or `replace` row also
        takes the name of any other component of the same class, which mutates the residue.
        """
        picked = self.decisions[np.atleast_1d(rows)]
        keys = zip(picked.residue.tolist(), picked.kind.tolist(), picked.atom.tolist(), strict=True)
        plan = dataclasses.replace(self, wishes=self.wishes | dict.fromkeys(keys, choice))
        plan.decisions  # noqa: B018  reports a choice that is not possible now, not later
        return plan

    def mutate(self, residue: int, component: str) -> Self:
        """Another plan in which a residue is built as another component."""
        if component not in ComponentLibrary.ccd():
            raise StructureError(f"{component!r} is not in the Chemical Component Dictionary")
        return dataclasses.replace(
            self, wishes=self.wishes | {(int(residue), "replace", ""): component}
        )

    @property
    def decisions(self) -> Decisions:
        return self._decided[0]

    @functools.cached_property
    def _decided(self):
        record = Recorder(self.topology.structure, self.wishes)
        top = _with_replacements(self.topology, self.replace, record)
        if self.hydrogens == "rebuild":
            top = remove(top, np.isin(top.structure.atoms.element, HYDROGENS))
        done = complete_heavy_atoms(top, self.termini, self.breaks, record)
        if len(done.topology.structure) == 0:
            raise StructureError("no residue has enough atoms to be prepared")
        state = protonate(
            done.topology, done.origin, done.ends, done.untouched, self.ph, self.pka, record
        )
        return record.finish(), done, state

    def apply(self) -> Topology:
        """The complete structure and its topology.

        Atoms are in the order of the component definitions. Built atoms have serial 0,
        formal charges are in `structure.atoms.charge`.
        """
        decisions, done, state = self._decided
        ready = _with_hydrogens(done.topology, state)
        issues = list(ready.issues)
        dropped = int(np.sum((decisions.kind == "rebuild") & (decisions.choice == "drop")))
        if dropped:
            issues.append(Issue("residue-dropped", "residues with too few atoms left out", dropped))
        if done.untouched.any():
            issues.append(
                Issue(
                    "residue-incomplete",
                    "residues left as they are, without added hydrogens",
                    int(done.untouched.sum()),
                )
            )
        clashes = _count_clashes(ready)
        if clashes:
            issues.append(
                Issue("clash", f"pairs of heavy atoms closer than {CLASH} A, not bonded", clashes)
            )
        return dataclasses.replace(ready, issues=tuple(issues))


# ------------------------------------------------------------------------------ replacement


def _with_replacements(top: Topology, replace: dict[str, str], record: Recorder) -> Topology:
    """Give residues another component, and keep the atoms the two have in common."""
    s = top.structure
    wished = {r for r, kind, _ in record._wishes if kind == "replace"}
    listed = np.flatnonzero(np.isin(s.residues.name, list(replace))).tolist()
    names = s.residues.name.astype("U16")
    keep = np.ones(len(s), bool)
    atom_names, elements = s.atoms.name.astype("U8"), s.atoms.element.astype("U2")
    for residue in sorted(wished.union(listed)):
        old = str(names[residue])
        default = replace.get(old, old)
        rows = np.arange(*s.atom_offsets[residue : residue + 2])
        if (
            old == "UNK"
            and not np.isin(atom_names[rows], ("N", "CA", "C", "O", "CB", "OXT", "H", "HA")).all()
        ):
            default = old  # it was modelled as something larger
        reason = f"{old} is built as {default}" if default != old else f"{old} has a side chain"
        new = record.settle(residue, "replace", "", default, ("*", old), reason)
        if new == old:
            continue
        if new not in ComponentLibrary.ccd():
            raise StructureError(f"{new!r} is not in the Chemical Component Dictionary")
        names[residue] = new
        if (old, new) == ("MSE", "MET"):
            selenium = rows[elements[rows] == "Se"]
            atom_names[selenium], elements[selenium] = "SD", "S"
        common = _shared_atoms(old, new, atom_names[rows].tolist())
        keep[rows] = [n in common for n in atom_names[rows].tolist()]
    if (names == s.residues.name).all():
        return top
    changed = dataclasses.replace(
        s,
        atoms=s.atoms.replace(name=atom_names, element=elements),
        residues=s.residues.replace(name=names),
    )[keep]
    if len(changed.residues) < len(s.residues):
        raise StructureError("a replaced residue has no atom in common with its new component")
    return build_topology(changed, top.components)


def _shared_atoms(old: str, new: str, names: list[str]) -> set[str]:
    """Atoms that stay when a residue is replaced: all that a similar component has too, or
    the backbone and CB of an amino acid."""
    library = ComponentLibrary.ccd().take(ComponentLibrary.ccd().find([new]))
    wanted = dict(zip(library.atoms.name.tolist(), library.atoms.element.tolist(), strict=True))
    if (old, new) == ("MSE", "MET") or "CA" not in wanted:
        return {n for n in names if n in wanted}
    return {n for n in names if n in ("N", "CA", "C", "O", "OXT", "CB", "H", "HA") and n in wanted}


# -------------------------------------------------------------------------------- hydrogens


def _with_hydrogens(top: Topology, state: Protonation) -> Topology:
    top = dataclasses.replace(top, bonds=state.bonds)
    s, bonds = top.structure, state.bonds
    heavy = ~np.isin(s.atoms.element, HYDROGENS)
    # hydrogens of the file stay where their number is right,
    parent = np.full(len(s), -1)
    for h, other in ((bonds.a, bonds.b), (bonds.b, bonds.a)):
        attached = ~heavy[h] & heavy[other]
        parent[h[attached]] = other[attached]
    attached = np.flatnonzero(parent >= 0)
    there = np.bincount(parent[attached], minlength=len(s))
    # and where they are at a bonding distance, also from an atom that was rebuilt
    length = np.linalg.norm(s.xyz[0][attached] - s.xyz[0][parent[attached]], axis=1)
    far = (length < HYDROGEN_BOND_LENGTH[0]) | (length > HYDROGEN_BOND_LENGTH[1])
    settled = there == state.hydrogens
    settled[parent[attached[far]]] = False
    keep = heavy | ((parent >= 0) & settled[parent])
    # a residue that was left alone keeps what it has
    frozen = np.zeros(len(s.residues), bool)
    frozen[top.undefined] = True
    frozen[s.atoms.residue[top.unexpected]] = True
    frozen[top.missing.residue] = True
    keep |= frozen[s.atoms.residue]
    count = np.where(settled | ~heavy | frozen[s.atoms.residue], 0, state.hydrogens)

    layout = lay_out(s, top.components)
    parents = _describe_parents(top, state, layout, count)
    xyz = np.where(heavy[:, None], s.xyz[0], np.nan)
    placed = place_hydrogens(parents, xyz, s.atoms.element, state.hydrogens)
    carrier = np.repeat(parents.atom, parents.count)
    names = _hydrogen_names(s, layout, carrier, keep)
    n = len(carrier)
    new = Addition(
        residue=s.atoms.residue[carrier],
        name=names,
        element=np.full(n, "H"),
        xyz=placed,
        bonds=Bonds(
            carrier,
            len(s) + np.arange(n),
            np.ones(n, np.int8),
            np.zeros(n, bool),
            np.full(n, "component"),
        ),
    )
    charged = dataclasses.replace(
        top, structure=dataclasses.replace(s, atoms=s.atoms.replace(charge=state.charge))
    )
    all_names = np.r_[s.atoms.name, names]
    position = _definition_order(s, layout, np.r_[s.atoms.residue, new.residue], all_names)
    ready, _ = edit(charged, keep, new, position)
    return dataclasses.replace(ready, issues=top.issues)


def _describe_parents(top, state, layout: Layout, count) -> Parents:
    s, bonds = top.structure, state.bonds
    n = len(s)
    heavy = ~np.isin(s.atoms.element, HYDROGENS)
    rows = np.flatnonzero(heavy[bonds.a] & heavy[bonds.b])
    start = np.r_[bonds.a[rows], bonds.b[rows]]
    end = np.r_[bonds.b[rows], bonds.a[rows]]
    order = np.lexsort((end, start))
    start, end = start[order], end[order]
    offset = np.searchsorted(start, np.arange(n + 1))
    slot = np.arange(len(start)) - offset[start]
    around = np.full((n, 4), -1)
    fits = slot < 4
    around[start[fits], slot[fits]] = end[fits]

    multiple = bonds.aromatic | (bonds.order > 1)
    unsaturated = np.zeros(n, bool)
    unsaturated[bonds.a[multiple]] = unsaturated[bonds.b[multiple]] = True
    triple = np.zeros(n, bool)
    doubles = np.zeros(n, np.int64)
    for ends in (bonds.a, bonds.b):
        triple[ends[bonds.order == 3]] = True
        np.add.at(doubles, ends[bonds.order == 2], 1)
    nitrogen = (s.atoms.element == "N") & (state.charge <= 0)
    beside = np.zeros(n, bool)
    beside[start[unsaturated[end] & np.isin(s.atoms.element[end], ("C", "N"))]] = True
    oxygen_like = np.isin(s.atoms.element, ("O", "S", "Se"))
    planar = (unsaturated & ~oxygen_like) | (nitrogen & beside)

    atom = np.flatnonzero(count > 0)
    first = around[atom, 0]
    # the lowest neighbour of the first neighbour other than the atom itself
    beyond = np.where(first[:, None] >= 0, around[first], -1)
    beyond = np.where(beyond == atom[:, None], -1, beyond)
    reference = np.take_along_axis(beyond, np.argmax(beyond >= 0, axis=1)[:, None], 1)[:, 0]
    second = np.where(around[atom, 1] >= 0, around[atom, 1], reference)
    return Parents(
        atom=atom,
        count=np.minimum(count[atom], 4),
        around=around[atom],
        planar=planar[atom],
        linear=triple[atom] | (doubles[atom] > 1),
        reference=reference,
        ideal=_ideal_positions(layout, s, atom, first, second),
    )


def _ideal_positions(layout: Layout, s, atom, first, second) -> np.ndarray:
    """Where the definition has an atom, two atoms next to it and its first hydrogen."""
    library = layout.library
    slot_of = np.full(len(s) + 1, -1)
    there = layout.atom >= 0
    slot_of[layout.atom[there]] = np.flatnonzero(there)
    known = layout.component >= 0
    base = np.where(known, library.atom_offsets[layout.component], 0) - layout.base

    def ideal(rows):
        rows = np.where(rows >= 0, rows, len(s))
        definition = slot_of[rows] + base[s.atoms.residue[np.minimum(rows, len(s) - 1)]]
        found = slot_of[rows] >= 0
        xyz = library.atoms.xyz[np.where(found, definition, 0)].astype(float)
        return np.where(found[:, None], xyz, np.nan)

    defined = _defined_hydrogens(library)
    rows = slot_of[atom] + base[s.atoms.residue[atom]]
    rows = np.where(slot_of[atom] >= 0, rows, -1)
    hydrogen = np.array([defined.get(i, [(-1, "")])[0][0] for i in rows.tolist()], np.int64)
    h_xyz = np.where(hydrogen[:, None] >= 0, library.atoms.xyz[hydrogen], np.nan)
    return np.stack([ideal(atom), ideal(first), ideal(second), h_xyz], axis=1)


@functools.lru_cache(maxsize=8)
def _defined_hydrogens(library: ComponentLibrary) -> dict[int, list[tuple[int, str]]]:
    """(row, name) of the hydrogens on each heavy atom of a library; leaving ones last."""
    atoms, bonds = library.atoms, library.bonds
    start = library.atom_offsets[bonds.component]
    is_h = np.isin(atoms.element, HYDROGENS)
    a, b = start + bonds.a, start + bonds.b
    rows = np.r_[np.stack([a, b], 1)[is_h[b] & ~is_h[a]], np.stack([b, a], 1)[is_h[a] & ~is_h[b]]]
    found: dict[int, list[tuple[int, str]]] = {}
    for parent, h in sorted(rows.tolist(), key=lambda r: (r[0], atoms.leaving[r[1]], r[1])):
        found.setdefault(parent, []).append((h, str(atoms.name[h])))
    return found


def _hydrogen_names(s, layout: Layout, carrier, keep) -> np.ndarray:
    """Names from the definition; made up, but unique in the residue, for extra hydrogens."""
    library = layout.library
    defined = _defined_hydrogens(library)
    slot_of = np.full(len(s), -1)
    there = layout.atom >= 0
    slot_of[layout.atom[there]] = np.flatnonzero(there)
    names: list[str] = []
    taken: dict[int, set[str]] = {}
    count = 0
    for i, atom in enumerate(carrier.tolist()):
        residue = int(s.atoms.residue[atom])
        if residue not in taken:
            rows = np.arange(*s.atom_offsets[residue : residue + 2])
            taken[residue] = set(s.atoms.name[rows[keep[rows]]].tolist())
        if i == 0 or carrier[i - 1] != atom:
            total = int(np.searchsorted(carrier, atom, side="right")) - i
            count = 0
            choices = []
            if slot_of[atom] >= 0:
                start = library.atom_offsets[layout.component[residue]] - layout.base[residue]
                choices = [n for _, n in defined.get(int(slot_of[atom] + start), [])]
            if s.atoms.name[atom] == "N" and total == 3 and "H" in choices:
                choices = ["H1", "H2", "H3"]  # the wwPDB names of a charged amino end
        free = [n for n in choices if n not in taken[residue]]
        if free:
            name = free[0]
        else:
            others = _names_of(library, int(layout.component[residue]))
            name = _new_name(str(s.atoms.name[atom]), taken[residue] | others)
        taken[residue].add(name)
        names.append(name)
        count += 1
    return np.array(names, "U4") if names else np.empty(0, "U4")


@functools.lru_cache(maxsize=1024)
def _names_of(library: ComponentLibrary, component: int) -> frozenset[str]:
    """All atom names of a component. A reader takes an atom of such a name for that atom,
    so hydrogens it does not have need other names."""
    if component < 0:
        return frozenset()
    rows = slice(*library.atom_offsets[component : component + 2])
    return frozenset(library.atoms.name[rows].tolist())


def _new_name(parent: str, taken: set[str]) -> str:
    stem = "H" + parent[1:3]
    candidates = [
        stem,
        "H" + parent,
        *(f"{stem}{i}" for i in range(1, 10)),
        *(f"H{i}" for i in range(1, 1000)),
    ]
    return next(n for n in candidates if n not in taken and len(n) <= 4)


def _definition_order(s, layout: Layout, residue, names) -> np.ndarray:
    """The place of each atom in its component; atoms it does not have come last."""
    library = layout.library
    component = layout.component[residue]
    values, code = np.unique(np.r_[library.atoms.name, names], return_inverse=True)
    n, span = len(library.atoms), len(values)
    keys = library.atoms.component.astype(np.int64) * span + code[:n]
    order = np.argsort(keys)
    wanted = component * span + code[n:]
    at = order[np.minimum(np.searchsorted(keys[order], wanted), n - 1)]
    found = (component >= 0) & (keys[at] == wanted)
    return np.where(found, at - library.atom_offsets[component], 10**6 + np.arange(len(names)))


def _count_clashes(top: Topology) -> int:
    from ._native import neighbors

    s = top.structure
    heavy = np.flatnonzero(~np.isin(s.atoms.element, HYDROGENS))
    xyz = s.xyz[0][heavy]
    pairs = neighbors(xyz, xyz, CLASH)
    pairs = heavy[pairs[pairs[:, 0] < pairs[:, 1]]]
    n = len(s)
    bonded = np.isin(pairs[:, 0] * n + pairs[:, 1], top.bonds.a.astype(np.int64) * n + top.bonds.b)
    contact = np.isin(
        pairs[:, 0] * n + pairs[:, 1],
        top.contacts.min(axis=1, initial=n) * n + top.contacts.max(axis=1, initial=0),
    )
    return int((~bonded & ~contact).sum())
