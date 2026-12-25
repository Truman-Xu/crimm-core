"""First stage of preparation: every heavy atom that belongs in the structure is there.

Residues with missing atoms are rebuilt or dropped, open valences are filled, and the ends
of polymer stretches get a terminal group or a cap.
"""

import dataclasses
import string

import numpy as np

from .columns import ranges
from .components import ComponentLibrary
from .decisions import Recorder
from .editing import Addition, edit
from .geometry import place, unit
from .layout import HYDROGENS, Layout
from .rebuild import CONTACT, Surroundings, body_of, complete
from .structure import Residues
from .topology import Bonds, Topology

MAX_REJOINED_BOND = 2.2  # Angstrom; between neighbours of which one end was rebuilt
BACKBONE = {"C": "N", "O3'": "P"}


@dataclasses.dataclass(frozen=True, eq=False)
class Completed:
    topology: Topology
    origin: np.ndarray  # residue row in the input; -1 for a cap
    ends: dict[tuple[int, str], str]  # (residue row in the input, "N" or "C") -> choice
    untouched: np.ndarray  # mask of residues left incomplete, which get no hydrogens


def complete_heavy_atoms(top: Topology, termini: str, breaks: str, record: Recorder) -> Completed:
    return _Completion(top, termini, breaks, record).run()


class _Completion:
    def __init__(self, top: Topology, termini, breaks, record):
        self.top, self.record = top, record
        self.s = s = top.structure
        self.default_end = {"terminus": termini, "break": breaks}
        self.library = library = top.components | ComponentLibrary.ccd().take(
            ComponentLibrary.ccd().find(["ACE", "NME"])
        )
        self.layout = Layout(s, library)
        # one row for each slot of the layout
        self.slot_residue = np.repeat(np.arange(len(s.residues)), self.layout.count)
        known = self.layout.component >= 0
        self.slot_definition = ranges(
            library.atom_offsets[self.layout.component[known]], self.layout.count[known]
        )
        self.slot_xyz = np.where(
            (self.layout.atom >= 0)[:, None], s.xyz[0][self.layout.atom], np.nan
        )
        self.heavy = ~np.isin(library.atoms.element, HYDROGENS)[self.slot_definition]
        self.leaving = library.atoms.leaving[self.slot_definition]
        parent = _neighbor_of_leaving(library)[self.slot_definition]
        base = np.repeat(self.layout.base, self.layout.count)
        self.slot_parent = np.where(parent >= 0, base + parent, -1)
        self.polymer = s.residues.seq_id > 0
        peptide = np.char.find(library.entries.type, "peptide") >= 0
        self.peptide = self.polymer & known & peptide[self.layout.component]
        self.partners = self._partners(top.bonds)
        self.removed = np.zeros(len(s), bool)
        self.dropped = np.zeros(len(s.residues), bool)
        self.untouched = np.zeros(len(s.residues), bool)
        self.untouched[top.undefined] = True
        self.untouched[s.atoms.residue[top.unexpected]] = True
        self.new_slots: list[int] = []
        self.new_bonds: list[tuple[int, int]] = []  # pairs of slots, between residues
        self.caps: list[tuple] = []
        self.ends: dict[tuple[int, str], str] = {}

    # ------------------------------------------------------------------------- stages

    def run(self) -> Completed:
        busy = self._incomplete_residues()
        atoms = self.s.atoms
        heavy = ~np.isin(atoms.element, HYDROGENS)
        ends = self._possible_ends()
        self.surroundings = Surroundings(
            self.s.xyz[0][heavy], atoms.residue[heavy], np.union1d(busy, ends)
        )
        for residue in busy.tolist():
            self._rebuild(residue)
        self.partners = self._partners(self.top.bonds)  # some residues may be gone
        self._rejoin_neighbors()
        for residue in np.union1d(self._incomplete_residues(), self._possible_ends()).tolist():
            if not self.dropped[residue] and not self.untouched[residue]:
                self._finish_carboxyl_end(residue)
                self._fill_valences(residue)
                self._finish_amine_end(residue)
        return self._assemble()

    def _incomplete_residues(self) -> np.ndarray:
        """Residues that lack a heavy atom which no link accounts for."""
        there = ~np.isnan(self.slot_xyz[:, 0])
        core = self.slot_residue[self.heavy & ~self.leaving & ~there]
        # a leaving atom is due if its neighbour is there and has fewer links than places
        due = self.heavy & self.leaving & ~there & (self.slot_parent >= 0)
        due[due] = there[self.slot_parent[due]]
        places = np.bincount(self.slot_parent[due], minlength=len(there))
        links = np.zeros(len(self.s) + 1, np.int64)
        for atom, others in self.partners.items():
            links[atom] = len(others)
        open_slots = places > links[self.layout.atom]  # row -1 has no links
        found = np.union1d(core, self.slot_residue[open_slots])
        return found[~self.dropped[found] & ~self.untouched[found]]

    def _possible_ends(self) -> np.ndarray:
        """Peptide residues whose backbone N or C is not bonded to a neighbour."""
        rows = np.flatnonzero(self.peptide & ~self.dropped)
        bonded = {name: set() for name in ("N", "C")}
        for atom in self.partners:
            name = self.s.atoms.name[atom]
            if name in bonded:
                bonded[name].add(int(self.s.atoms.residue[atom]))
        return np.array(
            [r for r in rows.tolist() if r not in bonded["N"] or r not in bonded["C"]], np.int64
        )

    # ----------------------------------------------------------------------- a residue

    def _view(self, residue):
        """(first slot, definition of the atoms, body, atoms that are there)."""
        layout, library = self.layout, self.library
        base, count = int(layout.base[residue]), int(layout.count[residue])
        component = int(layout.component[residue])
        start = library.atom_offsets[component]
        atoms = library.atoms[start : start + count]
        xyz = self.slot_xyz[base : base + count]
        there = np.flatnonzero(self.heavy[base : base + count] & ~np.isnan(xyz[:, 0]))
        return base, atoms, body_of(library, component), {i: xyz[i] for i in there.tolist()}

    def _links_of(self, residue, base, known) -> dict[int, list[np.ndarray]]:
        """For each atom, the positions of the atoms of other residues bonded to it."""
        found = {}
        for i in known:
            atom = int(self.layout.atom[base + i])
            if atom in self.partners:
                found[i] = [self.s.xyz[0][p] for p in self.partners[atom]]
        for a, b in self.new_bonds:
            for here, there in ((a, b), (b, a)):
                if self.slot_residue[here] == residue:
                    found.setdefault(here - base, []).append(self.slot_xyz[there])
        return found

    def _anchors(self, atoms, body, known, links) -> dict[int, np.ndarray]:
        """Where a leaving atom made room for a link, the position of what took its place."""
        anchors = {}
        for i, positions in links.items():
            free = [n for n in body.neighbors[i] if atoms.leaving[n] and n not in known]
            anchors.update(zip(free, positions, strict=False))
        return anchors

    def _place(self, residue, wanted) -> bool:
        base, atoms, body, known = self._view(residue)
        links = self._links_of(residue, base, known)
        anchors = self._anchors(atoms, body, known, links)
        built = complete(body, known, wanted, anchors, self.surroundings.of(residue))
        if built is None:
            return False
        for i, xyz in built.items():
            self.slot_xyz[base + i] = xyz
            self.new_slots.append(base + i)
        self.surroundings.add(residue, list(built.values()))
        return True

    def _end_kind(self, residue, side) -> str:
        """An end of the sequence is a terminus; where residues were not observed or the
        chain is interrupted, it is a break."""
        r, seq = self.s.residues, self.s.sequences
        chain = r.chain[residue]
        numbers = seq.seq_id[seq.entity == self.s.chains.entity[chain]]
        if len(numbers) == 0:
            numbers = r.seq_id[r.chain == chain]
        last = numbers.min() if side == "start" else numbers.max()
        return "terminus" if r.seq_id[residue] == last else "break"

    def _rebuild(self, residue) -> None:
        base, atoms, body, known = self._view(residue)
        wanted = [
            i
            for i in range(len(atoms))
            if self.heavy[base + i] and not atoms.leaving[i] and i not in known
        ]
        links = self._links_of(residue, base, known)
        wanted = _without_displaced(wanted, atoms, body, known, links)
        wanted = self._settle_phosphate(residue, base, atoms, body, known, links, wanted)
        if not wanted:
            return
        names = " ".join(atoms.name[wanted].tolist())
        anchors = self._anchors(atoms, body, known, links)
        built = complete(body, known, wanted, anchors, self.surroundings.of(residue))
        polymer = bool(self.polymer[residue])
        if built is None:
            default, options = ("drop" if polymer else "leave"), ("drop", "leave")
            reason = f"too few atoms to place {names}"
        else:
            default, options = "build", ("build", "drop", "leave")
            reason = f"missing {names}"
        choice = self.record.settle(residue, "rebuild", "", default, options, reason)
        if choice == "build":
            for i, xyz in built.items():
                self.slot_xyz[base + i] = xyz
                self.new_slots.append(base + i)
            self.surroundings.add(residue, list(built.values()))
        elif choice == "drop":
            self.dropped[residue] = True
            self.removed[slice(*self.s.atom_offsets[residue : residue + 2])] = True
            self.slot_xyz[base : base + len(atoms)] = np.nan
        else:
            self.untouched[residue] = True

    def _settle_phosphate(self, residue, base, atoms, body, known, links, wanted):
        """The 5' end of a nucleic acid: a hydroxyl or a phosphate."""
        names = atoms.name.tolist()
        if not self.polymer[residue] or not {"P", "O5'"} <= set(names):
            return wanted
        p, o5 = names.index("P"), names.index("O5'")
        if p in links or o5 not in body.neighbors[p]:
            return wanted
        phosphate, stack = {o5}, [p]
        while stack:
            atom = stack.pop()
            if atom not in phosphate:
                phosphate.add(atom)
                stack.extend(body.neighbors[atom])
        phosphate.remove(o5)
        there = phosphate.intersection(known)
        choice = self.record.settle(
            residue,
            self._end_kind(residue, "start"),
            "P",
            "phosphate" if there else "hydroxyl",
            ("hydroxyl", "phosphate"),
            "as in the file",
        )
        if choice == "phosphate":
            return wanted
        for i in there:
            self.removed[self.layout.atom[base + i]] = True
        self.slot_xyz[base + np.array(sorted(phosphate))] = np.nan
        return [i for i in wanted if i not in phosphate]

    # ---------------------------------------------------------------------------- ends

    def _rejoin_neighbors(self) -> None:
        """Neighbours that were not bonded because an atom of the bond was missing."""
        built = set(self.new_slots)
        r = self.s.residues
        gap = np.isnan(self.top.breaks.distance) & (self.top.breaks.unobserved == 0)
        for before, after in zip(
            self.top.breaks.before[gap].tolist(), self.top.breaks.after[gap].tolist(), strict=True
        ):
            if self.dropped[before] or self.dropped[after] or r.chain[before] != r.chain[after]:
                continue
            for name_a, name_b in BACKBONE.items():
                a, b = self._slot(before, name_a), self._slot(after, name_b)
                if a is None or b is None or not built.intersection((a, b)):
                    continue
                if np.linalg.norm(self.slot_xyz[a] - self.slot_xyz[b]) <= MAX_REJOINED_BOND:
                    self.new_bonds.append((a, b))

    def _slot(self, residue, name) -> int | None:
        """The slot of a named atom, if the atom is there."""
        base, atoms, _, known = self._view(residue)
        found = np.flatnonzero(atoms.name == name)
        return base + int(found[0]) if len(found) and int(found[0]) in known else None

    def _fill_valences(self, residue) -> None:
        """Leaving atoms leave when a link is made; where there is none they are due."""
        base, atoms, body, known = self._view(residue)
        links = self._links_of(residue, base, known)
        wanted = []
        for i in sorted(known):
            free = [n for n in body.neighbors[i] if atoms.leaving[n] and n not in known]
            free = free[: max(len(free) - len(links.get(i, ())), 0)]
            if not free:
                continue
            name = str(atoms.name[i])
            if self.peptide[residue] and name == "C":
                wanted += free[:1] if self.ends.get((int(residue), "C")) != "cap" else []
            elif self.polymer[residue] and name == "P":
                wanted += free[:1]
            else:
                added = " ".join(atoms.name[free].tolist())
                choice = self.record.settle(
                    residue,
                    "valence",
                    name,
                    "complete",
                    ("complete", "hydrogen"),
                    f"nothing is linked to {name}, so it gets {added}",
                )
                wanted += free if choice == "complete" else []
        if wanted and not self._place(residue, wanted):
            self.untouched[residue] = True

    def _settle_end(self, residue, atom, side) -> str:
        kind = self._end_kind(residue, side)
        reason = (
            "end of the sequence" if kind == "terminus" else "the chain continues, not observed"
        )
        choice = self.record.settle(
            residue, kind, atom, self.default_end[kind], ("charged", "neutral", "cap"), reason
        )
        self.ends[int(residue), atom] = choice
        return choice

    def _finish_carboxyl_end(self, residue) -> None:
        carbon = self._slot(residue, "C") if self.peptide[residue] else None
        if carbon is None:
            return
        base, atoms, body, known = self._view(residue)
        i = carbon - base
        oxygen = [n for n in body.neighbors[i] if atoms.leaving[n]]
        if not oxygen or i in self._links_of(residue, base, known):
            return
        if self._settle_end(residue, "C", "end") == "cap":
            for n in set(oxygen).intersection(known):
                self.removed[self.layout.atom[base + n]] = True
                self.slot_xyz[base + n] = np.nan
            self._cap_carboxyl(residue)

    def _finish_amine_end(self, residue) -> None:
        nitrogen = self._slot(residue, "N") if self.peptide[residue] else None
        if nitrogen is None:
            return
        base, atoms, body, known = self._view(residue)
        i = nitrogen - base
        if i in self._links_of(residue, base, known) or not _is_free_amine(
            self.library, int(self.layout.component[residue]), i
        ):
            return
        if self._settle_end(residue, "N", "start") == "cap":
            self._cap_amine(residue, i, atoms, body, known)

    def _cap_amine(self, residue, i, atoms, body, known) -> None:
        """An acetyl group, ACE, in the place of the previous residue."""
        nitrogen = known[i]
        near = [known[n] for n in body.neighbors[i] if n in known]
        crowd = self._crowd(residue, known)
        if len(near) >= 2:  # proline
            away = -unit(near[0] - nitrogen) - unit(near[1] - nitrogen)
            carbon = [nitrogen + 1.34 * unit(away)]
            alpha = near[0]
        else:
            alpha = near[0]
            beyond = [n for n in body.neighbors[body.neighbors[i][0]] if n in known and n != i]
            names = [str(atoms.name[n]) for n in beyond]
            start = known[beyond[names.index("C") if "C" in names else 0]]
            torsions = np.array([-70.0, -100.0, -130.0, -160.0, 60.0, 180.0, 90.0, -40.0])
            carbon = list(place(start, alpha, nitrogen, 1.34, 121.7, torsions))
        poses = []
        for c in carbon:
            oxygen = place(alpha, nitrogen, c, 1.23, 123.0, 0.0)
            methyl = place(alpha, nitrogen, c, 1.50, 116.6, 180.0)
            poses.append(np.array([c, oxygen, methyl]))
        self._add_cap(residue, "ACE", ("C", "O", "CH3"), _least_crowded(poses, crowd), i, -1)

    def _cap_carboxyl(self, residue) -> None:
        """An N-methylamide group, NME, in the place of the next residue."""
        _, atoms, body, known = self._view(residue)
        i = int(np.flatnonzero(atoms.name == "C")[0])
        carbon = known[i]
        near = [n for n in body.neighbors[i] if n in known]
        oxygen = next(n for n in near if atoms.element[n] == "O")
        alpha = next((n for n in near if n != oxygen), oxygen)
        away = -unit(known[oxygen] - carbon) - unit(known[alpha] - carbon)
        nitrogen = carbon + 1.335 * unit(away)
        methyl = place(known[alpha], carbon, nitrogen, 1.45, 121.7, 180.0)
        self._add_cap(residue, "NME", ("N", "C"), np.array([nitrogen, methyl]), i, 1)

    def _crowd(self, residue, known) -> np.ndarray:
        return np.concatenate([self.surroundings.of(residue), np.array(list(known.values()))])

    def _add_cap(self, residue, component, names, xyz, linked, side) -> None:
        self.caps.append((residue, component, names, xyz, linked, side))
        self.surroundings.add(residue, xyz)

    # ------------------------------------------------------------------------- results

    def _partners(self, bonds: Bonds) -> dict[int, list[int]]:
        """The atoms of other residues bonded to each atom."""
        residue = self.s.atoms.residue
        dropped = getattr(self, "dropped", np.zeros(len(self.s.residues), bool))
        between = residue[bonds.a] != residue[bonds.b]
        between &= ~dropped[residue[bonds.a]] & ~dropped[residue[bonds.b]]
        partners: dict[int, list[int]] = {}
        for a, b in zip(bonds.a[between].tolist(), bonds.b[between].tolist(), strict=True):
            partners.setdefault(a, []).append(b)
            partners.setdefault(b, []).append(a)
        return partners

    def _assemble(self) -> Completed:
        s, layout, library = self.s, self.layout, self.library
        slots = np.array(self.new_slots, np.int64)
        slots = slots[~np.isnan(self.slot_xyz[slots, 0])]  # not dropped again
        definition = self.slot_definition[slots]
        row_of_slot = layout.atom.copy()
        row_of_slot[slots] = len(s) + np.arange(len(slots))
        row_of_slot[np.isnan(self.slot_xyz[:, 0])] = -1
        names, elements = library.atoms.name[definition], library.atoms.element[definition]
        parts = [(self.slot_residue[slots], names, elements, self.slot_xyz[slots])]
        bonds = [self._bonds_of_new(slots, row_of_slot)]
        pairs = row_of_slot[np.array(self.new_bonds, np.int64).reshape(-1, 2)]
        bonds.append(_bonds(pairs[:, 0], pairs[:, 1], "backbone"))

        n_atoms, n_residues = len(s) + len(slots), len(s.residues)
        added, after = [], []
        for residue, component, names, xyz, linked, side in self.caps:
            elements, inner = _part_of(library, component, names)
            rows = np.arange(n_atoms, n_atoms + len(names))
            cap = np.full(len(names), n_residues + len(added))
            parts.append((cap, np.array(names), elements, xyz))
            bonds.append(_bonds(rows[inner.a], rows[inner.b], "component", inner.order))
            carrier = row_of_slot[layout.base[residue] + linked]
            bonds.append(_bonds([carrier], rows[:1], "backbone"))
            added.append((component, residue, side))
            after.append(residue + side / 4)  # so that caps facing each other stay apart
            n_atoms += len(names)
        r = s.residues
        beside = np.array([residue for _, residue, _ in added], np.int64)
        step = np.array([side for _, _, side in added], np.int64)
        caps = Residues(
            name=np.array([c for c, _, _ in added], str),
            chain=r.chain[beside],
            seq_id=np.zeros(len(added), np.int64),  # not part of the sequence
            auth_seq_id=r.auth_seq_id[beside] + step,
            ins_code=self._free_codes(r.chain[beside], r.auth_seq_id[beside] + step),
        )
        residue, name, element, xyz = (np.concatenate(c) for c in zip(*parts, strict=True))
        new = Addition(residue, name, element, xyz, Bonds.concatenate(bonds), caps, np.array(after))
        edited, rows = edit(dataclasses.replace(self.top, components=library), ~self.removed, new)
        combined = np.r_[s.atoms.residue, new.residue]
        first = edited.structure.atom_offsets[:-1]
        origin = combined[rows][first]
        untouched = np.r_[self.untouched, np.zeros(len(added), bool)][origin]
        missing = edited.missing[untouched[edited.missing.residue]]
        return Completed(
            dataclasses.replace(edited, missing=missing),
            np.where(origin < n_residues, origin, -1),
            self.ends,
            untouched,
        )

    def _free_codes(self, chain, number) -> np.ndarray:
        """Insertion codes that make the numbers of caps unique in their chain."""
        r = self.s.residues
        used = set(zip(r.chain.tolist(), r.auth_seq_id.tolist(), r.ins_code.tolist(), strict=True))
        codes = []
        for spot in zip(chain.tolist(), number.tolist(), strict=True):
            code = next(c for c in ("", *string.ascii_uppercase) if (*spot, c) not in used)
            used.add((*spot, code))
            codes.append(code)
        return np.array(codes, "U4")

    def _bonds_of_new(self, slots, row_of_slot) -> Bonds:
        """Bonds inside the residues that got new atoms, with at least one new end."""
        layout, library = self.layout, self.library
        residues = np.unique(self.slot_residue[slots])
        component = layout.component[residues]
        counts = np.diff(library.bond_offsets)[component]
        bonds = library.bonds[ranges(library.bond_offsets[component], counts)]
        base = np.repeat(layout.base[residues], counts)
        a, b = row_of_slot[base + bonds.a], row_of_slot[base + bonds.b]
        new = (a >= 0) & (b >= 0) & ((a >= len(self.s)) | (b >= len(self.s)))
        kind = np.full(int(new.sum()), "component")
        return Bonds(a[new], b[new], bonds.order[new], bonds.aromatic[new], kind)


def _neighbor_of_leaving(library: ComponentLibrary) -> np.ndarray:
    """For each leaving heavy atom of a library the heavy atom it hangs on, as a position
    in its component; -1 for all other atoms."""
    atoms, bonds = library.atoms, library.bonds
    start = library.atom_offsets[bonds.component]
    heavy = ~np.isin(atoms.element, HYDROGENS)
    parent = np.full(len(atoms), -1)
    for here, there in ((bonds.a, bonds.b), (bonds.b, bonds.a)):
        at, other = start + here, start + there
        hangs = heavy[at] & heavy[other] & atoms.leaving[at] & ~atoms.leaving[other]
        parent[at[hangs]] = there[hangs]
    return parent


def _part_of(library: ComponentLibrary, component: str, names):
    """Elements of some atoms of a component, and the bonds among them as positions in
    `names`."""
    whole = library.take(library.find([component]))
    position = np.full(len(whole.atoms), -1)
    rows = [whole.atoms.name.tolist().index(name) for name in names]
    position[rows] = np.arange(len(names))
    a, b = position[whole.bonds.a], position[whole.bonds.b]
    inner = (a >= 0) & (b >= 0)
    return whole.atoms.element[rows], whole.bonds[inner].replace(a=a[inner], b=b[inner])


def _bonds(a, b, kind, order=None) -> Bonds:
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    order = np.ones(len(a), np.int8) if order is None else np.array(order, np.int8)
    return Bonds(a, b, order, np.zeros(len(a), bool), np.full(len(a), kind))


def _without_displaced(wanted, atoms, body, known, links) -> list[int]:
    """Leave out atoms whose place a link has taken although the definition does not mark
    them as leaving, such as the hydroxyl of a sugar that lost it in the linkage."""
    lost = set()
    for i, positions in links.items():
        near = [n for n in body.neighbors[i] if n not in known]
        leaving = [n for n in near if atoms.leaving[n]]
        ends = [n for n in near if n in wanted and len(body.neighbors[n]) == 1]
        ends.sort(key=lambda n: atoms.element[n] != "O")
        lost.update(ends[: max(len(positions) - len(leaving), 0)])
    return [i for i in wanted if i not in lost]


def _is_free_amine(library, component, atom) -> bool:
    """Whether an atom is a nitrogen with a hydrogen and only saturated carbon neighbours."""
    start = library.atom_offsets[component]
    bonds = library.bonds[slice(*library.bond_offsets[component : component + 2])]
    element = library.atoms.element[start : library.atom_offsets[component + 1]]
    at = (bonds.a == atom) | (bonds.b == atom)
    near = np.where(bonds.a[at] == atom, bonds.b[at], bonds.a[at])
    carbons = near[element[near] == "C"]
    multiple = (bonds.order > 1) | bonds.aromatic
    unsaturated = np.isin(carbons, np.r_[bonds.a[multiple], bonds.b[multiple]])
    return bool(
        element[atom] == "N"
        and np.isin(element[near], HYDROGENS).any()
        and np.isin(element[near], (*HYDROGENS, "C")).all()
        and not unsaturated.any()
        and not multiple[at].any()
    )


def _least_crowded(poses, crowd) -> np.ndarray:
    def cost(pose):
        # the first atom is bonded to the residue, so it is close to some of its atoms
        distance = np.linalg.norm(pose[1:, None] - crowd[None], axis=-1)
        near = np.sort(distance, axis=1)
        return np.sum(np.maximum(CONTACT - near, 0) ** 2)

    return min(poses, key=cost)
