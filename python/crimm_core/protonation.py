"""Second stage of preparation: how many hydrogens and what charge each atom has.

Counts start from the component definition, which describes one state of the free molecule,
less one for each link. Titratable groups are then found in the bond graph, so ligands and
modified residues are treated like the standard ones, and set for the pH.
"""

import dataclasses

import numpy as np

from ._native import neighbors
from .decisions import Recorder
from .elements import METALS, WEAKLY_BINDING
from .layout import HYDROGENS, Layout
from .topology import Bonds, Topology

# Typical pKa values in proteins. A calculated value for a residue can be given instead.
PKA = {
    "carboxylic acid": 4.0,
    "sulfonic acid": -1.0,
    "sulfinic acid": 2.0,
    "thiol": 8.5,
    "selenol": 5.2,
    "phenol": 10.0,
    "amine": 10.0,
    "amine end": 8.0,
    "amidine": 12.0,
    "imidazole": 6.5,
}
PKA_PHOSPHATE = (2.0, 6.5, 12.3)  # first, second and third proton
SECOND_AMINE_SHIFT = 5.0  # a charged amine two bonds away makes the next one less basic
COORDINATION = 2.8  # Angstrom from a metal to a donor atom
HYDROGEN_BOND = 3.5  # Angstrom between heavy atoms


@dataclasses.dataclass(frozen=True, eq=False)
class Protonation:
    hydrogens: np.ndarray  # on each atom of the topology; 0 for hydrogens themselves
    charge: np.ndarray
    bonds: Bonds  # as before, but for the double bonds of titrated groups


def protonate(top: Topology, origin, ends, untouched, ph, pka, record: Recorder) -> Protonation:
    return _Protonation(top, origin, ends, untouched, ph, pka, record).run()


class _Protonation:
    def __init__(self, top, origin, ends, untouched, ph, pka, record):
        self.top, self.s = top, top.structure
        self.origin, self.ends, self.untouched = origin, ends, untouched
        self.ph, self.pka, self.record = ph, pka, record
        atoms = self.s.atoms
        self.element = atoms.element.tolist()
        self.name = atoms.name.tolist()
        self.residue = atoms.residue.tolist()
        self.heavy = ~np.isin(atoms.element, HYDROGENS)
        self.order = np.where(top.bonds.aromatic & (top.bonds.order == 0), 1, top.bonds.order)
        self.order = np.maximum(self.order, 1).astype(np.int64)
        self.hydrogens, self.charge = self._as_defined()
        self.near = self._neighbors()
        self.present = self._deposited_hydrogens()
        self.metal_bound = self._bound_to(METALS)
        self.metal_acidic = self._bound_to(METALS - WEAKLY_BINDING)
        multiple = top.bonds.aromatic | (self.order > 1)
        self.unsaturated = np.zeros(len(atoms), bool)
        self.unsaturated[top.bonds.a[multiple]] = self.unsaturated[top.bonds.b[multiple]] = True

    # -------------------------------------------------------------------- starting point

    def _as_defined(self) -> tuple[np.ndarray, np.ndarray]:
        """Hydrogens and charges by the definitions, with links and absent atoms counted."""
        s, bonds = self.s, self.top.bonds
        layout = Layout(s, self.top.components)
        library = layout.library
        start = library.atom_offsets[library.bonds.component]
        a, b = start + library.bonds.a, start + library.bonds.b
        is_h = np.isin(library.atoms.element, HYDROGENS)
        count = np.zeros(len(is_h), np.int64)
        np.add.at(count, a, is_h[b])
        np.add.at(count, b, is_h[a])

        known = layout.component >= 0
        first = np.where(known, library.atom_offsets[layout.component], 0)
        slot_residue = np.repeat(np.arange(len(layout.count)), layout.count)
        slot = np.flatnonzero(layout.atom >= 0)
        definition = first[slot_residue[slot]] + slot - layout.base[slot_residue[slot]]
        row = layout.atom[slot]
        hydrogens, charge = np.zeros(len(s), np.int64), np.zeros(len(s), np.int64)
        hydrogens[row], charge[row] = count[definition], library.atoms.charge[definition]

        # bonds of the definition to heavy atoms that are not there
        total = np.zeros(len(is_h), np.int64)
        order = np.maximum(library.bonds.order, 1)
        np.add.at(total, a, np.where(is_h[b], 0, order))
        np.add.at(total, b, np.where(is_h[a], 0, order))
        hydrogens[row] += total[definition]
        heavy = self.heavy[bonds.a] & self.heavy[bonds.b]
        for end in (bonds.a, bonds.b):
            np.subtract.at(hydrogens, end[heavy], self.order[heavy])
        # some definitions, such as the amide cap NH2, leave a valence open for the link,
        # which then takes the place of no hydrogen
        element, uncharged = library.atoms.element, library.atoms.charge == 0
        valence = np.select([element == "C", element == "N", element == "O"], [4, 3, 2], 0)
        is_open = np.where(uncharged, np.maximum(valence - total - count, 0), 0)[definition]
        linked = hydrogens[row] < count[definition]
        filled = np.minimum(hydrogens[row] + is_open, count[definition])
        hydrogens[row] = np.where(linked, filled, hydrogens[row])
        hydrogens[~self.heavy | self.untouched[s.atoms.residue]] = 0
        return np.maximum(hydrogens, 0), charge

    def _neighbors(self) -> list[list[tuple[int, int]]]:
        """(heavy neighbour, bond) of every heavy atom."""
        near: list[list[tuple[int, int]]] = [[] for _ in self.element]
        bonds = self.top.bonds
        rows = np.flatnonzero(self.heavy[bonds.a] & self.heavy[bonds.b])
        for a, b, i in zip(
            bonds.a[rows].tolist(), bonds.b[rows].tolist(), rows.tolist(), strict=True
        ):
            near[a].append((b, i))
            near[b].append((a, i))
        return near

    def _deposited_hydrogens(self) -> dict[int, int]:
        """Hydrogens in the file on each heavy atom, for residues that have all those bound
        to carbon. Such a residue was modelled with hydrogens, so they tell its state."""
        bonds, n = self.top.bonds, len(self.element)
        count = np.zeros(n, np.int64)
        for end, other in ((bonds.a, bonds.b), (bonds.b, bonds.a)):
            np.add.at(count, end, ~self.heavy[other] & self.heavy[end])
        residue = self.s.atoms.residue
        carbon = (self.s.atoms.element == "C") & (self.hydrogens > 0)
        n_residues = len(self.s.residues)
        wanted = np.bincount(residue[carbon], minlength=n_residues)
        complete = np.bincount(residue[carbon & (count == self.hydrogens)], minlength=n_residues)
        modelled = (wanted > 0) & (complete == wanted)
        rows = np.flatnonzero(self.heavy & modelled[residue])
        return dict(zip(rows.tolist(), count[rows].tolist(), strict=True))

    def _bound_to(self, elements: frozenset[str]) -> set[int]:
        """Atoms bonded or close to a metal of these elements."""
        is_metal = np.isin(self.s.atoms.element, list(elements))
        contacts = self.top.contacts
        bound = set(contacts[is_metal[contacts].any(axis=1)].ravel().tolist())
        metals = np.flatnonzero(is_metal)
        donors = np.flatnonzero(np.isin(self.s.atoms.element, ("N", "O", "S", "Se")))
        if len(metals):
            xyz = self.s.xyz[0]
            bound.update(donors[neighbors(xyz[metals], xyz[donors], COORDINATION)[:, 1]].tolist())
        return bound

    # ------------------------------------------------------------------------- the groups

    def run(self) -> Protonation:
        water = np.isin(self.s.residues.name, ("HOH", "DOD", "WAT"))[self.s.atoms.residue]
        polar = np.isin(self.s.atoms.element, ("N", "O", "S", "Se"))
        self._charge_metals()
        found = (self.hydrogens > 0) | (self.charge > 0) | (self.s.atoms.element == "N")
        amide = self._bonded_to_carbonyl()
        for atom in np.flatnonzero(amide & (self.charge == 1)).tolist():
            # an amine that was charged in the definition became an amide
            self.charge[atom] = 0
            self.hydrogens[atom] = max(self.hydrogens[atom] - 1, 0)
        rows = np.flatnonzero(
            polar & found & ~water & ~amide & ~self.untouched[self.s.atoms.residue]
        )
        self.charged_amines: set[int] = set()
        for atom in rows.tolist():
            if self.element[atom] == "O":
                self._acid(atom)
            elif self.element[atom] == "N":
                self._base(atom)
            else:
                self._thiol(atom)
        return Protonation(
            self.hydrogens, self.charge, self.top.bonds.replace(order=self.order.astype(np.int8))
        )

    def _charge_metals(self) -> None:
        """Give a metal without a charge in its definition, such as the iron of heme, the
        one that balances the anionic atoms it is bonded to."""
        for atom in np.flatnonzero(np.isin(self.s.atoms.element, list(METALS))).tolist():
            if self.charge[atom] == 0:
                near = [n for n, _ in self.near[atom] if self.residue[n] == self.residue[atom]]
                self.charge[atom] = -sum(min(int(self.charge[n]), 0) for n in near)

    def _bonded_to_carbonyl(self) -> np.ndarray:
        """Nitrogens next to a carbon that has a double bond to oxygen or sulfur."""
        bonds, element = self.top.bonds, self.s.atoms.element
        carbonyl = np.zeros(len(element), bool)
        for c, o in ((bonds.a, bonds.b), (bonds.b, bonds.a)):
            double = (self.order == 2) & (element[c] == "C") & np.isin(element[o], ("O", "S"))
            carbonyl[c[double]] = True
        out = np.zeros(len(element), bool)
        for n, c in ((bonds.a, bonds.b), (bonds.b, bonds.a)):
            out[n[(element[n] == "N") & carbonyl[c]]] = True
        return out

    IN_FILE = "by the hydrogens in the file"

    def _settle(self, atom, group, pka, states, now=None, because=IN_FILE) -> str:
        """Choose "protonated" or "deprotonated" for a group and record it."""
        residue = int(self.origin[self.residue[atom]])
        if residue < 0:
            return "protonated" if self.ph < pka else "deprotonated"
        pka = self.pka.get(residue, pka) if not group.endswith("end") else pka
        choice = "protonated" if self.ph < pka else "deprotonated"
        reason = f"{group}, pKa {pka:g} at pH {self.ph:g}"
        if now is not None:
            choice, reason = now, f"{group}, {because}"
        return self.record.settle(residue, "protonation", self.name[atom], choice, states, reason)

    BOTH = ("protonated", "deprotonated")

    def _acid(self, atom) -> None:
        if len(self.near[atom]) != 1 or self.charge[atom] != 0 or self.hydrogens[atom] == 0:
            return
        center = self.near[atom][0][0]
        element = self.element[center]
        double = [n for n, i in self.near[center] if self.order[i] == 2 and self.element[n] in "OS"]
        if element == "C" and double:
            end = self.ends.get((int(self.origin[self.residue[atom]]), self.name[center]))
            if end is not None:  # settled with the terminus
                if end == "charged":
                    self._remove_proton(atom)
                return
            group, pka = "carboxylic acid", PKA["carboxylic acid"]
        elif element == "S" and double:
            group = "sulfonic acid" if len(double) > 1 else "sulfinic acid"
            pka = PKA[group]
        elif element == "P" and double:
            lost = sum(self.element[n] in "OS" and self.charge[n] < 0 for n, _ in self.near[center])
            group, pka = "phosphate", PKA_PHOSPHATE[min(lost, 2)]
            esters = sum(len(self.near[n]) > 1 for n, _ in self.near[center])
            if esters >= 2:  # the backbone of a nucleic acid; always charged, so no choice
                self._remove_proton(atom)
                return
        elif element == "C" and self._in_aromatic_ring(center):
            group, pka = "phenol", PKA["phenol"]
        else:
            return
        # A proton in the file counts, on this oxygen or on its equivalent. The lack of one
        # does not: refinement programs leave out hydrogens that cannot be located.
        now, because = None, self.IN_FILE
        if any(self.present.get(n) for n in (atom, *double)):
            now = "protonated"
        elif atom in self.metal_acidic and group == "phenol":
            now, because = "deprotonated", "binds a metal"
        if self._settle(atom, group, pka, self.BOTH, now, because) == "deprotonated":
            self._remove_proton(atom)

    def _thiol(self, atom) -> None:
        if len(self.near[atom]) != 1 or self.hydrogens[atom] != 1 or self.charge[atom] != 0:
            return
        if self.element[self.near[atom][0][0]] == "P":
            self._remove_proton(atom)
            return
        group = "thiol" if self.element[atom] == "S" else "selenol"
        if atom in self.metal_acidic:
            residue = int(self.origin[self.residue[atom]])
            choice = self.record.settle(
                residue, "protonation", self.name[atom], "deprotonated", self.BOTH, "binds a metal"
            )
        else:
            now = None
            if self.present.get(atom):
                now = "protonated"
            choice = self._settle(atom, group, PKA[group], self.BOTH, now)
        if choice == "deprotonated":
            self._remove_proton(atom)

    def _base(self, atom) -> None:
        ring = self._imidazole(atom)
        if ring:
            if atom == min(ring):
                self._settle_imidazole(*ring)
            return
        if self.unsaturated[atom]:
            self._amidine(atom)
            return
        near = [n for n, _ in self.near[atom]]
        total = len(near) + int(self.hydrogens[atom]) - int(self.charge[atom])
        if (
            not near
            or total != 3
            or any(self.element[n] != "C" or self.unsaturated[n] for n in near)
        ):
            return
        end = self.ends.get((int(self.origin[self.residue[atom]]), self.name[atom]))
        if end is not None:
            choice = "protonated" if end == "charged" else "deprotonated"
        elif atom in self.metal_bound:
            residue = int(self.origin[self.residue[atom]])
            choice = self.record.settle(
                residue, "protonation", self.name[atom], "deprotonated", self.BOTH, "binds a metal"
            )
        else:
            beyond = {m for n in near for k, _ in self.near[n] for m, _ in self.near[k]}
            beyond |= {k for n in near for k, _ in self.near[n]}
            close = bool(self.charged_amines & (beyond - {atom}))
            pka = PKA["amine"] - (SECOND_AMINE_SHIFT if close else 0)
            now = None
            if atom in self.present:
                now = "protonated" if self.present[atom] + len(near) == 4 else "deprotonated"
            choice = self._settle(atom, "amine", pka, self.BOTH, now)
        if choice == "protonated":
            self.charged_amines.add(atom)
        charged = choice == "protonated"
        self._set(atom, 3 + charged - len(near), charged)

    def _amidine(self, atom) -> None:
        """The =N- of an amidine or guanidine, which takes up a proton."""
        double = [(n, i) for n, i in self.near[atom] if self.order[i] == 2]
        if len(double) != 1 or self.charge[atom] != 0 or self.element[double[0][0]] != "C":
            return
        carbon = double[0][0]
        others = [n for n, _ in self.near[carbon] if n != atom]
        if self._in_aromatic_ring(carbon) or sum(self.element[n] == "N" for n in others) == 0:
            return
        if self._in_aromatic_ring(atom) or any(
            self.element[n] != "C" or (self.unsaturated[n] and n != carbon)
            for n, _ in self.near[atom]
        ):
            return
        if any(self.charge[n] > 0 for n in others) or any(self.element[n] in "OS" for n in others):
            return
        if atom in self.metal_bound:
            return
        if self._settle(atom, "amidine", PKA["amidine"], self.BOTH) == "protonated":
            self._set(atom, self.hydrogens[atom] + 1, True)

    # ------------------------------------------------------------------------- imidazole

    def _imidazole(self, atom) -> tuple[int, int] | None:
        """Both nitrogens of an imidazole ring that is not fused to another ring and has a
        proton to give or take; None if the atom is not in one."""
        for ring in self._rings_of_five(atom):
            nitrogen = sorted(n for n in ring if self.element[n] == "N")
            carbons = [n for n in ring if self.element[n] == "C"]
            if len(nitrogen) != 2 or len(carbons) != 3:
                continue
            if nitrogen[1] in {n for n, _ in self.near[nitrogen[0]]}:
                continue  # pyrazole
            if not all(self.unsaturated[n] for n in carbons):
                continue
            fused = any(
                self._in_ring_without(n, ring) for n in ring for _ in [0] if len(self.near[n]) > 2
            )
            if fused or all(len(self.near[n]) > 2 for n in nitrogen):
                continue
            return nitrogen[0], nitrogen[1]
        return None

    def _rings_of_five(self, atom) -> list[tuple[int, ...]]:
        rings, stack = [], [(atom,)]
        while stack:
            path = stack.pop()
            for n, _ in self.near[path[-1]]:
                if len(path) == 5 and n == atom:
                    rings.append(path)
                elif len(path) < 5 and n not in path and self.residue[n] == self.residue[atom]:
                    stack.append((*path, n))
        return rings

    def _in_ring_without(self, atom, ring) -> bool:
        """Whether a bond leaving the ring at this atom comes back to it within 6 bonds."""
        out = [n for n, _ in self.near[atom] if n not in ring]
        seen, layer = set(out), out
        for _ in range(5):
            layer = [m for n in layer for m, _ in self.near[n] if m not in seen and m != atom]
            if set(layer) & set(ring):
                return True
            seen.update(layer)
        return False

    def _settle_imidazole(self, first, second) -> None:
        pair = (first, second)
        names = [self.name[a] for a in pair]
        linked = [len(self.near[a]) > 2 for a in pair]
        residue = int(self.origin[self.residue[first]])
        bound = [a in self.metal_bound for a in pair]
        pka = self.pka.get(residue, PKA["imidazole"])
        options = (*names, "both") if not any(linked) else (names[linked.index(False)], "none")
        if any(linked):  # one nitrogen carries a substituent, so only the other titrates
            free = names[linked.index(False)]
            choice = free if self.ph < pka and not any(bound) else "none"
            reason = f"substituted imidazole, pKa {pka:g} at pH {self.ph:g}"
        elif any(bound):
            choice = names[bound.index(False)] if not all(bound) else names[1]
            binding = " and ".join(n for n, b in zip(names, bound, strict=True) if b)
            reason = f"{binding} binds a metal"
        elif first in self.present and any(self.present[a] for a in pair):
            there = [n for n, a in zip(names, pair, strict=True) if self.present[a]]
            choice = "both" if len(there) == 2 else there[0]
            reason = "imidazole, by the hydrogens in the file"
        elif self.ph < pka:
            choice, reason = "both", f"imidazole, pKa {pka:g} at pH {self.ph:g}"
        else:
            scores = [self._wish_for_proton(a) for a in pair]
            choice = names[0] if scores[0] > scores[1] + 0.05 else names[1]
            reason = f"imidazole, pKa {pka:g} at pH {self.ph:g}; " + (
                "by its hydrogen bonds" if abs(scores[0] - scores[1]) > 0.05 else "no preference"
            )
        choice = self.record.settle(
            residue, "protonation", "/".join(names), choice, options, reason
        )
        with_proton = {"both": pair, "none": ()}.get(choice)
        if with_proton is None:
            with_proton = (pair[names.index(choice)],)
        self._write_imidazole(pair, with_proton, linked)

    def _write_imidazole(self, pair, protonated, linked) -> None:
        """Hydrogens, charge and double bonds: the carbon between the two nitrogens is
        doubly bonded to the one without a third substituent."""
        middle = ({n for n, _ in self.near[pair[0]]} & {n for n, _ in self.near[pair[1]]}).pop()
        full = [a in protonated or is_linked for a, is_linked in zip(pair, linked, strict=True)]
        double = pair[0] if not full[0] else pair[1]
        for atom, is_linked in zip(pair, linked, strict=True):
            self.hydrogens[atom] = atom in protonated and not is_linked
            self.charge[atom] = int(all(full) and atom == double)
            for n, i in self.near[atom]:
                if n == middle:
                    self.order[i] = 2 if atom == double else 1

    def _wish_for_proton(self, atom) -> float:
        """Positive if the surroundings accept a hydrogen bond from here, negative if they
        give one."""
        xyz = self.s.xyz[0]
        near = neighbors(xyz[atom][None], xyz, HYDROGEN_BOND)[:, 1].tolist()
        score = 0.0
        for n in near:
            if self.residue[n] == self.residue[atom] or self.element[n] not in ("O", "N"):
                continue
            weight = HYDROGEN_BOND + 0.1 - float(np.linalg.norm(xyz[n] - xyz[atom]))
            if self.element[n] == "O":
                accepts = self.unsaturated[self.near[n][0][0]] if self.near[n] else None
                score += weight if accepts and len(self.near[n]) == 1 else 0.0
            elif self.hydrogens[n] > 0:
                score -= weight
        return score

    # --------------------------------------------------------------------------- helpers

    def _in_aromatic_ring(self, atom) -> bool:
        return any(self.top.bonds.aromatic[i] for _, i in self.near[atom])

    def _remove_proton(self, atom) -> None:
        self._set(atom, self.hydrogens[atom] - 1, False)
        self.charge[atom] = -1

    def _set(self, atom, hydrogens, charged) -> None:
        self.hydrogens[atom], self.charge[atom] = hydrogens, int(charged)
