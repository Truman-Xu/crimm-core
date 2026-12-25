"""Give every atom of a complete topology its template."""

import dataclasses

import numpy as np

from ..geometry import handedness
from ..layout import HYDROGENS
from ..topology import Topology
from .templates import Graph, Template, TemplateLibrary, isomorphisms

AMIDE = ("N", 2)  # the element and hydrogens of an amide cap, unlike those of a residue
MAX_MAPPINGS = 200  # ways to lay a template over a residue that are compared


@dataclasses.dataclass(frozen=True)
class Match:
    """A template laid over a residue."""

    template: Template
    atoms: tuple[int, ...]  # for each atom of the residue, the atom of the template
    mirrored: frozenset[str]  # stereocenters with the other hand, by their template names


@dataclasses.dataclass(frozen=True, eq=False)
class Assignment:
    matches: list[Match | None]  # by residue
    template_atom: np.ndarray  # by atom; -1 if there is no template


def assign_templates(top: Topology, library: TemplateLibrary) -> Assignment:
    view = _View(top)
    found: dict[tuple, Match | None] = {}
    matches, template_atom = [], np.full(len(top.structure), -1)
    offsets = top.structure.atom_offsets.tolist()
    for residue in range(len(top.structure.residues)):
        start, stop = offsets[residue], offsets[residue + 1]
        key = view.signature(start, stop)
        if key not in found:
            found[key] = _match(view.fragment(start, stop), library)
        match = found[key]
        matches.append(match)
        if match is not None:
            template_atom[start:stop] = match.atoms
    return Assignment(matches, template_atom)


class _View:
    """The bonds of a topology in the form that matching needs."""

    def __init__(self, top: Topology):
        s, bonds = top.structure, top.bonds
        n = len(s)
        heavy = ~np.isin(s.atoms.element, HYDROGENS)
        residue = s.atoms.residue
        self.name = s.atoms.name.tolist()
        self.element = np.where(s.atoms.element == "D", "H", s.atoms.element).tolist()
        start = np.r_[bonds.a, bonds.b]
        end = np.r_[bonds.b, bonds.a]
        inside = residue[start] == residue[end]
        # sorted by atom; neighbours in the same residue first
        order = np.lexsort((end, ~inside, start))
        start, end, inside = start[order], end[order], inside[order]
        self.offset = np.searchsorted(start, np.arange(n + 1)).tolist()
        self.end = end.tolist()
        self.inside = inside.tolist()
        self.hydrogens = np.bincount(start[~heavy[end]], minlength=n).tolist()
        self.is_heavy = heavy.tolist()

        # the sign of the volume of the first three heavy neighbours
        rows = np.flatnonzero(heavy[start] & heavy[end])
        first = np.searchsorted(start[rows], np.arange(n + 1))
        three = np.flatnonzero(np.diff(first) >= 3)
        xyz = s.xyz[0]
        i, j, k = (end[rows[first[three] + m]] for m in range(3))
        self.hand = np.zeros(n, np.int64)
        self.hand[three] = np.sign(handedness(xyz[three], xyz[i], xyz[j], xyz[k]))
        self.hand = self.hand.tolist()
        self.charge = s.atoms.charge.tolist()

    def signature(self, start, stop) -> tuple:
        """Equal for residues that get the same match."""
        lo, hi = self.offset[start], self.offset[stop]
        near = tuple(
            e - start if i else (self.element[e], self.hydrogens[e])
            for e, i in zip(self.end[lo:hi], self.inside[lo:hi], strict=True)
        )
        return (
            tuple(self.name[start:stop]),
            tuple(o - lo for o in self.offset[start:stop]),
            near,
            tuple(self.hand[start:stop]),
            self.charge[start] if stop == start + 1 else None,
        )

    def fragment(self, start, stop) -> "_Fragment":
        heavy = [a for a in range(start, stop) if self.is_heavy[a]]
        row = {a: i for i, a in enumerate(heavy)}
        near, partners, labels, own_h = [], [], [], {}
        for a in heavy:
            ends = range(self.offset[a], self.offset[a + 1])
            inner = [self.end[k] for k in ends if self.inside[k]]
            outer = [self.end[k] for k in ends if not self.inside[k]]
            near.append(tuple(sorted(row[e] for e in inner if e in row)))
            partners.append([(self.element[e], self.hydrogens[e]) for e in outer])
            own_h[row[a]] = [e - start for e in inner if e not in row]
            labels.append((self.element[a], len(own_h[row[a]]), len(outer)))
        # neighbours in the order in which `hand` was taken: inner ones first, then links
        around = [
            [
                row.get(e, -1)
                for e in self.end[self.offset[a] : self.offset[a + 1]]
                if self.is_heavy[e]
            ]
            for a in heavy
        ]
        return _Fragment(
            graph=Graph(tuple(labels), tuple(near)),
            names=self.name[start:stop],
            heavy=[a - start for a in heavy],
            hydrogens=own_h,
            partners=partners,
            hands=[(tuple(n[:3]), self.hand[a]) for a, n in zip(heavy, around, strict=True)],
            charge=self.charge[start],
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _Fragment:
    graph: Graph
    names: list[str]
    heavy: list[int]
    hydrogens: dict[int, list[int]]  # those on each heavy atom
    partners: list[list[tuple[str, int]]]  # (element, hydrogens) of the atoms linked to
    hands: list[tuple[tuple[int, ...], int]]
    charge: int


def _match(fragment: _Fragment, library: TemplateLibrary) -> Match | None:
    """The best template for a residue: right hand, right neighbours, fewest patches."""
    if not fragment.heavy:
        return None
    # a residue looks the same with an amide cap, but has other atom types
    amidated = any(AMIDE in partners for partners in fragment.partners)
    best, best_score = None, None
    for templates in library.candidates(fragment.graph):
        for template in templates:
            if len(fragment.names) == 1 and round(sum(template.charges)) != fragment.charge:
                continue  # an ion in another state
            if (fit := _lay_over(fragment, template)) is None:
                continue
            mirrored, neighbors, renamed, heavy = fit
            rank = library.rank[template.source]
            score = (len(mirrored), -neighbors, rank, -template.detail, renamed)
            if best is None or score < best_score:
                atoms = _with_hydrogens(fragment, template, heavy)
                best, best_score = Match(template, atoms, mirrored), score
        if best is not None and not best.mirrored and (not amidated or _expects_cap(best)):
            break  # more changes would not make it better
    return best


def _expects_cap(match: Match) -> bool:
    partners = (p for ps in match.template.links.values() for p in ps)
    return any(p.hydrogens is not None for p in partners)


def _lay_over(fragment, template):
    """(names of mirrored centers, neighbours known to be right, atoms with another name, mapping)
    of the best mapping; None if a neighbour is of the wrong kind."""
    index = {n: i for i, n in enumerate(template.heavy)}
    prefer = [index.get(fragment.names[a], -1) for a in fragment.heavy]
    centers = [i for i in range(len(prefer)) if fragment.graph.is_stereocenter(i)]
    best = None
    for n, mapping in enumerate(isomorphisms(fragment.graph, template.graph, prefer)):
        if n == MAX_MAPPINGS:
            break
        known = _known_neighbors(fragment, template, mapping)
        if known is None:
            continue
        mirrored = [i for i in centers if _is_mirrored(fragment, template, mapping, i)]
        renamed = sum(m != p for m, p in zip(mapping, prefer, strict=True))
        score = (len(mirrored), -known, renamed)
        if best is None or score < best[0]:
            best = (score, mapping, mirrored)
        if score[0] == 0 and renamed == 0:
            break
    if best is None:
        return None
    (_, known, renamed), mapping, mirrored = best
    names = frozenset(template.heavy[mapping[i]] for i in mirrored)
    return names, -known, renamed, mapping


def _known_neighbors(fragment, template, mapping) -> int | None:
    known = 0
    for i, partners in enumerate(fragment.partners):
        if not partners:
            continue
        expected = template.links[template.heavy[mapping[i]]]
        left = list(partners)
        for partner in sorted(expected, key=lambda p: p.element is None):
            if partner.element is None:
                continue
            fits = [
                p for p in left if p[0] == partner.element and partner.hydrogens in (None, p[1])
            ]
            if not fits:
                return None
            left.remove(fits[0])
            known += 1
    return known


def _is_mirrored(fragment, template, mapping, i) -> bool:
    if mapping[i] not in template.hands:
        return False
    (a, b, c), sign = template.hands[mapping[i]]
    around, hand = fragment.hands[i]
    if len(around) < 3 or hand == 0:
        return False
    there = [mapping[n] if n >= 0 else -1 for n in around]
    if set(there) != {a, b, c}:
        # of four heavy neighbours another three were taken: the hand is that of the fourth
        fourth = {a, b, c} - set(there)
        extra = [k for k, n in enumerate(there) if n not in (a, b, c)]
        if len(fourth) != 1 or len(extra) != 1:
            return False
        there[extra[0]] = fourth.pop()
        hand = -hand
    order = [(a, b, c).index(n) for n in there]
    parity = 1 if order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]) else -1
    return hand * parity != sign


def _with_hydrogens(fragment, template, mapping) -> tuple[int, ...]:
    """The mapping of all atoms. Hydrogens go to one of the same name if there is one."""
    index = {n: i for i, n in enumerate(template.atoms)}
    out = [-1] * len(fragment.names)
    for i, target in enumerate(mapping):
        name = template.heavy[target]
        out[fragment.heavy[i]] = index[name]
        free = list(template.hydrogens[name])
        rest = []
        for h in fragment.hydrogens[i]:
            if fragment.names[h] in free:
                free.remove(fragment.names[h])
                out[h] = index[fragment.names[h]]
            else:
                rest.append(h)
        for h, name in zip(rest, free, strict=True):
            out[h] = index[name]
    return tuple(out)
