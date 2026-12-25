"""Force-field templates: residues as graphs, whatever they are called.

A template is a residue of the topology files, alone or changed by patches. Patches between
two residues are cut in halves, so each residue of a disulfide or a glycan is matched by
itself. Atoms that a terminal patch adds are also a template of their own, because here a
cap is a residue. Nothing refers to names of residues or patches except a short list of
patches that are left out.
"""

import collections
import dataclasses
import functools
from collections.abc import Iterator

from .charmm_files import CharmmFiles, Definition

# Patches that repeat another one for the convenience of a script, or that serve to delete.
IGNORED_PATCHES = frozenset(
    "ACED ACPD DEOS DEOR DELB CY35 LKNA LIG1 LINK CSN ZN_C ZNHD ZNHE".split()  # noqa: SIM905
)
IGNORED_RESIDUES = frozenset(["TP3M"])  # a second water with the graph of TIP3
# The files whose patches apply to the residues of a file.
FAMILIES = {
    "prot": ("prot", "prot_modify_res", "prot_na_combined", "carb_glycopeptide"),
    "prot_modify_res": ("prot", "carb_glycopeptide"),
    "na": ("na", "na_rna_modified"),
    "na_rna_modified": ("na", "na_rna_modified"),
    "carb": ("carb", "carb_glycopeptide"),
}
MAX_CHANGES = 5  # patches and halves of patches on one residue
MOST_CHANGED_ATOMS = 12  # heavy atoms in which a residue and a template may differ
FLAT = 5.0  # degrees; a center this close to planar has no handedness

ELEMENT_MASSES = {
    1.008: "H", 4.0026: "He", 6.941: "Li", 10.811: "B", 12.011: "C", 14.007: "N",
    15.9994: "O", 18.998: "F", 20.1797: "Ne", 22.98977: "Na", 24.305: "Mg", 26.98: "Al",
    28.0855: "Si", 30.974: "P", 32.06: "S", 35.45: "Cl", 39.0983: "K", 40.08: "Ca",
    55.847: "Fe", 58.69: "Ni", 63.546: "Cu", 65.37: "Zn", 78.96: "Se", 79.904: "Br",
    85.4678: "Rb", 112.411: "Cd", 126.9045: "I", 132.90545: "Cs", 137.327: "Ba",
}  # fmt: skip


def element_of(mass: float) -> str:
    """The element of a mass; "" for a site without mass."""
    if mass < 0.5:
        return ""
    return ELEMENT_MASSES[min(ELEMENT_MASSES, key=lambda known: abs(known - mass))]


@dataclasses.dataclass(frozen=True)
class Partner:
    """What a residue is linked to: the name used for it in the files, and what is known of
    it. `element` is None where any neighbour in the chain will do. Names of atoms on the
    `side` of the link start with that sign: "+" is the next residue, "-" the previous one,
    "~" any other."""

    name: str
    side: str
    element: str | None = None
    hydrogens: int | None = None


@dataclasses.dataclass(eq=False)
class Draft:
    """A residue in the making. Names of atoms in other residues start with the side they
    are on, see `Partner`."""

    name: str
    source: str
    atoms: dict[str, tuple[str, float]]
    bonds: list[tuple[str, str]]
    links: dict[str, tuple[Partner, ...]]
    impropers: list[tuple[str, ...]]
    cmaps: list[tuple[str, ...]]
    centers: list[tuple[str, str, str, str, float]]
    groups: list[list[str]]
    patches: tuple[str, ...] = ()
    detail: int = 0


@dataclasses.dataclass(eq=False)
class Change:
    """A patch, or the half of a patch that concerns one of two residues."""

    name: str
    source: str
    atoms: dict[str, tuple[str, float]]
    deleted: frozenset[str]
    bonds: list[tuple[str, str]]
    links: dict[str, tuple[Partner, ...]]
    impropers: list[tuple[str, ...]]
    cmaps: list[tuple[str, ...]]
    centers: list[tuple[str, str, str, str, float]]
    groups: list[list[str]]

    @functools.cached_property
    def is_cap(self) -> bool:
        """Whether this is what a cap changes in the residue it is bonded to."""
        return any(p.hydrogens is not None for partners in self.links.values() for p in partners)

    @functools.cached_property
    def touched(self) -> frozenset[str]:
        return self.deleted | self.atoms.keys()

    @functools.cached_property
    def content(self) -> tuple:
        """The same for patches that do the same to this residue."""
        links = sorted((a, p.element, p.hydrogens) for a, ps in self.links.items() for p in ps)
        return tuple(sorted(self.atoms.items())), self.deleted, tuple(links)


@dataclasses.dataclass(frozen=True)
class Graph:
    """The heavy atoms of a residue. `labels` are (element, hydrogens, links)."""

    labels: tuple[tuple[str, int, int], ...]
    near: tuple[tuple[int, ...], ...]

    @functools.cached_property
    def colors(self) -> tuple[int, ...]:
        """A number for each atom, equal for atoms that look alike from everywhere."""
        colors = [hash(label) for label in self.labels]
        distinct = len(set(colors))
        while True:
            colors = [
                hash((c, tuple(sorted(colors[n] for n in near))))
                for c, near in zip(colors, self.near, strict=True)
            ]
            if len(set(colors)) == distinct:
                return tuple(colors)
            distinct = len(set(colors))

    @functools.cached_property
    def key(self) -> tuple[int, ...]:
        return tuple(sorted(self.colors))

    def is_stereocenter(self, atom: int) -> bool:
        _, hydrogens, links = self.labels[atom]
        around = [self.colors[n] for n in self.near[atom]]
        return (
            hydrogens <= 1
            and links <= 1
            and len(around) + hydrogens + links == 4
            and len(set(around)) == len(around)
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Template:
    """A residue of the force field, ready to be matched."""

    name: str  # with the names of patches, e.g. "CYS+DISU"
    source: str
    n_changes: int
    detail: int  # how many atoms the changes describe
    atoms: tuple[str, ...]
    types: tuple[str, ...]
    charges: tuple[float, ...]
    bonds: tuple[tuple[str, str], ...]
    links: dict[str, tuple[Partner, ...]]
    impropers: tuple[tuple[str, ...], ...]
    cmaps: tuple[tuple[str, ...], ...]
    groups: tuple[tuple[str, ...], ...]
    heavy: tuple[str, ...]  # the atoms of `graph`
    hydrogens: dict[str, tuple[str, ...]]  # those on each heavy atom
    graph: Graph
    hands: dict[int, tuple[tuple[int, int, int], int]]
    # ^ for a center, three neighbours (-1: the link) and the sign of their volume


# ------------------------------------------------------------------------------ definitions


class TemplateLibrary:
    """All templates of a set of files. Patched ones are made when they are looked for."""

    def __init__(self, files: CharmmFiles):
        self.elements = {t: element_of(m) for t, m in files.masses.items()}
        usable = [d for d in files.definitions if not d.has_lone_pairs and self._is_complete(d)]
        order = {d.source: i for i, d in reversed(list(enumerate(files.definitions)))}
        self.rank = {source: i for i, source in enumerate(sorted(order, key=order.__getitem__))}
        residues = [d for d in usable if not d.is_patch and d.name not in IGNORED_RESIDUES]
        self.changes: dict[str, list[Change]] = collections.defaultdict(list)
        self.drafts = [_residue(d) for d in residues]
        for patch in usable:
            if patch.is_patch and patch.name not in IGNORED_PATCHES:
                changes, caps = self._read_patch(patch)
                self.changes[_family(patch.source)] += changes
                self.drafts += caps
        self._compositions = [self._composition(d.atoms, d.links) for d in self.drafts]
        self._fitting: dict[int, list[tuple[Change, collections.Counter]]] = {}
        self._templates: dict[tuple, Template | None] = {}

    def _is_complete(self, definition: Definition) -> bool:
        return all(self.elements.get(t) for t, _ in definition.atoms.values())

    def _element(self, atom: tuple[str, float]) -> str:
        return self.elements[atom[0]]

    def _composition(self, atoms, links) -> collections.Counter:
        """Atoms by element, and the number of links under "~"."""
        found = collections.Counter(map(self._element, atoms.values()))
        found["~"] = sum(map(len, links.values()))
        return found

    # ----------------------------------------------------------------------- patches

    def _read_patch(self, patch: Definition) -> tuple[list[Change], list[Draft]]:
        names = {*patch.atoms, *patch.deleted, *(n for b in patch.bonds for n in b)}
        if any(n[0] in "+-" for n in names):
            return [], []
        if names and all(n[0] in "12" and len(n) > 1 for n in names):
            return [self._half(patch, side) for side in "12"], []
        deleted = patch.deleted
        if not any(n in patch.atoms for n in deleted) and all(n[0] == "1" for n in deleted):
            deleted = [n[1:] for n in deleted]  # "1HG1": written for a patch statement
        change = Change(
            patch.name,
            patch.source,
            dict(patch.atoms),
            frozenset(deleted),
            list(patch.bonds),
            {},
            list(patch.impropers),
            list(patch.cmaps),
            list(patch.centers),
            patch.groups,
        )
        cap, rest = self._cut_cap(change)
        changes = [change] if rest is None else [change, rest]
        return changes, [cap] if cap else []

    def _half(self, patch: Definition, side: str) -> Change:
        def own(name):
            return name[1:] if name[0] == side else "~" + name[1:]

        def concerns(names, center=0):
            return names[center][0] == side

        links: dict[str, tuple[Partner, ...]] = {}
        for a, b in patch.bonds:
            if a[0] != b[0]:
                here, there = (a, b) if a[0] == side else (b, a)
                element = self._element(patch.atoms[there]) if there in patch.atoms else None
                links[here[1:]] = (*links.get(here[1:], ()), Partner(there[1:], "~", element))
        return Change(
            patch.name,
            patch.source,
            {n[1:]: atom for n, atom in patch.atoms.items() if n[0] == side},
            frozenset(n[1:] for n in patch.deleted if n[0] == side),
            [(a[1:], b[1:]) for a, b in patch.bonds if a[0] == b[0] == side],
            links,
            [tuple(map(own, names)) for names in patch.impropers if concerns(names)],
            [tuple(map(own, names)) for names in patch.cmaps if concerns(names, 1)],
            [
                (own(i), own(j), own(k), own(m), x)
                for i, j, k, m, x in patch.centers
                if k[0] == side
            ],
            [[n[1:] for n in group if n[0] == side] for group in patch.groups],
        )

    def _cut_cap(self, change: Change) -> tuple[Draft | None, Change | None]:
        """Split a patch that adds a group with heavy atoms, such as an acetyl, into that
        group and what is left of the patch for the residue itself."""
        ends = [(a, b) for a, b in change.bonds if (a in change.atoms) or (b in change.atoms)]
        inside: dict[str, set[str]] = collections.defaultdict(set)
        for a, b in ends:
            inside[a].add(b)
            inside[b].add(a)
        for a, b in ends:
            for first, anchor in ((a, b), (b, a)):
                if not self._could_be_cap(change, first, anchor):
                    continue
                group = _reachable(inside, first, without=anchor)
                if anchor in group or not group <= change.atoms.keys():
                    continue
                return self._cap_and_rest(change, group, first, anchor)
        return None, None

    CAP_ANCHORS = ("N", "C")

    def _could_be_cap(self, change, first, anchor) -> bool:
        return (
            anchor in self.CAP_ANCHORS
            and first in change.atoms
            and first not in ("CA", "C", "O", "N")
            and self._element(change.atoms[first]) in ("C", "N")
        )

    def _cap_and_rest(self, change, group, first, anchor):
        def out(name):
            return name if name in group else "~" + name.lstrip("+-")

        partner = Partner(anchor, "~", anchor)  # both anchors are named for their element
        cap = Draft(
            change.name,
            change.source,
            {n: atom for n, atom in change.atoms.items() if n in group},
            [(a, b) for a, b in change.bonds if a in group and b in group],
            {first: (partner,)},
            [tuple(map(out, names)) for names in change.impropers if names[0] in group],
            [],
            [],
            [[n for n in g if n in group] for g in change.groups],
        )
        kept = {n: atom for n, atom in change.atoms.items() if n not in group}
        if not kept:
            return cap, None

        def seen_from_residue(name):
            return "~" + name if name in group else name

        hydrogens = sum(
            1
            for a, b in change.bonds
            for h, x in ((a, b), (b, a))
            if x == first and h in group and self._element(change.atoms[h]) == "H"
        )
        link = Partner(first, "~", self._element(change.atoms[first]), hydrogens)
        rest = Change(
            change.name,
            change.source,
            kept,
            change.deleted,
            [(a, b) for a, b in change.bonds if a not in group and b not in group],
            {anchor: (link,)},
            [tuple(map(seen_from_residue, n)) for n in change.impropers if n[0] not in group],
            [tuple(map(seen_from_residue, n)) for n in change.cmaps],
            [],
            [[n for n in g if n not in group] for g in change.groups],
        )
        return cap, rest

    # ----------------------------------------------------------------------- lookup

    def candidates(self, graph: Graph) -> Iterator[list[Template]]:
        """Templates with this graph: first the plain residues, then those with one change,
        with two, and so on."""
        wanted: collections.Counter = collections.Counter()
        for element, hydrogens, links in graph.labels:
            wanted[element] += 1
            wanted["H"] += hydrogens
            wanted["~"] += links
        offers = []
        for i, have in enumerate(self._compositions):
            missing = {e: n for e in wanted.keys() | have.keys() if (n := wanted[e] - have[e])}
            size = sum(abs(n) for e, n in missing.items() if e not in ("H", "~"))
            if size <= MOST_CHANGED_ATOMS:
                offers.append((i, missing))
        for n in range(MAX_CHANGES + 1):
            found = []
            for i, missing in offers:
                if n > 0 and (n > self._most_changes(i, wanted["~"]) or not self._changes_for(i)):
                    continue
                for changes in self._combinations(i, missing, n):
                    template = self._make(i, changes)
                    if template is not None and template.graph.key == graph.key:
                        found.append(template)
            yield found

    def _most_changes(self, i, n_links) -> int:
        """A sugar has one change for each link. Other residues have few: an end, a link in
        the side chain, a state of protonation, a missing hydroxyl."""
        return max(n_links, 1) if _family(self.drafts[i].source) == "carb" else 3

    def _combinations(self, i, missing, n) -> Iterator[tuple[Change, ...]]:
        """Sets of n changes that together make up for what is missing."""
        if n == 0:
            if not missing:
                yield ()
            return
        fitting = self._changes_for(i)
        by_effect = collections.defaultdict(list)
        for k, (_, effect) in enumerate(fitting):
            by_effect[frozenset(effect.items())].append(k)

        def search(start, left, chosen):
            touched = {a for change in chosen for a in change.touched}
            if len(chosen) == n - 1:  # the last one has to do exactly what is left
                for k in by_effect.get(frozenset(left.items()), ()):
                    if k >= start and not touched & fitting[k][0].touched:
                        yield (*chosen, fitting[k][0])
                return
            for k in range(start, len(fitting)):
                change, effect = fitting[k]
                if touched & change.touched:
                    continue
                rest = {
                    e: x
                    for e in left.keys() | effect.keys()
                    if (x := left.get(e, 0) - effect.get(e, 0))
                }
                yield from search(k + 1, rest, (*chosen, change))

        yield from search(0, missing, ())

    def _changes_for(self, i) -> list[tuple[Change, collections.Counter]]:
        """The changes that can be made to a residue, each with its effect on the
        composition. Of changes that do the same, the first is kept."""
        if i not in self._fitting:
            draft, seen, fitting = self.drafts[i], set(), []
            for family in FAMILIES.get(_family(draft.source), ()):
                for change in self.changes[family]:
                    if change.content in seen or (changed := _apply(draft, change)) is None:
                        continue
                    seen.add(change.content)
                    effect = self._composition(changed.atoms, changed.links)
                    effect.subtract(self._compositions[i])
                    fitting.append((change, {e: n for e, n in effect.items() if n}))
            self._fitting[i] = fitting
        return self._fitting[i]

    def _make(self, i, changes) -> Template | None:
        key = (i, *map(id, changes))
        if key not in self._templates:
            draft: Draft | None = self.drafts[i]
            for change in changes:
                draft = _apply(draft, change) if draft else None
            self._templates[key] = self._finish(draft) if draft else None
        return self._templates[key]

    def _finish(self, draft: Draft) -> Template | None:
        element = {n: self._element(atom) for n, atom in draft.atoms.items()}
        heavy = [n for n in draft.atoms if element[n] != "H"]
        row = {n: i for i, n in enumerate(heavy)}
        near: list[set[int]] = [set() for _ in heavy]
        hydrogens: dict[str, list[str]] = {n: [] for n in heavy}
        for a, b in draft.bonds:
            if a in row and b in row:
                near[row[a]].add(row[b])
                near[row[b]].add(row[a])
            elif a in row:
                hydrogens[a].append(b)
            elif b in row:
                hydrogens[b].append(a)
        labels = tuple(
            (element[n], len(set(hydrogens[n])), len(draft.links.get(n, ()))) for n in heavy
        )
        return Template(
            name="+".join((draft.name, *draft.patches)),
            source=draft.source,
            n_changes=len(draft.patches),
            detail=draft.detail,
            atoms=tuple(draft.atoms),
            types=tuple(t for t, _ in draft.atoms.values()),
            charges=tuple(q for _, q in draft.atoms.values()),
            bonds=tuple(draft.bonds),
            links=draft.links,
            impropers=tuple(draft.impropers),
            cmaps=tuple(draft.cmaps),
            groups=tuple(tuple(g) for g in draft.groups if g),
            heavy=tuple(heavy),
            hydrogens={n: tuple(dict.fromkeys(h)) for n, h in hydrogens.items()},
            graph=Graph(labels, tuple(tuple(sorted(n)) for n in near)),
            hands=_hands(draft, row, near, hydrogens),
        )


def _family(source: str) -> str:
    return source.rsplit(".", 1)[0]


def _reachable(near, start, without) -> set[str]:
    found, stack = {start}, [start]
    while stack:
        for n in near.get(stack.pop(), ()):
            if n not in found and n != without:
                found.add(n)
                stack.append(n)
    return found


def _residue(d: Definition) -> Draft:
    """A residue as defined. A bond to an atom of the next residue, such as C +N, makes a
    link at both atoms, since the previous residue has the same bond."""
    links: dict[str, tuple[Partner, ...]] = {}
    bonds = []
    for a, b in d.bonds:
        outside = [n for n in (a, b) if n[0] in "+-"]
        if not outside:
            bonds.append((a, b))
            continue
        here, there = (b, a) if a in outside else (a, b)
        links[here] = (Partner(there[1:], there[0]),)
        if there[1:] in d.atoms:
            links[there[1:]] = (Partner(here, "-" if there[0] == "+" else "+"),)

    return Draft(
        d.name,
        d.source,
        dict(d.atoms),
        bonds,
        links,
        list(d.impropers),
        list(d.cmaps),
        list(d.centers),
        [list(g) for g in d.groups],
    )


def _apply(draft: Draft, change: Change) -> Draft | None:
    """The residue with a change made to it; None if the change does not fit."""
    if not change.deleted <= draft.atoms.keys():
        return None
    atoms = {n: atom for n, atom in draft.atoms.items() if n not in change.deleted}
    added = change.atoms.keys() - atoms.keys()
    atoms |= change.atoms
    bonds = [(a, b) for a, b in draft.bonds if a in atoms and b in atoms]
    if not all(a in atoms and b in atoms for a, b in change.bonds):
        return None
    if not all(a in atoms for a in change.links):
        return None
    if change.is_cap and all(draft.atoms.get(n) == atom for n, atom in change.atoms.items()):
        return None  # the cap leaves the residue as it is inside a chain
    known = {frozenset(b) for b in bonds}
    bonds += [b for b in change.bonds if frozenset(b) not in known]
    links = {a: partners for a, partners in draft.links.items() if a in atoms}
    for a, b in change.bonds:  # a new atom at the end of the chain takes the neighbour's place
        for end, new in ((a, b), (b, a)):
            if new in added:
                links.pop(end, None)
    for a, partners in change.links.items():
        # a cap takes the place of the neighbour in the chain; other links are additional
        links[a] = partners if change.is_cap else (*links.get(a, ()), *partners)
    if not _is_connected(atoms, bonds) or not _bonds_agree(change.centers, atoms, bonds):
        return None

    sides = {p.side for partners in links.values() for p in partners}

    def valid(names):
        return all(n in atoms or n[0] in sides for n in names)

    regrouped = [[n for n in g if n in atoms and n not in change.atoms] for g in draft.groups]
    return dataclasses.replace(
        draft,
        atoms=atoms,
        bonds=bonds,
        links=links,
        impropers=[n for n in [*draft.impropers, *change.impropers] if valid(n)],
        cmaps=[n for n in [*draft.cmaps, *change.cmaps] if valid(n)],
        centers=[*change.centers, *draft.centers],
        groups=[*regrouped, *change.groups],
        patches=(*draft.patches, change.name),
        detail=draft.detail + len(change.touched),
    )


def _is_connected(atoms, bonds) -> bool:
    near = collections.defaultdict(set)
    for a, b in bonds:
        near[a].add(b)
        near[b].add(a)
    return len(_reachable(near, next(iter(atoms)), without=None)) == len(atoms)


def _bonds_agree(centers, atoms, bonds) -> bool:
    """Whether the atoms around each center given by a patch are bonded to it. This tells
    the proline patch, for one, that the CD of an arginine is not the one it means."""
    known = {frozenset(b) for b in bonds}
    return all(
        frozenset((n, center)) in known
        for i, _, center, k, _ in centers
        if center in atoms
        for n in (i, k)
        if n in atoms
    )


def _hands(draft: Draft, row, near, hydrogens) -> dict[int, tuple[tuple[int, int, int], int]]:
    """The handedness of tetrahedral atoms, from the internal coordinates."""
    hands = {}
    for i, j, center, k, angle in draft.centers:
        if center not in row or row[center] in hands:
            continue
        if abs(angle) < FLAT or abs(angle) > 180 - FLAT:
            continue
        c = row[center]
        around = near[c] | ({-1} if draft.links.get(center) else set())
        own = hydrogens[center]
        named = []
        for n in (i, j, k):
            named.append(row.get(n, "H" if n in own else -1 if n[0] in "+-~" else None))
        if None in named or len(around) < 3 or len(set(named)) < 3:
            continue
        # the dihedral i-j-center-k has the sign of the volume of i, j and k
        sign = 1 if angle > 0 else -1
        if "H" in named:  # opposite to the heavy neighbour that was not named
            left = around - set(named)
            if len(left) != 1:
                continue
            named[named.index("H")] = left.pop()
            sign = -sign
        if set(named) <= around:
            hands[c] = (tuple(named), sign)
    return hands


# --------------------------------------------------------------------------------- matching


def isomorphisms(a: Graph, b: Graph, prefer) -> Iterator[tuple[int, ...]]:
    """Ways to lay graph `a` over graph `b`: for each atom of `a`, the atom of `b`.

    `prefer[i]` is the atom of `b` to try first for atom i, such as one of the same name.
    """
    n = len(a.labels)
    by_color = collections.defaultdict(list)
    for j, color in enumerate(b.colors):
        by_color[color].append(j)
    # atoms with few look-alikes first, then their neighbours
    order: list[int] = []
    left = set(range(n))
    while left:
        reached = [i for i in left if any(m not in left for m in a.near[i])] or list(left)
        order.append(min(reached, key=lambda i: (len(by_color[a.colors[i]]), i)))
        left.remove(order[-1])
    mapping = [-1] * n
    used: set[int] = set()

    def search(depth):
        if depth == n:
            yield tuple(mapping)
            return
        i = order[depth]
        options = [j for j in by_color[a.colors[i]] if j not in used]
        for j in sorted(options, key=lambda j: j != prefer[i]):
            if all(mapping[m] < 0 or mapping[m] in b.near[j] for m in a.near[i]):
                mapping[i] = j
                used.add(j)
                yield from search(depth + 1)
                used.remove(j)
                mapping[i] = -1

    yield from search(0)
