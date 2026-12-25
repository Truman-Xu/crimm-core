"""Place the missing heavy atoms of a residue from the ideal geometry of its component.

A component is cut at its rotatable bonds into rigid groups. Neighbouring groups share the
two atoms of the bond between them, so a group is either fixed by the atoms already there
or free to turn about that bond. Free torsions are chosen to avoid close contacts. No
rotamer library or force field is involved, so any component can be rebuilt.
"""

import dataclasses
import functools

import numpy as np

from ._native import neighbors
from .components import ComponentLibrary
from .geometry import rotation_about, spread, superpose
from .layout import HYDROGENS

CONTACT = 3.3  # Angstrom; closer heavy atoms that are not bonded count as crowded
REACH = 12.0  # Angstrom from the centre of a residue; its surroundings
BEAM = 8  # partial placements kept while the torsions are chosen one after another
MIN_SPREAD = 0.3  # Angstrom; points closer to a line than this do not fix an orientation


@dataclasses.dataclass(frozen=True, eq=False)
class Body:
    """The heavy atoms of a component, as positions within its definition."""

    xyz: np.ndarray
    neighbors: list[list[int]]  # heavy atoms bonded to each atom; empty for hydrogens
    groups: list[np.ndarray]  # rigid groups; bonded groups overlap in two atoms
    separation: np.ndarray  # number of bonds between two atoms, at most 3

    @property
    def usable(self) -> bool:
        return not np.isnan(self.xyz).any()


@functools.lru_cache(maxsize=4096)
def body_of(library: ComponentLibrary, component: int) -> Body:
    atoms = library.atoms[slice(*library.atom_offsets[component : component + 2])]
    bonds = library.bonds[slice(*library.bond_offsets[component : component + 2])]
    heavy = ~np.isin(atoms.element, HYDROGENS)
    keep = heavy[bonds.a] & heavy[bonds.b]
    pairs = np.stack([bonds.a[keep], bonds.b[keep]], axis=1).tolist()
    order = np.where(bonds.aromatic[keep], 2, bonds.order[keep]).tolist()
    around: list[list[int]] = [[] for _ in range(len(atoms))]
    unsaturated = np.zeros(len(atoms), bool)
    for (a, b), n in zip(pairs, order, strict=True):
        around[a].append(b)
        around[b].append(a)
        unsaturated[[a, b]] |= n > 1
    element = atoms.element

    def turns(a, b, n):
        if n > 1 or _in_ring(around, a, b):
            return False
        carbon = a if element[a] == "C" else b
        return not ({element[a], element[b]} == {"C", "N"} and unsaturated[carbon])

    rotatable = [turns(a, b, n) for (a, b), n in zip(pairs, order, strict=True)]
    rigid = [pair for pair, free in zip(pairs, rotatable, strict=True) if not free]
    label = _connected(len(atoms), rigid)
    groups = {}
    for atom in np.flatnonzero(heavy).tolist():
        groups.setdefault(label[atom], {atom}).add(atom)
    for (a, b), free in zip(pairs, rotatable, strict=True):
        if free:
            groups[label[a]].add(b)
            groups[label[b]].add(a)
    separation = np.full((len(atoms), len(atoms)), 3)
    for atom, near in enumerate(around):
        for other in near:
            separation[atom, [n for n in around[other] if n != atom]] = 2
    for atom, near in enumerate(around):
        separation[atom, near] = 1
    np.fill_diagonal(separation, 0)
    xyz = np.where(heavy[:, None], atoms.xyz.astype(float), 0.0)
    return Body(xyz, around, [np.array(sorted(g)) for g in groups.values()], separation)


def _in_ring(around, a, b) -> bool:
    """Whether a and b stay connected without the bond between them."""
    seen, stack = {a}, [n for n in around[a] if n != b]
    while stack:
        atom = stack.pop()
        if atom == b:
            return True
        if atom not in seen:
            seen.add(atom)
            stack.extend(around[atom])
    return False


def _connected(n, pairs) -> list[int]:
    label = list(range(n))

    def root(i):
        while label[i] != i:
            i = label[i]
        return i

    for a, b in pairs:
        label[root(a)] = root(b)
    return [root(i) for i in range(n)]


class Surroundings:
    """What rebuilt atoms of some residues should not run into: the heavy atoms of other
    residues, including those rebuilt earlier."""

    def __init__(self, xyz: np.ndarray, residue: np.ndarray, rebuilt: np.ndarray):
        """`xyz` and `residue` describe the heavy atoms that are there, `rebuilt` lists the
        residues to be asked about."""
        self._xyz, self._residue = xyz, residue
        inside = np.isin(residue, rebuilt)
        row = np.searchsorted(rebuilt, residue[inside])
        count = np.maximum(np.bincount(row, minlength=len(rebuilt)), 1)
        centers = np.stack(
            [np.bincount(row, xyz[inside, k], len(rebuilt)) / count for k in range(3)], axis=1
        )
        self._pairs = neighbors(centers, xyz, REACH)
        self._starts = np.searchsorted(self._pairs[:, 0], np.arange(len(rebuilt) + 1))
        self._row = {r: i for i, r in enumerate(rebuilt.tolist())}
        self._added: dict[int, np.ndarray] = {}

    def of(self, residue: int) -> np.ndarray:
        if residue in self._row:
            row = self._row[residue]
            found = self._pairs[self._starts[row] : self._starts[row + 1], 1]
        else:  # not foreseen: it became an end when its neighbour was left out
            center = self._xyz[self._residue == residue].mean(axis=0)
            found = np.flatnonzero(np.linalg.norm(self._xyz - center, axis=1) <= REACH)
        found = found[self._residue[found] != residue]
        nearby = np.unique(self._residue[found]).tolist()
        return np.concatenate(
            [self._xyz[found], *(self._added[r] for r in nearby if r in self._added)]
        )

    def add(self, residue: int, xyz) -> None:
        old = self._added.get(residue, np.empty((0, 3)))
        self._added[residue] = np.concatenate([old, np.reshape(xyz, (-1, 3))])


def complete(body: Body, known: dict[int, np.ndarray], wanted, anchors, crowd):
    """Coordinates for the `wanted` atoms of a component.

    `known` holds the atoms that are there. `anchors` gives the position of atoms of
    neighbouring residues, keyed by the leaving atom whose place they took. `crowd` is an
    array of points to keep away from. Returns None if the atoms that are there do not fix
    the orientation of the rest.
    """
    if not body.usable:
        return None
    todo = set(wanted) - known.keys()
    states = [(0.0, dict(anchors) | known)]
    while todo:
        fixed, free = _next_group(body, todo, states[0][1])
        group = fixed if fixed is not None else free
        if group is None:
            return None
        new = np.array(sorted(todo.intersection(group.tolist())))
        if fixed is not None:
            grown = [(score, state, [_fit(body, group, state)]) for score, state in states]
        else:
            grown = [(score, state, _turned(body, group, state)) for score, state in states]
        states = []
        for score, state, poses in grown:
            for pose in poses:
                placed = pose[new]
                cost = score + _crowding(body, new, placed, state, crowd)
                states.append((cost, state | dict(zip(new.tolist(), placed, strict=True))))
        states = sorted(states, key=lambda s: s[0])[:BEAM]
        todo -= set(new.tolist())
    best = states[0][1]
    return {atom: best[atom] for atom in wanted if atom not in known}


def _next_group(body, todo, state):
    """A group fixed by at least three atoms that are there, else one hanging on a bond."""
    free = None
    for group in body.groups:
        members = group.tolist()
        if not todo.intersection(members):
            continue
        there = [atom for atom in members if atom in state]
        if spread(body.xyz[there]) > MIN_SPREAD:
            return group, None
        if free is None and _hinge(body, there) is not None and _reference(body, there, state):
            free = group
    return None, free


def _hinge(body, there):
    """Two bonded atoms among those that are there."""
    for a in there:
        for b in body.neighbors[a]:
            if b in there:
                return a, b
    return None


def _reference(body, there, state) -> bool:
    """Whether an atom beyond the hinge is there, so that the bond's surroundings are known."""
    a, b = _hinge(body, there)
    return any(n in state for x in (a, b) for n in body.neighbors[x] if n not in (a, b))


def _fit(body, group, state) -> np.ndarray:
    there = [atom for atom in group.tolist() if atom in state]
    absent = set(group.tolist()) - set(there)
    # what matters most is the geometry next to the atoms that are to be placed
    weights = [10.0 if absent.intersection(body.neighbors[a]) else 1.0 for a in there]
    fixed = np.array([state[a] for a in there])
    rotation, shift = superpose(body.xyz[there], fixed, np.array(weights))
    return body.xyz @ rotation.T + shift


def _turned(body, group, state) -> list[np.ndarray]:
    """The group fitted to its hinge, turned about it in steps of 30 degrees."""
    there = [atom for atom in group.tolist() if atom in state]
    a, b = _hinge(body, there)
    ends = [a, b]
    c, d = next((n, x) for x in ends for n in body.neighbors[x] if n in state and n not in ends)
    ends.append(c)
    rotation, shift = superpose(
        body.xyz[ends], np.array([state[x] for x in ends]), np.array([10.0, 10.0, 0.1])
    )
    pose = body.xyz @ rotation.T + shift
    origin, axis = state[d], state[b] - state[a]
    # the ideal torsion and those 120 degrees away are staggered, so they come first
    return [(pose - origin) @ rotation_about(axis, t).T + origin for t in TURNS]


TURNS = (0, 120, 240, 60, 180, 300, 30, 90, 150, 210, 270, 330)


def _crowding(body, new, placed, state, crowd) -> float:
    """How much new atoms overlap with others at least three bonds away."""
    others = [atom for atom in state if atom not in new]
    inside = np.array([state[atom] for atom in others])
    distance = np.linalg.norm(placed[:, None] - inside[None], axis=-1)
    distance[body.separation[np.ix_(new, others)] < 3] = np.inf
    total = np.sum(np.maximum(CONTACT - distance, 0) ** 2)
    if len(crowd):
        distance = np.linalg.norm(placed[:, None] - crowd[None], axis=-1)
        total += np.sum(np.maximum(CONTACT - distance, 0) ** 2)
    return float(total)
