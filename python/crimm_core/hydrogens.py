"""Place hydrogens from the bond graph.

How many hydrogens each atom carries is decided before (see `crimm_core.prepare`). The
geometry follows from the heavy neighbours: most positions are fixed by them, and those of
hydroxyl, thiol and water hydrogens are turned towards the closest acceptor.
"""

import dataclasses

import numpy as np

from ._native import neighbors
from .geometry import handedness, perpendicular, place, unit

LENGTH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34, "Se": 1.47, "P": 1.42, "B": 1.19}
OTHER_LENGTH = 1.0
TETRAHEDRAL = 109.47
ACCEPTORS = ("O", "N", "F", "S")
TORSIONS = np.arange(0.0, 360.0, 15.0)
SIGHT = 4.5  # Angstrom from the heavy atom; how far a turning hydrogen looks


@dataclasses.dataclass(frozen=True, eq=False)
class Parents:
    """The atoms that carry hydrogens. One row for each."""

    atom: np.ndarray  # row of the structure
    count: np.ndarray  # hydrogens to place
    around: np.ndarray  # (n, 4) heavy neighbours, padded with -1
    planar: np.ndarray  # sp2: its substituents lie in a plane
    linear: np.ndarray  # sp
    reference: np.ndarray  # a neighbour of the first neighbour, -1 if there is none
    ideal: np.ndarray  # (n, 4, 3): ideal positions of the atom, its first neighbour,
    # its second neighbour or `reference`, and its first hydrogen; NaN if not known


def place_hydrogens(parents: Parents, xyz, element, carries) -> np.ndarray:
    """Positions of all hydrogens, those of the first parent first.

    `xyz` and `element` describe all heavy atoms; `carries` is the number of hydrogens on
    each of them, which tells donors from acceptors.
    """
    p = parents
    out = np.full((len(p.atom), 4, 3), np.nan)
    symbols, code = np.unique(element[p.atom], return_inverse=True)
    length = np.array([LENGTH.get(e, OTHER_LENGTH) for e in symbols.tolist()])[code]
    center = xyz[p.atom]
    degree = (p.around >= 0).sum(axis=1)
    arms = np.where(p.around[..., None] >= 0, unit(xyz[p.around] - center[:, None]), 0.0)

    away = -arms.sum(axis=1)
    # neighbours that cancel out leave no direction; any one across the first will do
    lost = np.linalg.norm(away, axis=1) < 0.1
    away = unit(np.where(lost[:, None], perpendicular(arms[:, 0] + [0, 0, 1e-12]), away))

    single = (p.count == 1) & ((degree >= 3) | ((degree == 2) & p.planar) | p.linear)
    out[single, 0] = away[single]

    bridge = (degree == 2) & ~single & (p.count > 0)
    _place_two(out, bridge, arms, away, p)

    hanging = (degree == 1) & ~p.linear
    _place_on_end(out, hanging & p.planar, center, xyz, p, dihedrals=(180.0, 0.0), angle=120.0)
    turning = hanging & ~p.planar & ((p.count == 1) | (p.count == 2))
    fixed = hanging & ~p.planar & ~turning
    _place_on_end(out, fixed, center, xyz, p, dihedrals=(60.0, 180.0, 300.0), angle=TETRAHEDRAL)
    _place_on_end(out, turning, center, xyz, p, dihedrals=(60.0, 180.0), angle=TETRAHEDRAL)

    free = degree == 0
    corners = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3)
    out[free] = corners
    out = center[:, None] + length[:, None, None] * out

    used = np.arange(4)[None] < p.count[:, None]
    out[~used] = np.nan
    movable = np.flatnonzero(turning & (p.count == 1) | free & (p.count == 2))
    if len(movable):
        _turn_to_acceptors(out, movable, p, xyz, element, carries, length)
    return out[used]


def _place_two(out, rows, arms, away, p) -> None:
    """One or two hydrogens on a tetrahedral atom with two heavy neighbours."""
    normal = unit(np.cross(arms[rows, 0], arms[rows, 1]))
    # the hydrogen named first goes to the side it has in the ideal component
    ideal = p.ideal[rows]
    side = handedness(ideal[:, 0], ideal[:, 1], ideal[:, 2], ideal[:, 3])
    normal = np.where((np.nan_to_num(side) < 0)[:, None], -normal, normal)
    half = np.radians(TETRAHEDRAL / 2)
    out[rows, 0] = np.cos(half) * away[rows] + np.sin(half) * normal
    out[rows, 1] = np.cos(half) * away[rows] - np.sin(half) * normal


def _place_on_end(out, rows, center, xyz, p, dihedrals, angle) -> None:
    """Hydrogens on an atom with one heavy neighbour, at given torsions about that bond."""
    if not rows.any():
        return
    first = xyz[p.around[rows, 0]]
    reference = _reference_points(center, xyz, p)[rows]
    if len(dihedrals) == 2 and angle == 120.0:
        # of an NH2 group, the hydrogen named first may be cis or trans
        ideal = p.ideal[rows]
        along = ideal[:, 1] - ideal[:, 0]
        cis = np.sum(
            np.cross(along, ideal[:, 2] - ideal[:, 1]) * np.cross(along, ideal[:, 3] - ideal[:, 0]),
            axis=1,
        )
        flip = np.where(np.nan_to_num(cis, nan=-1.0) > 0, 180.0, 0.0)
    else:
        flip = 0.0
    for k, torsion in enumerate(dihedrals):
        end = place(reference, first, center[rows], 1.0, angle, torsion + flip)
        out[rows, k] = end - center[rows]


def _reference_points(center, xyz, p) -> np.ndarray:
    first = xyz[p.around[:, 0]]
    made_up = first + perpendicular(first - center + [0, 0, 1e-12])
    return np.where((p.reference >= 0)[:, None], xyz[p.reference], made_up)


def _turn_to_acceptors(out, movable, p, xyz, element, carries, length) -> None:
    """Choose the torsion of each hydroxyl and thiol, and the orientation of each water.

    One after another, so that each sees the hydrogens already placed.
    """
    center = xyz[p.atom[movable]]
    pairs = neighbors(center, xyz, SIGHT)
    start = np.searchsorted(pairs[:, 0], np.arange(len(movable) + 1))
    placed = out.reshape(-1, 3).copy()
    placed[(movable[:, None] * 4 + np.arange(4)).ravel()] = np.nan
    h_pairs = neighbors(center, placed, SIGHT)
    h_start = np.searchsorted(h_pairs[:, 0], np.arange(len(movable) + 1))
    among = neighbors(center, center, SIGHT)
    a_start = np.searchsorted(among[:, 0], np.arange(len(movable) + 1))
    # an atom draws hydrogens if it is an acceptor with a lone pair, and repels others
    acceptor = np.isin(element, ACCEPTORS) & ~((element == "N") & (carries > 0))
    reference = _reference_points(xyz[p.atom], xyz, p)
    done: dict[int, np.ndarray] = {}

    for m, row in enumerate(movable.tolist()):
        atom = int(p.atom[row])
        near = pairs[start[m] : start[m + 1], 1]
        near = near[(near != atom) & ~np.isin(near, p.around[row])]
        hydrogens = [placed[h_pairs[h_start[m] : h_start[m + 1], 1]]]
        hydrogens += [done[o] for o in among[a_start[m] : a_start[m + 1], 1].tolist() if o in done]
        hydrogens = np.concatenate(hydrogens)
        here = center[m]
        if p.count[row] == 1:
            first = xyz[p.around[row, 0]]
            ends = place(reference[row], first, here, length[row], TETRAHEDRAL, TORSIONS)
            poses = ends[:, None]
            strain = 0.1 * (1 + np.cos(3 * np.radians(TORSIONS)))
        else:
            poses = _water_poses(here, xyz[near][acceptor[near]], length[row])
            strain = np.zeros(len(poses))
        cost = strain + _cost(poses, xyz[near], acceptor[near], hydrogens)
        done[m] = out[row, : p.count[row]] = poses[np.argmin(cost)]


def _cost(poses, heavy, acceptor, hydrogens) -> np.ndarray:
    """Lower for a pose whose hydrogens point at acceptors and keep away from the rest."""
    distance = np.linalg.norm(poses[:, :, None] - heavy[None, None], axis=-1)
    pull = np.where(acceptor, -np.exp(-((distance - 1.9) ** 2) / 0.3), 0.0)
    push = np.maximum(np.where(acceptor, 1.6, 2.4) - distance, 0) ** 2
    cost = (pull + 4 * push).sum(axis=(1, 2))
    distance = np.linalg.norm(poses[:, :, None] - hydrogens[None, None], axis=-1)
    return cost + 4 * (np.maximum(2.1 - distance, 0) ** 2).sum(axis=(1, 2))


def _water_poses(oxygen, targets, length) -> np.ndarray:
    """Waters with one O-H towards each target, turned about it."""
    axes = unit(targets - oxygen) if len(targets) else np.eye(3)
    along = np.repeat(oxygen + length * axes, len(TORSIONS), axis=0)
    across = np.repeat(oxygen + length * axes + perpendicular(axes), len(TORSIONS), axis=0)
    torsion = np.tile(TORSIONS, len(axes))
    second = place(across, along, np.broadcast_to(oxygen, along.shape), length, 104.5, torsion)
    return np.stack([along, second], axis=1)
