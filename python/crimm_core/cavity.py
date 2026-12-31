"""Local geometric pocket detection. No scoring or prediction of binding affinity."""

from itertools import product

import numpy as np

from ._native import neighbors
from .structure import Structure

SPACING = 0.75  # Å
SEARCH = 8.0  # Å from the nearest seed, independent of the final shell radius
PROBE = 0.9  # Å; suppress narrow gaps between packed atoms
RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "P": 1.8}


def detect_cavity(receptor: Structure, seeds) -> np.ndarray:
    """Return read-only xyz samples (Å) of a connected void near a point or ligand atoms.

    Use the first model, excluding water and hydrogen. Remove the reference ligand first.
    On a 0.75 Å grid exclude atom spheres enlarged by 0.9 Å. Require walls on both sides
    along at least ten of thirteen axes within 8 Å. Keep the face-connected component
    nearest the seeds (within 2 Å), clipped at 8 Å from them. An exposed site can return
    an empty (0, 3) array. This local approximation can truncate large or shallow pockets.
    """
    seeds = np.atleast_2d(np.asarray(seeds, dtype=float))
    if seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds) or not np.isfinite(seeds).all():
        raise ValueError("expected one or more finite xyz points")
    heavy = ~receptor.mask(kind="water") & ~np.isin(receptor.atoms.element, ("H", "D"))
    xyz = receptor.xyz[0, heavy]
    pad = int(np.ceil(SEARCH / SPACING)) * 2
    size = np.ceil(np.ptp(seeds, axis=0) / SPACING) + 2 * pad + 1
    if np.prod(size) > 2_000_000:
        raise ValueError("reference too large for local cavity detection; use a center")
    shape = tuple(size.astype(int))
    origin = seeds.min(axis=0) - pad * SPACING
    grid = np.indices(shape).reshape(3, -1).T * SPACING + origin
    occupied = np.zeros(shape, bool)
    elements = receptor.atoms.element[heavy]
    for element in np.unique(elements):
        radius = RADII.get(element, 1.7) + PROBE
        hits = neighbors(xyz[elements == element], grid, radius)
        occupied.flat[hits[:, 1]] = True
    local = np.unique(neighbors(seeds, grid, SEARCH)[:, 1])
    free = local[~occupied.ravel()[local]]
    enclosed = np.zeros(len(free), int)
    strides = np.array(occupied.strides) // occupied.itemsize
    for direction in product((-1, 0, 1), repeat=3):
        step = int(strides @ direction)
        if step <= 0:  # opposite directions are tested together
            continue
        forward = np.zeros(len(free), bool)
        backward = np.zeros(len(free), bool)
        for i in range(1, int(SEARCH / (SPACING * np.linalg.norm(direction))) + 1):
            forward |= occupied.ravel()[free + i * step]
            backward |= occupied.ravel()[free - i * step]
        enclosed += forward & backward
    allowed = np.zeros(shape, bool)
    allowed.flat[free[enclosed >= 10]] = True
    start = neighbors(seeds, grid[allowed.ravel()], 2.0)
    reached = np.zeros(shape, bool)
    if len(start):
        candidates = np.flatnonzero(allowed)[start[:, 1]]
        distance = np.linalg.norm(grid[candidates] - seeds[start[:, 0]], axis=1)
        front = candidates[[distance.argmin()]]
        jumps = np.concatenate([strides, -strides])
        while len(front):
            reached.flat[front] = True
            adjacent = np.unique(front[:, None] + jumps)
            front = adjacent[allowed.ravel()[adjacent] & ~reached.ravel()[adjacent]]
    points = grid[reached.ravel()]
    points.flags.writeable = False
    return points
