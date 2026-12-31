"""Local geometric pocket detection. No scoring or prediction of binding affinity."""

from itertools import product

import numpy as np

from ._native import neighbors
from .structure import Structure

SPACING = 0.75  # Å
SEARCH = 8.0  # Å from the nearest seed, independent of the final shell radius
PROBE = 0.9  # Å; suppress narrow gaps between packed atoms
RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "P": 1.8}


def detect_cavity(receptor: Structure, seeds, *, method: str | None = None) -> np.ndarray:
    """Return read-only xyz samples (Å) of voids near a point or ligand atoms.

    Exclude water and hydrogen. Remove the reference ligand first. On a 0.75 Å grid,
    exclude atom spheres enlarged by 0.9 Å and search within 8 Å of the given seeds.
    Default to `probe` for one point or `adaptive` for multiple seed atoms. `multi`
    floods from the nearest qualifying sample within 2 Å of each seed, requiring walls
    in 10 of 13 opposing directions.
    `adaptive` also permits 7 to 9 axes near seeds, keeping the strict outer boundary.
    `probe` instead retains small-probe centers inaccessible to a rolling 4 Å probe.
    Probe growth separates chambers connected only through narrow passages.
    No connected samples gives an empty (0, 3) array. Large pockets may be truncated.
    """
    seeds = np.atleast_2d(np.asarray(seeds, dtype=float))
    if seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds) or not np.isfinite(seeds).all():
        raise ValueError("expected one or more finite xyz points")
    if method is None:
        method = "probe" if len(seeds) == 1 else "adaptive"
    if method not in ("multi", "adaptive", "probe"):
        raise ValueError(f"unknown cavity method {method!r}")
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
    strides = np.array(occupied.strides) // occupied.itemsize
    if method == "probe":
        keep = _probe(grid, free, xyz, elements)
    else:
        enclosed = _walls(occupied, free, strides)
        keep = enclosed >= 10
        if method == "adaptive":
            # Allow shallower walls only near the reference, not out into bulk solvent.
            for radius, axes in ((2.0, 7), (3.0, 8), (4.0, 9)):
                near = neighbors(seeds, grid[free], radius)[:, 1]
                keep[near] |= enclosed[near] >= axes
    allowed = np.zeros(shape, bool)
    allowed.flat[free[keep]] = True
    start = neighbors(seeds, grid[allowed.ravel()], 2.0)
    reached = np.zeros(shape, bool)
    if len(start):
        candidates = np.flatnonzero(allowed)[start[:, 1]]
        distance = np.linalg.norm(grid[candidates] - seeds[start[:, 0]], axis=1)
        order = np.lexsort((distance, start[:, 0]))
        first = np.unique(start[order, 0], return_index=True)[1]
        front = np.unique(candidates[order[first]])
        reached = _flood(allowed, front)
        if method == "probe":
            reached = _split_necks(reached, front)
    points = grid[reached.ravel()]
    points.flags.writeable = False
    return points


def _flood(mask, front):
    """Face-connected flood on a mask padded with at least one layer of False."""
    strides = np.array(mask.strides) // mask.itemsize
    jumps = np.concatenate([strides, -strides])
    seen = np.zeros(mask.shape, bool)
    while len(front):
        seen.flat[front] = True
        adjacent = np.unique(front[:, None] + jumps)
        front = adjacent[mask.ravel()[adjacent] & ~seen.ravel()[adjacent]]
    return seen


def _split_necks(void, starts):
    """Separate cores joined only through thin regions. Never trim a seeded core.

    `void` needs a False border for flat neighbor offsets. Erode by one face layer:
    a straight three-voxel-wide square passage still connects. Snap each start to its nearest
    core through the original void, then grow only inside cores. Restore the removed
    layer by competing face-distance floods. In a tie keep the seeded side.
    """
    core = void.copy()
    for axis in range(3):
        core &= np.roll(void, 1, axis) & np.roll(void, -1, axis)
    if not core.any():
        return void
    # Every fringe voxel inherits the nearest core. Reverse the wave fronts from
    # all seeds to find every tied core without assigning arbitrary component IDs.
    strides = np.array(void.strides) // void.itemsize
    jumps = np.concatenate([strides, -strides])
    distance = np.full(void.size, -1, np.int32)
    layer = np.flatnonzero(core)
    distance[layer] = 0
    levels = [layer]
    while len(layer):
        adjacent = np.unique(layer[:, None] + jumps)
        layer = adjacent[void.ravel()[adjacent] & (distance[adjacent] < 0)]
        if len(layer):
            distance[layer] = len(levels)
            levels.append(layer)
    marked = np.zeros(void.size, bool)
    marked[starts] = True
    if len(starts) == 1:
        # A single start cannot indicate the extent of the site. Protect a 6 Å
        # walk through the void (not a sphere that could cross protein walls).
        for _ in range(int(6.0 / SPACING)):
            adjacent = np.flatnonzero(marked)[:, None] + jumps
            marked[adjacent[void.ravel()[adjacent]]] = True
        # A start stranded in a thin channel cannot reliably choose a side.
        if not np.any(marked & core.ravel()):
            return void
    for depth in range(len(levels) - 1, 0, -1):
        layer = levels[depth]
        adjacent = layer[marked[layer], None] + jumps
        marked[adjacent[distance[adjacent] == depth - 1]] = True
    kept = _flood(core, np.flatnonzero(core.ravel() & marked))
    if np.array_equal(kept, core):
        return void
    for layer in levels[1:]:
        kept.flat[layer] = kept.ravel()[layer[:, None] + jumps].any(axis=1)
    # If an entire seeded component is too thin to contain a core, there is no
    # evidence of a neck within it. Keep it unchanged.
    return kept | (void & (distance.reshape(void.shape) < 0))


def _walls(occupied, free, strides):
    enclosed = np.zeros(len(free), int)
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
    return enclosed


def _probe(grid, free, xyz, elements):
    """Subtract locations where a small ball fits inside any unobstructed large ball."""
    large = 4.0
    if not len(free):
        return np.zeros(0, bool)
    # Only large-probe centers within reach of the local free grid can matter.
    low, high = grid[free].min(0) - large, grid[free].max(0) + large
    centers = grid[((grid >= low) & (grid <= high)).all(axis=1)]
    clear = np.ones(len(centers), bool)
    for element in np.unique(elements):
        radius = RADII.get(element, 1.7) + large
        atoms = xyz[elements == element]
        atoms = atoms[((atoms >= low - radius) & (atoms <= high + radius)).all(axis=1)]
        for start in range(0, len(atoms), 256):
            clear[neighbors(atoms[start : start + 256], centers, radius)[:, 1]] = False
    outside = centers[clear]
    keep = np.ones(len(free), bool)
    if len(outside):
        for start in range(0, len(free), 1024):
            part = grid[free[start : start + 1024]]
            keep[start + neighbors(part, outside, large - PROBE)[:, 0]] = False
    return keep
