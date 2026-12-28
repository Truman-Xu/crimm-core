"""Relax a system, or a part of it, while the rest is held.

    relaxed = cc.minimize(system, fixed=~loop)
    relaxed = cc.minimize(system, hold=heavy, strength=5.0)
    relaxed = cc.minimize(system, restraints=[Restraint((10, 57), target=2.9, strength=20.0)])

Minimization goes downhill from any start, also from an impossible one: atoms built on top of
each other are thrown apart, and what gives way may be the hand of a residue or a peptide plane.
The energy then looks good and the structure is wrong. So this one goes in stages: if atoms
overlap or bonds are open, first with atoms that can pass each other and stereochemistry held;
then with the full energy and stereochemistry held; last with the full energy alone. A structure
that loses its stereochemistry in the last stage was only held together by the guard: it is given
back as it was before that stage, with an `Issue` that names the strained atoms.
"""

import dataclasses
from collections.abc import Sequence

import numpy as np

from ._native import Energy
from .errors import Issue, StructureError
from .forcefield import System

COULOMB = 332.06371  # kcal A / mol / e^2
SOFT = 0.1  # how early the repulsion levels off in the first stage
SOFT_STEPS = 300
REACH = 0.2  # Angstrom; the longest move of an atom in one step
OPEN = 0.5  # Angstrom; a bond this much too long or short is far from its place
# stereochemistry
TETRAHEDRAL = 2.0  # cubic Angstrom; the guard acts below this. An ideal centre has about 2.6
FLAT = 1.0  # a centre flatter than this has no hand to keep
HAND_STRENGTH = 12.0  # kcal/mol/A^6
PEPTIDE_STRENGTH = 48.0  # kcal/mol
CIS = 90.0  # degrees; a peptide nearer to cis than this is cis
CIS_BUILT = 30.0  # the same for one that was built, where a twisted peptide is a fault
NAMED = 3  # atoms that an issue names


@dataclasses.dataclass(frozen=True)
class Restraint:
    """A harmonic restraint, `strength` * (value - target)^2.

    On the distance of two atoms (Angstrom, kcal/mol/A^2), the angle of three or the dihedral of
    four (degrees, kcal/mol/rad^2). Without a target the present value is kept.
    """

    atoms: tuple[int, ...]
    target: float | None = None
    strength: float = 100.0


@dataclasses.dataclass(frozen=True, eq=False)
class Minimized:
    """The result of `minimize`."""

    system: System  # with the new coordinates
    before: dict[str, float]  # energy of each term in kcal/mol
    after: dict[str, float]  # "guard" counts only if the structure had to stay guarded
    moved: np.ndarray  # Angstrom, for each atom
    steps: int
    gradient: float  # root mean square, kcal/mol/A
    converged: bool
    issues: tuple[Issue, ...]

    @property
    def structure(self):
        return self.system.structure

    def __repr__(self) -> str:
        first, last = energy_of(self.before), energy_of(self.after)
        state = "converged" if self.converged else "not converged"
        told = "".join(f"; {i}" for i in self.issues)
        return (
            f"<Minimized: {first:.6g} to {last:.6g} kcal/mol in {self.steps} steps, {state}, "
            f"atoms moved up to {self.moved.max(initial=0):.2f} A{told}>"
        )


def energy_of(terms: dict[str, float]) -> float:
    """The energy of the force field, without restraints. Terms among fixed atoms are not in it."""
    return sum(v for k, v in terms.items() if k not in ("restraint", "guard"))


def minimize(
    system: System,
    *,
    fixed=None,
    hold=None,
    strength: float = 5.0,
    restraints: Sequence[Restraint] = (),
    steps: int = 1000,
    tolerance: float = 0.1,
    cutoff: float | None = 12.0,
    switch: float = 10.0,
    guard: bool = True,
    built=None,
) -> Minimized:
    """Relax the coordinates of a system in vacuum.

    Parameters
    ----------
    fixed
        A mask of atoms that do not move. They cost nothing among themselves, so relaxing a small
        part of a large system is quick.
    hold, strength
        A mask of atoms held near their place by a harmonic restraint, in kcal/mol/A^2. `hold`
        may also be an array with a strength for each atom.
    restraints
        On distances, angles and dihedrals.
    steps, tolerance
        Stop after so many steps in the main stages, or when the root mean square gradient is
        below the tolerance (kcal/mol/A).
    cutoff, switch
        In Angstrom. Lennard-Jones is switched off between the two and charges are shifted, as
        with VSWITCH and FSHIFT of CHARMM. None: all pairs interact.
    guard
        Keep the hand of tetrahedral centres and the peptide planes while the structure settles.
        A peptide stays cis or trans, whichever it is nearer to. If this holds only as long as it
        is enforced, the guarded structure is returned with the issue `strained`: something there
        is wrong, such as a loop that does not reach its ends.
    built
        A mask of atoms that were placed by a program and not observed. A twisted peptide among
        them is no evidence, so it becomes trans, unless it is within 30 degrees of cis. One that
        joins built to observed atoms always becomes trans.
    """
    system.require_complete()
    n, xyz = len(system.structure), system.structure.xyz[0]
    if not np.isfinite(xyz).all():
        raise StructureError("some atoms have no coordinates; prepare the structure first")
    free = np.ones(n, bool) if fixed is None else ~_mask(fixed, n)
    placed = np.zeros(n, bool) if built is None else _mask(built, n)
    held = np.zeros(n) if hold is None else np.asarray(hold)
    if held.shape != (n,):
        raise ValueError(f"hold needs a value for each of the {n} atoms")
    held = held * strength if held.dtype == bool else held.astype(float)
    energy = energy_function(system, cutoff=cutoff, switch=switch)
    rows = np.flatnonzero(held > 0)
    energy.anchors(rows[:, None], held[rows], xyz[rows])
    for one in restraints:
        _restrain(energy, one, xyz)
    centers, peptides = _centers(system, xyz), _peptides(system)
    some, all_ = placed[peptides].any(axis=1), placed[peptides].all(axis=1)
    cis = np.abs(_torsion(xyz[peptides])) < np.where(some, CIS_BUILT, CIS)
    cis &= all_ | ~some
    if guard:
        _guard(energy, centers, peptides, cis, xyz)
    energy.restrict(free)

    before, _ = energy.compute(xyz, free)
    settings = {"tolerance": tolerance, "reach": REACH}
    x, taken, issues = xyz, 0, ()
    if guard:
        if before["lennard-jones"] > 0 or _open_bonds(system, xyz, free):
            x, _, done, _ = energy.minimize(x, free, SOFT, True, SOFT_STEPS, **settings)
            taken += done
        guarded = energy.minimize(x, free, 0.0, True, steps, **settings)
        x = guarded[0]
        taken += guarded[2]
    x, after, done, gradient = energy.minimize(x, free, 0.0, False, steps, **settings)
    taken += done
    turned, flipped = _changes(centers, peptides, cis, xyz, x)
    if guard and (len(turned) or len(flipped)):
        x, after, _, gradient = guarded
        what = "would lose its shape without the guard"
        issues = _told(system, "strained", what, turned, flipped)
        turned, flipped = _changes(centers, peptides, cis, xyz, x)
    issues += _told(system, "hand-changed", "changed its hand", turned)
    issues += _told(system, "peptide-flipped", "went between cis and trans", flipped)
    top = system.topology
    s = top.structure.with_xyz(x).with_issues(*issues)
    return Minimized(
        system=dataclasses.replace(system, topology=dataclasses.replace(top, structure=s)),
        before=before,
        after=after,
        moved=np.linalg.norm(x - xyz, axis=1),
        steps=taken,
        gradient=gradient,
        converged=gradient <= tolerance,
        issues=issues,
    )


def energy_function(system: System, *, cutoff: float | None = 12.0, switch: float = 10.0) -> Energy:
    """All terms of the force field as a function of the coordinates."""
    y, p = system, system.particles
    out = Energy(len(p))
    real = y.bonds[y.bonds.k > 0]
    out.bonds("bond", _atoms(real), real.k, real.r0)
    out.angles("angle", _atoms(y.angles), y.angles.k, np.radians(y.angles.theta0))
    outer = y.angles[y.angles.k_ub > 0]
    out.bonds("urey-bradley", _atoms(outer)[:, [0, 2]], outer.k_ub, outer.r_ub)
    for kind, table, phase in (
        ("dihedral", y.dihedrals[y.dihedrals.n > 0], "delta"),
        ("improper", y.impropers, "psi0"),
    ):
        delta = np.radians(getattr(table, phase))
        out.dihedrals(kind, _atoms(table), table.k, table.n.astype(float), delta)
    if len(y.cmaps):
        # each map also mirrored, for D-residues: E(phi, psi) = map(-phi, -psi)
        mirrored = np.roll(y.maps[:, ::-1, ::-1], 1, axis=(1, 2))
        index = y.cmaps.map.astype(np.int64) + len(y.maps) * y.cmaps.mirrored
        out.cmaps(_atoms(y.cmaps), index, np.concatenate([y.maps, mirrored]).astype(float))
    excluded, fourth = y.close_pairs
    code, depth, reach = y.lennard_jones
    far = np.inf if cutoff is None else float(cutoff)
    near = np.inf if cutoff is None else float(switch)
    apart = np.concatenate([excluded, fourth]).astype(np.int64)
    root = p.charge * np.sqrt(COULOMB)
    out.nonbonded(root, code.astype(np.int64), depth, reach, apart, far, near)
    out.fourth(fourth.astype(np.int64), root[fourth].prod(axis=1), *y.lennard_jones_14)
    return out


def _atoms(table) -> np.ndarray:
    return table.atoms.astype(np.int64)


def _mask(mask, n: int) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError(f"expected a mask of the {n} atoms, as `structure.mask` gives")
    return mask


def _restrain(energy: Energy, one: Restraint, xyz: np.ndarray) -> None:
    atoms, k = np.array([one.atoms], np.int64), np.array([float(one.strength)])
    if not (2 <= atoms.shape[1] <= 4) or atoms.min() < 0 or atoms.max() >= len(xyz):
        raise ValueError(f"a restraint needs two to four atoms of the system, not {one.atoms}")
    points = xyz[atoms[0]]
    if len(points) == 2:
        now = np.linalg.norm(points[0] - points[1])
        target = now if one.target is None else one.target
        energy.bonds("restraint", atoms, k, np.array([float(target)]))
        return
    now = _angle(*points) if len(points) == 3 else float(_torsion(points[None])[0])
    target = np.radians([now if one.target is None else float(one.target)])
    if len(points) == 3:
        energy.angles("restraint", atoms, k, target)
    else:
        energy.dihedrals("restraint", atoms, k, np.zeros(1), target)


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def _torsion(p: np.ndarray) -> np.ndarray:
    """Degrees, for points of shape (n, 4, 3)."""
    axis = p[:, 2] - p[:, 1]
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    u, v = p[:, 0] - p[:, 1], p[:, 3] - p[:, 2]
    u = u - (u * axis).sum(1, keepdims=True) * axis
    v = v - (v * axis).sum(1, keepdims=True) * axis
    return np.degrees(np.arctan2((np.cross(axis, u) * v).sum(1), (u * v).sum(1)))


# ------------------------------------------------------------------------- stereochemistry


def _centers(system: System, xyz: np.ndarray) -> np.ndarray:
    """Atoms with four neighbours, three of them heavy, that are not flat: (n, 4)."""
    s, pairs = system.structure, system.topology.bond_index
    both = np.concatenate([pairs, pairs[:, ::-1]])
    degree = np.bincount(both[:, 0], minlength=len(s))
    heavy = s.atoms.element != "H"
    both = both[heavy[both[:, 1]]]
    both = both[np.lexsort((both[:, 1], both[:, 0]))]
    count = np.bincount(both[:, 0], minlength=len(s))
    chosen = np.flatnonzero((degree == 4) & (count >= 3))
    first = np.searchsorted(both[:, 0], chosen)
    rows = np.column_stack([chosen, *(both[first + k, 1] for k in range(3))]).astype(np.int64)
    return rows[np.abs(_volume(rows, xyz)) > FLAT]


def _volume(rows: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    a, b, c = (xyz[rows[:, k]] - xyz[rows[:, 0]] for k in (1, 2, 3))
    return (a * np.cross(b, c)).sum(axis=1)


def _peptides(system: System) -> np.ndarray:
    """CA, C, N and CA of each bond between two residues of a protein: (n, 4)."""
    top = system.topology
    name, residue = top.structure.atoms.name, top.structure.atoms.residue
    rows = top.dihedrals
    ends = (name[rows[:, [0, 3]]] == "CA").all(axis=1)
    middle = (np.sort(name[rows[:, 1:3]], axis=1) == ["C", "N"]).all(axis=1)
    between = residue[rows[:, 1]] != residue[rows[:, 2]]
    return rows[ends & middle & between].astype(np.int64)


def _guard(energy: Energy, centers, peptides, cis, xyz) -> None:
    ones = np.ones(len(centers))
    sign = np.sign(_volume(centers, xyz))
    energy.hands(centers, HAND_STRENGTH * ones, sign, TETRAHEDRAL * ones)
    ones = np.ones(len(peptides))
    # k (1 + cos(w - delta)) is lowest opposite delta
    delta = np.where(cis, np.pi, 0.0)
    energy.dihedrals("guard", peptides, PEPTIDE_STRENGTH * ones, ones, delta)


def _changes(centers, peptides, cis, start, end) -> tuple[np.ndarray, np.ndarray]:
    """Atoms that changed their hand, and the N of peptides that are not as they should be."""
    turned = _volume(centers, start) * _volume(centers, end) <= 0
    flipped = (np.abs(_torsion(end[peptides])) < CIS) != cis
    return centers[turned, 0], peptides[flipped, 2]


def _told(system: System, code: str, what: str, *atoms: np.ndarray) -> tuple[Issue, ...]:
    rows = np.unique(np.concatenate(atoms))
    if len(rows) == 0:
        return ()
    s = system.structure
    names = [f"{s.label(int(s.atoms.residue[i]))} {s.atoms.name[i]}" for i in rows[:NAMED]]
    more = f" and {len(rows) - NAMED} more" if len(rows) > NAMED else ""
    return (Issue(code, f"{what}: {', '.join(names)}{more}", len(rows)),)


def _open_bonds(system: System, xyz: np.ndarray, free: np.ndarray) -> bool:
    bonds = system.bonds[system.bonds.k > 0]
    a, b = bonds.atoms.T
    off = np.abs(np.linalg.norm(xyz[a] - xyz[b], axis=1) - bonds.r0)
    return bool((off[free[a] | free[b]] > OPEN).any())
