"""OpenMM: the topology, the system with all its forces, and the positions.

    from crimm_core.adaptors.openmm import to_openmm
    topology, omm_system, positions = to_openmm(system)

Atoms keep their order and the names of the structure.
"""

from typing import NamedTuple

import numpy as np

from ..columns import Columns
from ..forcefield import System
from ..layout import HYDROGENS

KJ = 4.184  # kJ per kcal
NM = 0.1  # nm per Angstrom
SIGMA = 2 ** (-1 / 6)  # sigma from the distance of the minimum
MAP_SIZE = 24


class OpenMMInput(NamedTuple):
    topology: object
    system: object
    positions: object


def to_openmm(
    system: System,
    *,
    box=None,
    cutoff: float | None = None,
    switch: float | None = None,
    constrain_hydrogens: bool = False,
    rigid_water: bool = True,
) -> OpenMMInput:
    """Build OpenMM objects.

    Parameters
    ----------
    box
        Edge lengths of a rectangular periodic box in Angstrom. With a box, electrostatics
        use PME and a cutoff of 12 A unless given.
    cutoff, switch
        In Angstrom. Without a box and a cutoff, all pairs interact.
    constrain_hydrogens
        Fix the length of all bonds to hydrogen, for time steps of 2 fs.
    """
    import openmm
    from openmm import unit

    system.require_complete()
    s, p = system.structure, system.particles
    out = openmm.System()
    for mass in p.mass.tolist():
        out.addParticle(mass)
    if box is not None:
        a, b, c = (np.asarray(box, float) * NM).tolist()
        out.setDefaultPeriodicBoxVectors([a, 0, 0], [0, b, 0], [0, 0, c])
        cutoff = 12.0 if cutoff is None else cutoff
    constrained = _add_constraints(out, system, constrain_hydrogens, rigid_water)
    for force in (
        _bonds(openmm, system, constrained),
        _angles(openmm, system),
        _urey_bradley(openmm, system),
        _dihedrals(openmm, system),
        _impropers(openmm, system),
        _cmaps(openmm, system),
        *_nonbonded(openmm, system, box is not None, cutoff, switch),
    ):
        if force is not None:
            out.addForce(force)
    return OpenMMInput(_topology(system, box), out, unit.Quantity(s.xyz[0] * NM, unit.nanometer))


def _topology(system: System, box):
    from openmm import unit
    from openmm.app import Element, Topology

    s, bonds = system.structure, system.topology.bonds
    out = Topology()
    chains = [out.addChain(id) for id in s.chains.id.tolist()]
    r = s.residues
    residues = [
        out.addResidue(name, chains[c], str(number), ins or " ")
        for name, c, number, ins in zip(
            *(x.tolist() for x in (r.name, r.chain, r.auth_seq_id, r.ins_code)), strict=True
        )
    ]
    symbols = set(s.atoms.element.tolist())
    elements = {e: Element.getBySymbol("H" if e == "D" else e) for e in symbols}
    atoms = [
        out.addAtom(name, elements[e], residues[i])
        for name, e, i in zip(
            s.atoms.name.tolist(), s.atoms.element.tolist(), s.atoms.residue.tolist(), strict=True
        )
    ]
    for a, b in zip(bonds.a.tolist(), bonds.b.tolist(), strict=True):
        out.addBond(atoms[a], atoms[b])
    if box is not None:
        out.setUnitCellDimensions(np.asarray(box, float) * unit.angstrom)
    return out


def _rows(table: Columns):
    """The atoms of each term followed by its other columns."""
    columns = [c.tolist() for c in table.to_dict().values()]
    return zip(*columns, strict=True)


def _add_constraints(out, system: System, hydrogens: bool, water: bool) -> np.ndarray:
    """Add constraints and return a mask of the bonds they replace."""
    s, bonds = system.structure, system.bonds
    light = np.isin(s.atoms.element, HYDROGENS)
    a, b = bonds.atoms.T
    in_water = (s.residue_kind == "water")[s.atoms.residue]
    fixed = in_water[a] if water else np.zeros(len(bonds), bool)
    if hydrogens:
        fixed = fixed | light[a] | light[b]
    for (i, j), _, r0 in _rows(bonds[fixed]):
        out.addConstraint(i, j, r0 * NM)
    return fixed


def _bonds(openmm, system: System, constrained):
    force = openmm.HarmonicBondForce()
    for (i, j), k, r0 in _rows(system.bonds[~constrained & (system.bonds.k > 0)]):
        force.addBond(i, j, r0 * NM, 2 * k * KJ / NM**2)
    return _named(force, "bond")


def _angles(openmm, system: System):
    force = openmm.HarmonicAngleForce()
    for (i, j, k), strength, theta0, _, _ in _rows(system.angles):
        force.addAngle(i, j, k, np.radians(theta0), 2 * strength * KJ)
    return _named(force, "angle")


def _urey_bradley(openmm, system: System):
    force = openmm.HarmonicBondForce()
    for (i, _, k), _, _, strength, distance in _rows(system.angles[system.angles.k_ub > 0]):
        force.addBond(i, k, distance * NM, 2 * strength * KJ / NM**2)
    return _named(force, "urey-bradley")


def _dihedrals(openmm, system: System):
    force = openmm.PeriodicTorsionForce()
    for atoms, k, n, delta in _rows(system.dihedrals[system.dihedrals.n > 0]):
        force.addTorsion(*atoms, n, np.radians(delta), k * KJ)
    # some impropers are periodic too
    for atoms, k, n, psi0 in _rows(system.impropers[system.impropers.n > 0]):
        force.addTorsion(*atoms, n, np.radians(psi0), k * KJ)
    return _named(force, "dihedral")


def _impropers(openmm, system: System):
    harmonic = openmm.CustomTorsionForce(f"k*min(d, {2 * np.pi} - d)^2; d = abs(theta - theta0)")
    harmonic.addPerTorsionParameter("k")
    harmonic.addPerTorsionParameter("theta0")
    for atoms, k, _, psi0 in _rows(system.impropers[system.impropers.n == 0]):
        harmonic.addTorsion(*atoms, [k * KJ, np.radians(psi0)])
    return _named(harmonic, "improper")


def _cmaps(openmm, system: System):
    force = openmm.CMAPTorsionForce()
    used = sorted(set(zip(system.cmaps.map.tolist(), system.cmaps.mirrored.tolist(), strict=True)))
    for index, mirrored in used:
        grid = system.maps[index]
        if mirrored:  # E(phi, psi) = map(-phi, -psi)
            grid = np.roll(grid[::-1, ::-1], 1, axis=(0, 1))
        # files start at -180 degrees and vary psi fastest; OpenMM starts at 0, phi fastest
        grid = np.roll(grid, MAP_SIZE // 2, axis=(0, 1)).T
        force.addMap(MAP_SIZE, (grid * KJ).ravel().tolist())
    for atoms, index, mirrored in _rows(system.cmaps):
        force.addTorsion(used.index((index, mirrored)), *atoms)
    return _named(force, "cmap")


def _nonbonded(openmm, system: System, periodic: bool, cutoff, switch):
    p = system.particles
    n = len(p)
    corrected = bool(system.pairs)  # pair corrections need a force of their own
    force = openmm.NonbondedForce()
    method = "PME" if periodic else "NoCutoff" if cutoff is None else "CutoffNonPeriodic"
    force.setNonbondedMethod(getattr(openmm.NonbondedForce, method))
    if cutoff is not None:
        force.setCutoffDistance(cutoff * NM)
        if switch is not None:
            force.setUseSwitchingFunction(True)
            force.setSwitchingDistance(switch * NM)
    force.setUseDispersionCorrection(False)
    epsilon = np.zeros(n) if corrected else p.epsilon * KJ
    sigma = 2 * p.radius * SIGMA * NM
    for q, r, e in zip(p.charge.tolist(), sigma.tolist(), epsilon.tolist(), strict=True):
        force.addParticle(q, r, e)
    excluded, fourth = _exceptions(system)
    for i, j in excluded.tolist():
        force.addException(i, j, 0.0, 1.0, 0.0)
    depth = np.sqrt(p.epsilon_14[fourth[:, 0]] * p.epsilon_14[fourth[:, 1]])
    reach = p.radius_14[fourth[:, 0]] + p.radius_14[fourth[:, 1]]
    if corrected:
        for k, (i, j) in enumerate(fourth.tolist()):
            key = tuple(sorted((str(p.type[i]), str(p.type[j]))))
            if key in system.pairs:
                depth[k], reach[k] = system.pairs[key]
    product = p.charge[fourth[:, 0]] * p.charge[fourth[:, 1]]
    for (i, j), qq, r, e in zip(
        fourth.tolist(), product.tolist(), (reach * SIGMA * NM).tolist(), (depth * KJ).tolist(),
        strict=True,
    ):  # fmt: skip
        force.addException(i, j, qq, r, e)
    forces = [_named(force, "nonbonded")]
    if corrected:
        lj = _corrected_lennard_jones(openmm, system, np.concatenate([excluded, fourth]))
        kind = "CutoffPeriodic" if periodic else "NoCutoff" if cutoff is None else method
        lj.setNonbondedMethod(getattr(openmm.CustomNonbondedForce, kind))
        if cutoff is not None:
            lj.setCutoffDistance(cutoff * NM)
            if switch is not None:
                lj.setUseSwitchingFunction(True)
                lj.setSwitchingDistance(switch * NM)
        forces.append(_named(lj, "lennard-jones"))
    return forces


def _corrected_lennard_jones(openmm, system: System, excluded):
    """Lennard-Jones by a table over atom types, in which some pairs have their own values."""
    p = system.particles
    types, first, code = np.unique(p.type, return_index=True, return_inverse=True)
    depth = np.sqrt(np.outer(p.epsilon[first], p.epsilon[first]))
    reach = np.add.outer(p.radius[first], p.radius[first])
    index = {t: i for i, t in enumerate(types.tolist())}
    for (a, b), (e, r) in system.pairs.items():
        i, j = index[a], index[b]
        depth[i, j] = depth[j, i] = e
        reach[i, j] = reach[j, i] = r
    force = openmm.CustomNonbondedForce(
        "e*(x^2 - 2*x); x = (r0/r)^6; e = depth(t1, t2); r0 = reach(t1, t2)"
    )
    n = len(types)
    for name, table in (("depth", depth * KJ), ("reach", reach * NM)):
        function = openmm.Discrete2DFunction(n, n, table.ravel(order="F").tolist())
        force.addTabulatedFunction(name, function)
    force.addPerParticleParameter("t")
    for t in code.tolist():
        force.addParticle([t])
    for i, j in excluded.tolist():
        force.addExclusion(i, j)
    return force


def _exceptions(system: System) -> tuple[np.ndarray, np.ndarray]:
    """Pairs that do not interact (one or two bonds apart), and those three bonds apart."""
    top = system.topology
    n = len(system.particles)

    def keys(rows):
        low, high = rows.min(axis=1).astype(np.int64), rows.max(axis=1).astype(np.int64)
        return np.unique(low * n + high)

    near = np.union1d(keys(system.bonds.atoms), keys(top.angles[:, [0, 2]]))
    far = np.setdiff1d(keys(top.dihedrals[:, [0, 3]]), near)
    return tuple(np.stack([k // n, k % n], axis=1) for k in (near, far))


def _named(force, name: str):
    force.setName(name)
    return force
