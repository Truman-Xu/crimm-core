"""The minimizer: energies and forces are those of OpenMM, and what is held stays."""

import dataclasses

import crimm_core as cc
import numpy as np
import pytest
from crimm_core.minimize import _centers, _torsion, _volume, energy_function

ENTRIES = ("1bna", "1crn", "1ejg", "1ubq", "6xu4")
OPENMM_NAME = {"lennard-jones": "nonbonded", "electrostatic": "nonbonded"}


@pytest.mark.parametrize("entry", ENTRIES)
def test_energy_and_forces_are_those_of_openmm(system, entry):
    openmm = pytest.importorskip("openmm")
    from crimm_core.adaptors.openmm import to_openmm

    y = system(entry)
    built = to_openmm(y, rigid_water=False)
    names = {}
    for i, force in enumerate(built.system.getForces()):
        force.setForceGroup(i)
        names.setdefault(force.getName().replace("lennard-jones", "nonbonded"), set()).add(i)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(built.system, openmm.VerletIntegrator(0.001), platform)
    context.setPositions(built.positions)
    kcal, angstrom = openmm.unit.kilocalories_per_mole, openmm.unit.angstrom

    free = np.ones(len(y.structure), bool)
    terms, gradient = energy_function(y, cutoff=None).compute(y.structure.xyz[0], free)
    ours = {}
    for name, value in terms.items():
        if name not in ("restraint", "guard"):
            name = OPENMM_NAME.get(name, name)
            ours[name] = ours.get(name, 0.0) + value
    for name, value in ours.items():
        state = context.getState(energy=True, groups=names[name])
        reference = state.getPotentialEnergy().value_in_unit(kcal)
        assert value == pytest.approx(reference, rel=1e-6, abs=2e-3), name
    forces = context.getState(forces=True).getForces(asNumpy=True).value_in_unit(kcal / angstrom)
    scale = 1 + np.abs(forces)
    assert (np.abs(gradient + forces) / scale).max() < 1e-4


def test_fixed_atoms_stay_and_held_atoms_nearly(system):
    y = system("1ubq")
    s = y.structure
    loop = s.mask(chain="A", seq_id=range(7, 12))
    out = cc.minimize(y, fixed=~loop)
    assert (out.structure.xyz[0][~loop] == s.xyz[0][~loop]).all()
    assert out.moved[loop].max() > 0.01
    assert out.converged

    heavy = s.atoms.element != "H"
    loose, held = (cc.minimize(y, hold=heavy, strength=k, steps=200) for k in (0.1, 100.0))
    assert held.moved[heavy].max() < 0.5 * loose.moved[heavy].max()


def test_restraints_reach_their_target(system):
    y = system("1crn")
    s = y.structure
    ca = np.flatnonzero(s.atoms.name == "CA").tolist()
    n, c = (int(np.flatnonzero(s.mask(seq_id=i, atom=a))[0]) for i, a in ((20, "N"), (20, "C")))
    before = int(np.flatnonzero(s.mask(seq_id=19, atom="C"))[0])
    alpha = int(np.flatnonzero(s.mask(seq_id=20, atom="CA"))[0])
    wanted = [
        cc.Restraint((ca[0], ca[45]), target=12.0, strength=1000.0),
        cc.Restraint((n, alpha, c), target=105.0, strength=1e4),
        cc.Restraint((before, n, alpha, c), target=-90.0, strength=1e4),
    ]
    x = cc.minimize(y, restraints=wanted).structure.xyz[0]
    assert np.linalg.norm(x[ca[0]] - x[ca[45]]) == pytest.approx(12.0, abs=0.1)
    assert _torsion(x[[[before, n, alpha, c]]])[0] == pytest.approx(-90, abs=0.5)
    with pytest.raises(ValueError, match="two to four atoms"):
        cc.minimize(y, restraints=[cc.Restraint((1,))])


def with_intruder(y, residue):
    """A water of the system moved so that one of its hydrogens is on an alpha hydrogen."""
    s = y.structure
    x = s.xyz[0].copy()
    target = int(np.flatnonzero(s.mask(seq_id=residue, atom="HA"))[0])
    water = np.flatnonzero(s.mask(residue="HOH"))[:3]
    x[water] += x[target] - x[water[1]] + [0.3, 0.2, 0.0]
    return dataclasses.replace(y, topology=dataclasses.replace(y.topology, structure=s.with_xyz(x)))


def test_an_atom_on_an_alpha_hydrogen_does_not_turn_the_residue(system):
    y = system("1ubq")
    s = y.structure
    centers = _centers(y, s.xyz[0])
    for residue in (5, 17, 30, 44, 61):
        start = with_intruder(y, residue)
        out = cc.minimize(start, hold=s.atoms.element != "H", strength=1.0, steps=300)
        assert (_volume(centers, s.xyz[0]) * _volume(centers, out.structure.xyz[0]) > 0).all()
        assert out.issues == ()
        assert out.after["lennard-jones"] < 0


def test_a_changed_hand_is_reported(system):
    y = system("1crn")
    s = y.structure
    four = [int(np.flatnonzero(s.mask(seq_id=9, atom=a))[0]) for a in ("N", "C", "CB", "CA")]
    now = _torsion(s.xyz[0][[four]])[0]
    wrong = cc.Restraint(tuple(four), target=-now, strength=1e4)
    out = cc.minimize(y, restraints=[wrong], guard=False)
    assert [(i.code, i.count) for i in out.issues] == [("hand-changed", 1)]


def test_a_centre_that_turns_when_released_is_kept_and_reported(system):
    """The same wrong restraint with the guard: the hand stays, and the strain is told."""
    y = system("1crn")
    s = y.structure
    four = [int(np.flatnonzero(s.mask(seq_id=9, atom=a))[0]) for a in ("N", "C", "CB", "CA")]
    now = _torsion(s.xyz[0][[four]])[0]
    wrong = cc.Restraint(tuple(four), target=-now, strength=100.0)
    released = cc.minimize(y, restraints=[wrong], guard=False)
    assert [i.code for i in released.issues] == ["hand-changed"]
    out = cc.minimize(y, restraints=[wrong])
    assert [i.code for i in out.issues] == ["strained"]
    assert "A/ALA9 (A) CA" in out.issues[0].message
    center = np.array([[four[3], *four[:3]]])
    assert _volume(center, s.xyz[0]) * _volume(center, out.structure.xyz[0]) > 0


def turned_peptide(y, before, degrees):
    """The part of 1CRN up to residue `before` turned about the C-N bond after it."""
    s = y.structure
    x = s.xyz[0].copy()
    c, n = (
        int(np.flatnonzero(s.mask(seq_id=i, atom=a))[0])
        for i, a in ((before, "C"), (before + 1, "N"))
    )
    axis = (x[n] - x[c]) / np.linalg.norm(x[n] - x[c])
    part = s.mask(seq_id=range(1, before + 1))
    v, t = x[part] - x[c], np.radians(degrees)
    x[part] = (
        x[c]
        + v * np.cos(t)
        + np.cross(axis, v) * np.sin(t)
        + (v @ axis)[:, None] * axis * (1 - np.cos(t))
    )
    return dataclasses.replace(y, topology=dataclasses.replace(y.topology, structure=s.with_xyz(x)))


def test_a_cis_peptide_at_a_join_becomes_trans(system):
    """Residue 2 was copied and 1 was not, so the angle between them is nobody's observation.
    Between two copied residues it is the template's, and is kept."""
    y = turned_peptide(system("1crn"), 1, 170.0)
    s = y.structure
    row = [
        int(np.flatnonzero(s.mask(seq_id=i, atom=a))[0])
        for i, a in ((1, "CA"), (1, "C"), (2, "N"), (2, "CA"))
    ]
    assert abs(_torsion(s.xyz[0][[row]])[0]) < 30
    for built, cis in ((range(2, 4), False), (range(1, 4), True)):
        out = cc.minimize(y, built=s.mask(seq_id=built))
        assert (abs(_torsion(out.structure.xyz[0][[row]])[0]) < 90) == cis
        assert out.issues == ()
