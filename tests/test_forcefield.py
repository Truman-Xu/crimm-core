"""Layers 5 and 6: templates found by graph, and what other programs make of the result.

`data/charmm_energies.json` holds energies that CHARMM computed for segments it generated
itself from the sequence with the original CHARMM36 files, on the coordinates made here.
"""

import io
import json
from pathlib import Path

import crimm_core as cc
import numpy as np
import pytest
from crimm_core.adaptors import charmm
from crimm_core.adaptors.torch import graph_arrays

REFERENCE = json.loads((Path(__file__).parent / "data/charmm_energies.json").read_text())
FORCES = {
    "bond": "BOND",
    "urey-bradley": "UREY",
    "angle": "ANGL",
    "dihedral": "DIHE",
    "improper": "IMPR",
    "cmap": "CMAP",
}
COULOMB = 332.0716 / 332.06371  # CHARMM's constant over that of OpenMM


def templates(system, name):
    s = system.structure
    return set(system.template[s.residues.name == name].tolist())


def test_patched_residues_are_recognized(system):
    assert templates(system("1crn"), "CYS") == {"CYS+DISU"}
    assert templates(system("1crn"), "ASN") == {"ASN", "ASN+CTER"}
    assert templates(system("1bna"), "DC") == {"CYT+DEOX", "CYT+DEO5+5TER"}
    assert templates(system("6xu4"), "CRO") == {"CRO"}


def test_names_do_not_matter(ready, system):
    import dataclasses

    top = ready("1ubq")
    s = top.structure
    scrambled = dataclasses.replace(
        s,
        atoms=s.atoms.replace(name=np.array([f"X{i}" for i in range(len(s))])),
        residues=s.residues.replace(name=np.full(len(s.residues), "ZZZ")),
    )
    result = cc.ForceField.charmm36().assign(dataclasses.replace(top, structure=scrambled))
    assert (result.template == system("1ubq").template).all()
    heavy = s.atoms.element != "H"
    assert np.isclose(result.particles.charge, system("1ubq").particles.charge)[heavy].all()


@pytest.mark.parametrize("entry", ["1bna", "1crn", "1ejg", "1ubq", "6xu4"])
def test_charges_agree_with_the_chemistry(system, entry):
    y = system(entry)
    assert len(y.undefined) == 0
    assert y.missing == ()
    molecules = y.topology.molecules
    partial = np.bincount(molecules, y.particles.charge)
    formal = np.bincount(molecules, y.structure.atoms.charge)
    assert np.allclose(partial, formal, atol=1e-3)


def test_unknown_residues_are_listed_and_can_be_left_out(system):
    y = system("100d")
    assert y.structure.residues.name[y.undefined].tolist() == ["SPM"]
    with pytest.raises(cc.CrimmError, match="does not know 1 residues"):
        y.require_complete()
    assert len(y.without_undefined().undefined) == 0


def test_a_bonded_unknown_residue_is_not_cut_off_silently(system):
    with pytest.raises(cc.CrimmError, match="bonded to the rest"):
        system("1pnv").without_undefined()


def by_force(openmm, system, positions):
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), platform)
    context.setPositions(positions)
    kcal = openmm.unit.kilocalories_per_mole
    return {
        force.getName(): context.getState(energy=True, groups={i})
        .getPotentialEnergy()
        .value_in_unit(kcal)
        for i, force in enumerate(system.getForces())
    }


@pytest.mark.parametrize("entry", sorted(REFERENCE))
def test_energies_are_those_of_charmm(system, entry):
    openmm = pytest.importorskip("openmm")
    from crimm_core.adaptors.openmm import to_openmm

    y, expected = system(entry), REFERENCE[entry]
    assert len(y.structure) == expected["atoms"]
    assert y.particles.charge.sum() == pytest.approx(expected["charge"], abs=1e-6)
    built = to_openmm(y, rigid_water=False)
    energy = by_force(openmm, built.system, built.positions)
    for force, term in FORCES.items():
        assert energy[force] == pytest.approx(expected["energy"][term], abs=2e-3), force
    # without pair corrections both nonbonded terms are in one force
    coulomb = expected["energy"]["ELEC"] / COULOMB
    total = energy["nonbonded"] + energy.get("lennard-jones", 0.0)
    assert total == pytest.approx(expected["energy"]["VDW"] + coulomb, abs=0.02)


@pytest.mark.parametrize("entry", ["1bna", "1crn", "6xu4"])
def test_openmm_reads_the_charmm_files(system, entry, tmp_path):
    openmm = pytest.importorskip("openmm")
    from crimm_core.adaptors.openmm import to_openmm
    from openmm import app

    y = system(entry)
    charmm.export(y, tmp_path)
    psf = app.CharmmPsfFile(str(tmp_path / "system.psf"))
    files = [str(tmp_path / name) for name in ("system.rtf", "system.prm")]
    other = psf.createSystem(app.CharmmParameterSet(*files), rigidWater=False)
    positions = app.CharmmCrdFile(str(tmp_path / "system.crd")).positions
    ours = to_openmm(y, rigid_water=False)
    a = sum(by_force(openmm, ours.system, ours.positions).values())
    b = 0.0
    for force in other.getForces():
        force.setName(f"{type(force).__name__}{id(force)}")
    b = sum(by_force(openmm, other, positions).values())
    assert a == pytest.approx(b, rel=1e-6, abs=1e-3)


def test_charmm_names_fit_the_format(system):
    segments = charmm.segments(system("6xu4"))
    assert np.char.str_len(segments).max() <= 8
    assert {"PA1", "PA2", "PB1"} <= set(segments.tolist())


def test_graph_arrays(system):
    y = system("1crn")
    arrays = graph_arrays(y, radius=5.0)
    n = len(y.structure)
    assert arrays["z"].shape == (n,) and arrays["z"].min() == 1
    assert arrays["edge_index"].shape == (2, 2 * len(y.topology.bonds))
    i, j = arrays["radius_index"]
    assert (np.linalg.norm(arrays["pos"][i] - arrays["pos"][j], axis=1) <= 5.0).all()
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == set(
        zip(j.tolist(), i.tolist(), strict=True)
    )


def test_viewer(system):
    pytest.importorskip("py3Dmol")
    from crimm_core.viewer import view

    y = system("100d")
    assert "addModel" in view(y, color=y.particles.charge, highlight=y.undefined)._make_html()
    with pytest.raises(ValueError, match="color"):
        view(y, color="nonsense")


def test_viewer_marks_the_atoms_it_should(system):
    """3Dmol numbers atoms from 0 by their place in the text, so hidden ones must not count."""
    pytest.importorskip("py3Dmol")
    import re

    from crimm_core.viewer import view

    y = system("100d")
    html = view(y, highlight=y.undefined)._make_html()
    before, atoms = html.count(" ATOM "), html.count(". SPM")
    style = next(line for line in html.splitlines() if "magentaCarbon" in line)
    serials = [int(n) for n in re.search(r"\[([\d, ]+)\]", style).group(1).split(",")]
    assert serials == list(range(before, before + atoms))


def test_no_dihedral_over_a_straight_angle():
    """Acetonitrile: H-C-C#N is not a torsion, and CGenFF has no parameters for it. The atoms
    at its ends still are three bonds apart."""
    atoms = zip(("C2", "C1", "N"), "CCN", (0.0, 1.47, 2.65), strict=True)
    columns = "id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
    columns += "label_entity_id label_seq_id auth_seq_id Cartn_x Cartn_y Cartn_z occupancy "
    columns = (columns + "pdbx_PDB_model_num").split(" ")
    lines = ["data_TEST", "loop_", *(f"_atom_site.{c}" for c in columns)]
    lines += [f"{i} {e} {a} . CCN A 1 . 1 {x} 0 0 1 1" for i, (a, e, x) in enumerate(atoms, 1)]
    top = cc.prepare(cc.read(io.StringIO("\n".join(lines) + "\n")).topology()).apply()
    y = cc.ForceField.charmm36().assign(top)
    y.require_complete()
    assert y.template.tolist() == ["ACN"]
    assert len(top.dihedrals) == 3
    assert len(y.dihedrals) == 0
