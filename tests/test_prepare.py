"""Layer 4: what preparation decides, builds, and writes."""

import io

import crimm_core as cc
import numpy as np
import pytest
from crimm_core.elements import METALS

ENTRIES = ["100d", "1a34", "1bna", "1crn", "1ejg", "1pnv", "1ubq", "4jqh", "6xu4"]
VALENCE = {"C": 4, "N": 3, "O": 2}


def is_hydrogen(s):
    return np.isin(s.atoms.element, ("H", "D"))


def degree(top):
    """The sum of bond orders at each atom."""
    orders = np.maximum(top.bonds.order, 1)
    n = len(top.structure)
    return np.bincount(top.bonds.a, orders, n) + np.bincount(top.bonds.b, orders, n)


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_atom_gets_its_valence(ready, entry):
    top = ready(entry)
    s = top.structure
    assert np.isfinite(s.xyz).all()
    assert len(top.missing) == 0
    metal = np.isin(s.atoms.element, list(METALS))
    near_metal = np.zeros(len(s), bool)
    for a, b in ((top.bonds.a, top.bonds.b), (top.bonds.b, top.bonds.a)):
        near_metal[a[metal[b]]] = True
    for element, valence in VALENCE.items():
        rows = (s.atoms.element == element) & ~near_metal
        charge = s.atoms.charge[rows]
        expected = valence + (charge if element != "C" else -np.abs(charge))
        assert (degree(top)[rows] == expected).all()


@pytest.mark.parametrize("entry", ENTRIES)
def test_built_hydrogens_have_sensible_lengths(ready, entry):
    top = ready(entry)
    s, bonds = top.structure, top.bonds
    with_h = is_hydrogen(s)[bonds.a] | is_hydrogen(s)[bonds.b]
    built = (s.atoms.serial[bonds.a] == 0) | (s.atoms.serial[bonds.b] == 0)
    a, b = bonds.a[with_h & built], bonds.b[with_h & built]
    length = np.linalg.norm(s.xyz[0][a] - s.xyz[0][b], axis=1)
    assert ((length > 0.9) & (length < 1.45)).all()


@pytest.mark.parametrize("entry", ENTRIES)
def test_names_are_unique_in_a_residue(ready, entry):
    atoms = ready(entry).structure.atoms
    keys = set(zip(atoms.residue.tolist(), atoms.name.tolist(), strict=True))
    assert len(keys) == len(atoms)


@pytest.mark.parametrize("entry", ENTRIES)
def test_deposited_heavy_atoms_do_not_move(topology, ready, entry):
    before, after = topology(entry).structure, ready(entry).structure
    old = dict(zip(before.atoms.serial.tolist(), before.xyz[0].tolist(), strict=True))
    kept = (after.atoms.serial > 0) & ~is_hydrogen(after)
    for serial, xyz in zip(
        after.atoms.serial[kept].tolist(), after.xyz[0][kept].tolist(), strict=True
    ):
        assert old[serial] == xyz


@pytest.mark.parametrize("entry", ENTRIES)
def test_written_cif_reads_back_as_the_same_topology(ready, entry, tmp_path):
    top = ready(entry)
    cc.write_cif(top, tmp_path / "out.cif")
    again = cc.read(tmp_path / "out.cif").topology()
    assert (again.structure.atoms.name == top.structure.atoms.name).all()
    assert (again.structure.atoms.charge == top.structure.atoms.charge).all()
    assert np.allclose(again.structure.xyz, top.structure.xyz, atol=6e-4)
    assert set(map(tuple, again.bond_index.tolist())) == set(map(tuple, top.bond_index.tolist()))


@pytest.mark.parametrize("entry", ["1bna", "1crn", "6xu4"])
def test_written_files_are_read_by_gemmi(ready, entry):
    gemmi = pytest.importorskip("gemmi")
    top = ready(entry)
    from_pdb = gemmi.read_pdb_string(cc.write_pdb(top))
    block = gemmi.cif.read_string(cc.write_cif(top)).sole_block()
    for structure in (from_pdb, gemmi.make_structure_from_block(block)):
        assert structure[0].count_atom_sites() == len(top.structure)


def test_plan_can_be_read_and_changed(topology):
    plan = cc.prepare(topology("1crn"))
    ends = np.flatnonzero(plan.decisions.kind == "terminus")
    assert plan.decisions.choice[ends].tolist() == ["charged", "charged"]
    neutral = plan.choose(ends, "neutral")
    assert plan.decisions.choice[ends].tolist() == ["charged", "charged"]  # a new plan
    assert neutral.decisions.choice[ends].tolist() == ["neutral", "neutral"]
    assert neutral.apply().structure.atoms.charge.sum() == 0
    with pytest.raises(cc.CrimmError, match="not possible"):
        plan.choose(ends, "purple")


def test_ph_sets_the_charge(topology):
    charge = {
        ph: int(cc.prepare(topology("1ubq"), ph=ph).apply().structure.atoms.charge.sum())
        for ph in (2.0, 7.0, 13.0)
    }
    # 11 Asp and Glu, 7 Lys, 4 Arg, 1 His, 1 Tyr; arginine keeps its proton at any pH, and the
    # ends of the chain are charged because `termini` says so
    assert charge == {2.0: 12, 7.0: 0, 13.0: -8}


def test_lack_of_a_hydroxyl_hydrogen_is_no_evidence():
    """Refinement programs leave out hydrogens that cannot be located."""
    s = cc.read(io.BytesIO(cc.write_cif(_without_hydroxyl_hydrogens()).encode()))
    decisions = cc.prepare(s.topology()).decisions
    phenol = np.char.startswith(decisions.reason, "phenol")
    assert phenol.any()
    assert (decisions.choice[phenol] == "protonated").all()


def _without_hydroxyl_hydrogens():
    from conftest import _ready

    s = _ready("1crn").structure
    return s[~np.isin(s.atoms.name, ("HH", "HG", "HG1"))]


def test_caps_facing_each_other_across_a_break_stay_apart(topology, ready):
    top = ready("6xu4")
    s = top.structure
    for name, size in (("ACE", 6), ("NME", 6)):
        rows = np.flatnonzero(s.residues.name == name)
        assert len(rows) > 0
        assert (np.diff(s.atom_offsets)[rows] == size).all()
    assert top.segments.max() == topology("6xu4").segments.max()


def test_mutation(topology):
    s = topology("1crn").structure
    row = int(np.flatnonzero(s.residues.name == "TYR")[0])
    mutant = cc.prepare(topology("1crn")).mutate(row, "TRP").apply().structure
    assert mutant.residues.name[row] == "TRP"
    assert "CH2" in mutant.atoms.name[mutant.atoms.residue == row]


def test_heme_iron_balances_its_ligands():
    """The dictionary gives two of the nitrogens a charge and the iron none."""
    library = cc.ComponentLibrary.ccd().take(cc.ComponentLibrary.ccd().find(["HEM"])).atoms
    rows = [
        f"HETATM {i} {e} {n} . HEM A 1 . 1 {x:.3f} {y:.3f} {z:.3f} 1.0 1"
        for i, (e, n, (x, y, z)) in enumerate(
            zip(library.element.tolist(), library.name.tolist(), library.xyz.tolist(), strict=True),
            1,
        )
        if e != "H"
    ]
    names = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id auth_seq_id Cartn_x Cartn_y Cartn_z occupancy "
        "pdbx_PDB_model_num"
    )
    head = "".join(f"_atom_site.{name}\n" for name in names.split())
    text = f"data_HEM\nloop_\n{head}" + "\n".join(rows) + "\n"
    s = cc.prepare(cc.read(io.BytesIO(text.encode())).topology()).apply().structure
    assert s.atoms.charge[s.atoms.name == "FE"].tolist() == [2]
    assert s.atoms.charge.sum() == -2  # the two propionates


def test_an_amide_cap_keeps_both_hydrogens(ready):
    """The dictionary defines NH2 with an open valence, which the peptide bond takes."""
    s = ready("1crn").structure
    end = s.atoms.name == "OXT"
    text = cc.write_cif(s[~end & (s.atoms.element != "H")])
    x, y, z = s.xyz[0][end][0]
    row = f"9999 ATOM N N . NH2 A 1 47 ? {x:.3f} {y:.3f} {z:.3f} 1.00 1.00 0 47 A 1\n#\n"
    amide = cc.prepare(cc.read(io.BytesIO((text[:-2] + row).encode())).topology()).apply()
    rows = amide.structure.atoms.residue == np.flatnonzero(amide.structure.residues.name == "NH2")
    assert sorted(amide.structure.atoms.element[rows].tolist()) == ["H", "H", "N"]
    system = cc.ForceField.charmm36().assign(amide)
    assert len(system.undefined) == 0
    assert system.missing == ()  # CHARMM has another type for the carbon next to an amide


def test_a_prepared_structure_needs_nothing_more(ready):
    again = cc.prepare(ready("6xu4")).apply()
    assert len(again.structure) == len(ready("6xu4").structure)
    assert (again.structure.atoms.charge == ready("6xu4").structure.atoms.charge).all()
