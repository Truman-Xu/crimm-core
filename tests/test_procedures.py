"""The procedures: what they write, and when they refuse."""

import io

import crimm_core as cc
import numpy as np
import pytest
from conftest import DATA
from crimm_core.loops import Stretch
from crimm_core.procedures import (
    NeedsDecision,
    add_missing_atoms,
    apply_force_field,
    build_missing_loops,
    choose_ligand,
    create_system,
    decide,
    export_dataset,
    export_for_charmm,
    export_for_docking,
    relax_structure,
    remove_molecules,
    select_receptor,
)

GAP = Stretch("A", 6, 12)


def ubiquitin_with_a_gap():
    s = cc.read(DATA / "1ubq.cif.gz").conformer()
    return s[~GAP.mask(s)]


def test_md_from_file_to_charmm_input(tmp_path):
    prep = create_system(DATA / "1ubq.cif.gz", "md")
    prep = relax_structure(apply_force_field(add_missing_atoms(prep)))
    folder = export_for_charmm(prep, tmp_path / "out")
    assert {"system.psf", "system.crd", "load.str", "review.json"} <= {
        p.name for p in folder.iterdir()
    }
    assert [x.split("(")[0] for x in prep.steps] == [
        "create_system", "add_missing_atoms", "apply_force_field", "relax_structure"
    ]  # fmt: skip


def test_an_open_gap_stops_md_until_it_is_decided(tmp_path):
    prep = build_missing_loops(create_system(ubiquitin_with_a_gap(), "md"))
    prep = apply_force_field(add_missing_atoms(prep))
    assert [(f.kind, f.where) for f in prep.review.open] == [("missing-loop", "A 6-12")]
    with pytest.raises(NeedsDecision, match="cap or arc"):
        relax_structure(prep)
    decided = decide(prep, {"missing-loop@A 6-12": "cap"})
    assert prep.review.open and not decided.review.open  # the first one is unchanged
    export_for_charmm(relax_structure(decided), tmp_path)
    assert (tmp_path / "system.psf").exists()


def test_a_long_arc_is_built_only_when_asked_for():
    for decisions, built in (
        ({}, False),
        ({"missing-loop": "cap"}, False),
        ({"missing-loop": "arc"}, True),
    ):
        prep = create_system(ubiquitin_with_a_gap(), "md", decisions=decisions)
        prep = build_missing_loops(prep)
        assert bool(prep.loops) == built
        assert not prep.review.open or not decisions


def test_arc_approval_only_applies_to_the_named_gap():
    prep = create_system(ubiquitin_with_a_gap(), "md", decisions={"missing-loop@A 6-12": "arc"})
    assert build_missing_loops(prep).loops


def test_a_longer_limit_alone_does_not_accept_the_guess():
    prep = build_missing_loops(create_system(ubiquitin_with_a_gap(), "md"), longest_guess=7)
    assert prep.loops
    assert [(f.kind, f.where) for f in prep.review.open] == [("guessed-loop", "A 6-12")]


def short_gap_prep(decisions=None):
    s = cc.read(DATA / "1ubq.cif.gz").conformer()
    short = Stretch("A", 6, 7)
    return build_missing_loops(create_system(s[~short.mask(s)], "md", decisions=decisions))


def test_a_built_short_guess_cannot_be_capped_afterwards():
    prep = short_gap_prep()
    assert [f.kind for f in prep.review.findings if f.where == "A 6-7"] == ["short-guess"]
    with pytest.raises(ValueError, match="create_system"):
        decide(prep, {"short-guess@A 6-7": "cap"})


def test_a_short_guess_capped_beforehand_is_taken_out():
    prep = short_gap_prep({"short-guess": "cap"})
    assert not prep.loops and prep.capped == (Stretch("A", 6, 7),)
    assert not prep.structure.mask(chain="A", seq_id=[6, 7]).any()
    found = [f for f in prep.review.findings if f.kind == "short-guess"]
    assert [f.chosen for f in found] == ["cap"]


def test_create_system_reads_an_open_file():
    with open(DATA / "1ubq.cif.gz", "rb") as handle:
        prep = create_system(handle, "md")
    assert "'1ubq.cif.gz'" in prep.steps[0]
    data = io.BytesIO((DATA / "1ubq.cif.gz").read_bytes())
    prep = create_system(data, "md")
    assert repr(prep.structure.info.id) in prep.steps[0]


def test_a_dataset_cannot_silently_lose_its_ligand():
    prep = create_system(DATA / "4jqh.cif.gz", "dataset", assembly=None)
    with pytest.raises(cc.StructureError, match="docking"):
        choose_ligand(prep, "C")


def test_docking_keeps_the_ligand_apart(tmp_path):
    prep = choose_ligand(create_system(DATA / "4jqh.cif.gz", "docking", assembly=None), "C")
    assert "1MF" in prep.pose.residues.name and "C" not in prep.structure.chains.id
    prep = add_missing_atoms(select_receptor(prep))
    # The cavity shell reaches the second ligand, unlike the direct-distance selection.
    assert [(i.kind, i.where) for i in prep.review.open] == [("partner-in-site", "B/1MF201 (E)")]
    with pytest.raises(NeedsDecision, match="partner-in-site"):
        export_for_docking(prep, tmp_path)
    prep = decide(prep, {"partner-in-site@B/1MF201 (E)": "leave-out"})
    export_for_docking(prep, tmp_path)
    assert (cc.read(tmp_path / "receptor.cif").residue_kind == "protein").all()
    pose = cc.read(tmp_path / "pose.cif")
    assert np.allclose(pose.xyz, prep.pose.xyz, atol=1e-3)


def test_a_dataset_has_observed_atoms_and_the_list_of_missing_ones(tmp_path):
    prep = create_system(ubiquitin_with_a_gap(), "dataset")
    with pytest.raises(cc.StructureError, match="observed atoms only"):
        build_missing_loops(prep)
    data = np.load(export_dataset(prep, tmp_path) / "observed.npz")
    assert (data["serial"] > 0).all()
    assert data["missing_range"].tolist() == [[6, 12]]


def test_steps_out_of_order_name_the_missing_one():
    prep = create_system(DATA / "1crn.cif.gz", "md")
    with pytest.raises(cc.StructureError, match="add_missing_atoms comes first"):
        apply_force_field(prep)
    with pytest.raises(cc.StructureError, match="there is no GOL"):
        remove_molecules(prep, ["GOL"])
