import gzip
from io import BytesIO

import crimm_core as cc
import numpy as np
import pytest
from conftest import DATA
from crimm_core import procedures as pr


def test_fetch(monkeypatch, tmp_path):
    data = gzip.decompress((DATA / "1ubq.cif.gz").read_bytes())

    def download(url, *, timeout):
        assert url == "https://files.rcsb.org/download/1UBQ.cif"
        return BytesIO(data)

    monkeypatch.setattr("urllib.request.urlopen", download)
    dest = tmp_path / "ubiquitin.cif"
    assert cc.fetch("1ubq", path=dest).info.id == "1UBQ"
    assert dest.read_bytes() == data
    with pytest.raises(ValueError, match="PDB ID"):
        cc.fetch("../bad")


def test_structure_or_preparation():
    s = cc.read(DATA / "1crn.cif.gz")
    short = s[~s.mask(seq_id=range(18, 22))]
    built = pr.build_missing_loops(short, [DATA / "1ejg.cif.gz"])
    assert isinstance(built, cc.Structure) and built.mask(seq_id=18).any()
    full = pr.add_missing_atoms(built)
    assert isinstance(full, cc.Structure) and full.mask(element="H").any()
    assert pr.create_system(s, "md").steps[0].startswith("create_system(")
    for step in (pr.apply_force_field, pr.relax_structure):
        with pytest.raises(TypeError, match="create_system"):
            step(full)


def test_pocket_atoms_and_residues():
    prep = pr.create_system(DATA / "4jqh.cif.gz", "docking", assembly=None)
    ref = prep.select_pocket(ligand="C", radius=5, define_cavity=False)
    assert prep.pose is None and ref.pose.residues.name.tolist() == ["1MF"]
    s = ref.receptor
    d = np.linalg.norm(s.xyz[0, :, None] - ref.pose.xyz[0], axis=-1).min(axis=1)
    np.testing.assert_array_equal(ref.pocket_atoms, d <= 5)
    rows = s.residue_indices(ref.pocket_atoms)
    assert len(rows) > 0
    assert s.whole_residues(ref.pocket_atoms).sum() > ref.pocket_atoms.sum()
    np.testing.assert_array_equal(rows, np.unique(s.atoms.residue[d <= 5]))
    center = ref.pose.xyz[0].mean(axis=0)
    sphere = prep.select_pocket(center=center, radius=7, define_cavity=False)
    assert sphere.pose is None
    s = sphere.receptor
    np.testing.assert_array_equal(
        sphere.pocket_atoms, np.linalg.norm(s.xyz[0] - center, axis=1) <= 7
    )
    ready = pr.add_missing_atoms(pr.select_receptor(ref))
    assert ready.pocket_atoms.shape == (len(ready.topology.structure),)
    with pytest.raises(ValueError):
        prep.select_pocket(center=center, radius=-1)
    with pytest.raises(ValueError):
        prep.select_pocket(center=center, ligand="C")


def test_local_checks_do_not_pollute_general_review(tmp_path):
    from crimm_core.adaptors import docking

    system = pr.create_system(DATA / "1ubq.cif.gz", purpose="docking")
    blind = pr.add_missing_atoms(pr.select_receptor(system))
    assert blind.pocket_atoms is None and not blind.review.open
    assert not docking.blind.review(blind).open
    assert [i.kind for i in docking.local.issues(blind)] == ["undefined-pocket"]
    with pytest.raises(pr.NeedsDecision, match="undefined-pocket"):
        pr.export_for_docking(blind, tmp_path, adaptor=docking.local)
    assert not (tmp_path / "receptor.cif").exists()
    assert not blind.review.open
    pr.export_for_docking(blind, tmp_path / "blind")
    assert not (tmp_path / "blind/pose.cif").exists()
    center = system.structure.xyz[0, 0]
    selected = pr.add_missing_atoms(
        pr.select_receptor(system.select_pocket(center=center, define_cavity=False))
    )
    folder = pr.export_for_docking(selected, tmp_path / "local", adaptor=docking.local)
    np.testing.assert_array_equal(np.load(folder / "pocket.npy"), selected.pocket_atoms)
    empty = system.select_pocket(center=[1000, 1000, 1000])
    assert "empty-pocket" in {i.kind for i in docking.local.issues(empty)}
    gap = cc.read(DATA / "1ubq.cif.gz").conformer()
    gap = gap[~gap.mask(seq_id=range(6, 13))]
    incomplete = pr.add_missing_atoms(pr.create_system(gap, "docking"))
    assert {i.kind for i in docking.local.review(incomplete).open} >= {
        "missing-loop",
        "undefined-pocket",
    }


def test_charmm_requires_relaxation_without_modifying_the_system(tmp_path):
    from crimm_core.adaptors import charmm

    prep = pr.create_system(DATA / "1ubq.cif.gz", "md")
    assert not prep.review.open
    assert {f.kind for f in charmm.inputs.issues(prep)} == {"not-relaxed"}
    with pytest.raises(pr.NeedsDecision, match="relax_structure"):
        pr.export_for_charmm(prep, tmp_path)
    assert not (tmp_path / "system.psf").exists()
    assert not prep.review.open


def test_pocket_radius_applies_to_gap_review():
    s = cc.read(DATA / "1ubq.cif.gz").conformer()
    short = s[~s.mask(seq_id=range(6, 13))]
    system = pr.create_system(short, "docking").select_pocket(
        center=(0, 0, 0), radius=100, define_cavity=False
    )
    ready = pr.add_missing_atoms(system)
    assert "missing-loop" in {f.kind for f in ready.review.open}
    with pytest.raises(cc.StructureError):
        ready.select_pocket(center=(0, 0, 0))
