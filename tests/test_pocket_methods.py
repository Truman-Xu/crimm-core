"""Cavity methods, external ranked pockets and local-only coverage checks."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from conftest import DATA
from crimm_core.adaptors import docking
from crimm_core.errors import StructureError
from crimm_core.procedures import create_system


@pytest.fixture
def site():
    system = create_system(DATA / "4jqh.cif.gz", "docking", assembly=None)
    return system.select_pocket(ligand="C", define_cavity=False)


def test_new_methods(site):
    from crimm_core.cavity import detect_cavity

    seeds = site.pose.xyz[0]
    with pytest.raises(ValueError, match="method"):
        detect_cavity(site.receptor, seeds, method="single")
    assert len(detect_cavity(site.receptor, seeds, method="multi"))
    np.testing.assert_array_equal(
        detect_cavity(site.receptor, seeds), detect_cavity(site.receptor, seeds, method="adaptive")
    )
    center = seeds.mean(0)
    np.testing.assert_array_equal(
        detect_cavity(site.receptor, center), detect_cavity(site.receptor, center, method="probe")
    )
    assert site.select_pocket(center=center).cavity_method == "probe"
    prep = create_system(DATA / "4jqh.cif.gz", "docking", assembly=None)
    assert prep.select_pocket(ligand="C").cavity_method == "adaptive"
    with pytest.raises(ValueError, match="method"):
        prep.select_pocket(ligand="C", method="single")
    for method in ("adaptive", "probe"):
        selected = site.select_pocket(center=seeds.mean(0), method=method)
        assert selected.cavity_method == method and len(selected.cavity)
        assert not selected.cavity.flags.writeable
        assert not site.select_pocket(center=(1000, 1000, 1000), method=method).pocket_atoms.any()
    with pytest.raises(ValueError, match="method"):
        detect_cavity(site.receptor, seeds, method="typo")


def test_bottleneck_keeps_seeded_chambers_and_wide_passages():
    from crimm_core.cavity import _split_necks

    void = np.zeros((27, 13, 13), bool)
    void[2:10, 2:11, 2:11] = True
    void[17:25, 2:11, 2:11] = True
    void[10:17, 6, 6] = True
    seeds = np.ravel_multi_index(([4, 20], [6, 6], [6, 6]), void.shape)
    kept = _split_necks(void, seeds[:1])
    assert kept[2:10, 2:11, 2:11].all()
    assert not kept[17:].any()
    np.testing.assert_array_equal(_split_necks(void, seeds), void)
    # The protected neighborhood reaches both sides for a seed in the neck.
    middle = np.ravel_multi_index(([13], [6], [6]), void.shape)
    np.testing.assert_array_equal(_split_necks(void, middle), void)
    void[10:17, 4:9, 4:9] = True
    np.testing.assert_array_equal(_split_necks(void, seeds[:1]), void)


def test_coverage_check_is_local(site):
    poor = replace(site, cavity=site.pose.xyz[0, :1])
    assert poor.cavity_coverage < 0.5
    assert "poor-cavity-coverage" in {i.kind for i in docking.local.review(poor).open}
    assert "poor-cavity-coverage" not in {i.kind for i in docking.blind.issues(poor)}
    assert not poor.review.open
    from crimm_core.procedures import decide

    approved = decide(poor, {"poor-cavity-coverage": "accept"})
    assert "poor-cavity-coverage" not in {i.kind for i in docking.local.review(approved).open}


def test_touching_pqr_coordinates(tmp_path):
    from crimm_core.adaptors import fpocket

    (tmp_path / "pockets").mkdir()
    (tmp_path / "test_info.txt").write_text(
        "Pocket 1 :\nScore : 0.2\nDruggability Score : 0.1\n"
        "Number of Alpha Spheres : 1\nVolume : 45\n"
    )
    path = tmp_path / "pockets/pocket1_vert.pqr"
    path.write_text("ATOM      1    O STP     1     209.510-123.701  -6.530    0.00     3.91\n")
    (model,) = fpocket.read(tmp_path)
    np.testing.assert_allclose(model.points, [[209.51, -123.701, -6.53]])
    path.write_text("ATOM      1    O STP\n")
    with pytest.raises(StructureError):
        fpocket.read(tmp_path)


def test_unavailable_program(site):
    from crimm_core.adaptors import fpocket

    with pytest.raises(StructureError, match="fpocket"):
        fpocket.predict(site.receptor, program="not-installed-fpocket-binary")


@pytest.mark.skipif(not shutil.which("fpocket"), reason="optional fpocket binary")
def test_ranked_models(site, tmp_path):
    from crimm_core.adaptors import fpocket

    models = fpocket.predict(site.receptor, directory=tmp_path)
    assert models and models[0].rank == 1
    first = models[0]
    assert len(first.points) == len(first.radii) and (first.radii > 0).all()
    assert np.isfinite([first.score, first.druggability, first.volume]).all()
    assert not first.points.flags.writeable
    restored = fpocket.read(tmp_path / "receptor_out")
    np.testing.assert_array_equal(first.points, restored[0].points)
    pocket = site.select_pocket(model=first, radius=5)
    assert pocket.cavity_method == "fpocket" and pocket.pocket_atoms.any()
    assert fpocket.nearest(models, first.points[0]) is first
    assert fpocket.nearest(models, [1000, 1000, 1000]) is None
