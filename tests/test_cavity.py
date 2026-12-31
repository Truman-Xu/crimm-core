import numpy as np
import pytest
from conftest import DATA
from crimm_core.procedures import create_system, select_receptor


def test_cutoff_is_from_cavity_not_seed():
    prep = create_system(DATA / "4jqh.cif.gz", "docking", assembly=None)
    pocket = prep.select_pocket(ligand="C", radius=4)
    xyz = pocket.receptor.xyz[0]
    grid = pocket.cavity
    assert len(grid) > 1 and not grid.flags.writeable
    direct = prep.select_pocket(ligand="C", radius=4, define_cavity=False)
    assert direct.cavity is None
    assert (pocket.pocket_atoms & ~direct.pocket_atoms).any()
    for rows in np.array_split(np.arange(len(xyz)), 40):
        dist = np.linalg.norm(xyz[rows, None] - grid, axis=2)
        np.testing.assert_array_equal(pocket.pocket_atoms[rows], dist.min(axis=1) <= 4)
    center = pocket.select_pocket(center=grid[0], radius=4)
    assert len(center.cavity) > 0
    assert not prep.select_pocket(center=(1000, 1000, 1000)).pocket_atoms.any()


def test_view_highlights_pocket_atoms_only():
    pytest.importorskip("py3Dmol")
    from crimm_core.viewer import view

    prep = create_system(DATA / "4jqh.cif.gz", "docking", assembly=None)
    pocket = select_receptor(prep.select_pocket(ligand="C", radius=4))
    html = view(pocket, highlight_pocket=True)._make_html()
    assert "#E64B35" in html
    assert str(np.flatnonzero(pocket.pocket_atoms).tolist()) in html
