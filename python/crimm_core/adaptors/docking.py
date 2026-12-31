"""Receptor mmCIF export for blind and pocket-directed docking, not engine atom typing."""

import numpy as np

from ..review import STOP, Finding
from ..write import write_cif
from . import Adaptor


def _receptor(prep):
    if prep.topology is None:
        return Finding("missing-receptor", "docking", "call add_missing_atoms first", STOP)
    if not len(prep.receptor):
        return Finding("empty-receptor", "docking", "select a nonempty receptor", STOP)
    return None


def _pocket(prep):
    mask = prep.pocket_atoms
    if mask is None:
        return Finding("undefined-pocket", "docking", "call select_pocket before repair", STOP)
    if not mask.any():
        return Finding("empty-pocket", "docking", "check the center and radius", STOP)
    return None


blind = Adaptor("blind", "docking", (_receptor,))
local = Adaptor("local", "docking", (*blind.filters, _pocket))


def write_inputs(prep, folder):
    """Write checked geometry. The pocket mask indexes the rows of receptor.cif."""
    write_cif(prep.topology, folder / "receptor.cif")
    if prep.pose is not None:
        write_cif(prep.pose, folder / "pose.cif")
    if prep.cavity is not None:
        np.save(folder / "cavity.npy", prep.cavity)
    mask = prep.pocket_atoms
    if mask is not None:
        np.save(folder / "pocket.npy", mask)
