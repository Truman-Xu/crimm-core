"""Receptor mmCIF export for blind and pocket-directed docking, not engine atom typing."""

import numpy as np

from ..review import DECISION, STOP, Finding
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


def _coverage(prep):
    fraction = prep.cavity_coverage
    if fraction is None or not len(prep.cavity) or fraction >= 0.5:
        return None
    kind = "poor-cavity-coverage"
    return Finding(
        kind,
        "docking",
        f"{fraction:.1%} of pose atoms within 2 A of cavity samples",
        DECISION,
        ("accept",),
        prep.review.choice(kind, "docking"),
    )


blind = Adaptor("blind", "docking", (_receptor,))
local = Adaptor("local", "docking", (*blind.filters, _pocket, _coverage))


def write_inputs(prep, folder):
    """Write checked geometry. The pocket mask indexes the rows of receptor.cif."""
    write_cif(prep.topology, folder / "receptor.cif")
    if prep.pose is not None:
        write_cif(prep.pose, folder / "pose.cif")
    if prep.cavity is not None:
        np.save(folder / "cavity.npy", prep.cavity)
    if prep.pocket_model is not None:
        np.save(folder / "alpha_radii.npy", prep.pocket_model.radii)
    mask = prep.pocket_atoms
    if mask is not None:
        np.save(folder / "pocket.npy", mask)
