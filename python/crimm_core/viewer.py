"""Look at structures in a notebook, with py3Dmol.

    from crimm_core.viewer import view
    view(topology, highlight=topology.undefined)

Returns an ordinary `py3Dmol.view`, to which styles, labels and surfaces can be added.
Chains are selected there by `chain`, which is `structure.chains.id`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from .errors import StructureError
from .forcefield import System
from .layout import HYDROGENS
from .structure import KINDS_OF_POLYMER, Structure
from .topology import Topology
from .write import atom_site

if TYPE_CHECKING:
    from .procedures import Preparation

# Distinguishable with the common forms of colour blindness (Okabe and Ito).
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999")
MOST_ATOMS = 150_000
HIGHLIGHT = "magentaCarbon"


def view(
    what: Structure | Topology | System | Preparation,
    *,
    color="chain",
    highlight=None,
    highlight_pocket: bool = False,
    label: bool = True,
    water: bool = False,
    hydrogens: bool = False,
    sticks: bool = False,
    zoom=None,
    size: tuple[int, int] = (760, 460),
):
    """Show the first model.

    Parameters
    ----------
    color
        "chain", "segment" (unbroken stretches; needs a topology), or a number for each
        atom, such as `system.particles.charge`: blue is high, red is low, white is zero.
    highlight
        Residue rows, or a mask, to draw as thick magenta sticks; `label` adds their names.
    highlight_pocket
        For a docking Preparation, show selected atoms as orange-red spheres and zoom to them.
        Hidden water and hydrogen atoms stay hidden. No residue expansion.
    sticks
        Draw all atoms of polymers as well as the cartoon.
    zoom
        Residue rows to fill the picture with.
    """
    import py3Dmol

    from .procedures import Preparation

    pocket = None
    if highlight_pocket:
        if not isinstance(what, Preparation) or what.site is None:
            raise StructureError("give view a preparation with select_pocket applied")
        pocket = what.pocket_atoms
    if isinstance(what, Preparation):
        what = what.topology if what.topology is not None else what.structure
    top = what.topology if isinstance(what, System) else what
    s = top.structure if isinstance(top, Topology) else top
    if len(s) > MOST_ATOMS:
        raise StructureError(
            f"{len(s)} atoms are too many for a browser; show a part, such as "
            'structure[structure.mask(atom=("CA", "P"))]'
        )
    values = None if isinstance(color, str) else np.asarray(color, float)
    if values is None and color not in ("chain", "segment"):
        raise ValueError(f"color must be 'chain', 'segment' or an array, not {color!r}")
    by_segment = values is None and color == "segment"
    if by_segment and not isinstance(top, Topology):
        raise ValueError("segments are part of a topology; give view(structure.topology())")

    canvas = py3Dmol.view(width=size[0], height=size[1])
    shown = _shown(s, water, hydrogens)
    # 3Dmol numbers the atoms it is given from 0, whatever their ids
    serial = np.cumsum(shown) - 1
    part = dataclasses.replace(s, xyz=s.xyz[:1])[shown]
    canvas.addModel(_as_text(part, None if values is None else values[shown]), "cif")
    if values is not None:
        canvas.setBackgroundColor("#d9d9d9")  # so that white, which is zero, can be seen
    chain = s.residues.chain[s.atoms.residue]
    group = top.segments[s.atoms.residue] if by_segment else np.zeros(len(s), np.int64)
    marked = np.isin(s.atoms.residue, _rows(highlight)) if highlight is not None else group < 0
    kinds = s.entities.kind[s.chains.entity]
    for row, part in np.unique(np.stack([chain, group], axis=1), axis=0).tolist():
        number = part if by_segment else row
        style = _style(str(kinds[row]), PALETTE[number % len(PALETTE)], values, sticks)
        here = (chain == row) & (group == part)
        whole = not by_segment and not marked[here].any()
        rest = (
            {"chain": str(s.chains.id[row])}
            if whole
            else {"serial": serial[here & ~marked & shown].tolist()}
        )
        canvas.setStyle(rest, style)
        if (here & marked & shown).any():
            thick = {"stick": {"radius": 0.3, "colorscheme": HIGHLIGHT}}
            canvas.setStyle({"serial": serial[here & marked & shown].tolist()}, style | thick)
    if label and highlight is not None:
        _add_labels(canvas, s, _rows(highlight))
    if pocket is not None:
        selected = serial[pocket & shown].tolist()
        if not selected:
            raise StructureError("no visible pocket atoms; check the selection and display options")
        canvas.addStyle({"serial": selected}, {"sphere": {"scale": 0.38, "color": "#E64B35"}})
    if zoom is not None:
        canvas.zoomTo({"serial": serial[np.isin(s.atoms.residue, _rows(zoom)) & shown].tolist()})
    elif pocket is not None:
        canvas.zoomTo({"serial": selected})
    else:
        canvas.zoomTo()
    return canvas


def _style(kind: str, color: str, values, sticks: bool) -> dict:
    if values is not None:
        # the largest tenth of the values all get the full colour
        limit = float(np.percentile(np.abs(values), 90)) or 1.0
        by_value = {"prop": "b", "gradient": "rwb", "min": -limit, "max": limit}
        return {"stick": {"radius": 0.16, "colorscheme": by_value}}
    if kind in KINDS_OF_POLYMER:
        style = {"cartoon": {"color": color}}
        return style | {"stick": {"radius": 0.12, "color": color}} if sticks else style
    if kind == "water":
        return {"sphere": {"radius": 0.3, "color": "#CC3311"}}
    if kind == "ion":
        return {"sphere": {"scale": 0.5}}
    return {"stick": {"radius": 0.2, "colorscheme": "greenCarbon"}}


def _shown(s: Structure, water: bool, hydrogens: bool) -> np.ndarray:
    shown = ~np.isnan(s.xyz[0][:, 0])
    if not water:
        shown &= (s.residue_kind != "water")[s.atoms.residue]
    if not hydrogens:
        shown &= ~np.isin(s.atoms.element, HYDROGENS)
    return shown


def _as_text(s: Structure, values) -> str:
    """The structure as mmCIF, with chain ids that are unique, and `values` as B factors."""
    chains = s.chains.replace(auth_id=s.chains.id)
    atoms = s.atoms if values is None else s.atoms.replace(b_iso=values)
    return "data_view\n" + atom_site(dataclasses.replace(s, chains=chains, atoms=atoms))


def _rows(selection) -> np.ndarray:
    selection = np.atleast_1d(selection)
    return np.flatnonzero(selection) if selection.dtype == bool else selection


def _add_labels(canvas, s: Structure, rows) -> None:
    for row in rows.tolist():
        x, y, z = np.nanmean(s.xyz[0][s.atoms.residue == row], axis=0).tolist()
        look = {"position": {"x": x, "y": y, "z": z}, "fontSize": 11, "backgroundOpacity": 0.6}
        canvas.addLabel(s.label(row), look)
