"""PyTorch: a molecular graph as tensors, with or without PyTorch Geometric."""

import numpy as np

from ..elements import ATOMIC_NUMBER
from ..forcefield import System
from ..structure import KINDS_OF_POLYMER
from ..topology import Topology


def graph_arrays(what: Topology | System, *, radius: float | None = None) -> dict[str, np.ndarray]:
    """The graph as NumPy arrays, with an edge in each direction for every bond.

    Atoms: `z` (atomic number), `pos`, `formal_charge`, `residue`, `chain`, `molecule`, and
    `partial_charge` for a system. Edges: `edge_index` of shape (2, n), `bond_order`,
    `aromatic`. Residues: `residue_name`, `polymer`, `segment`. With `radius`,
    `radius_index` has the pairs of atoms within that distance in Angstrom.
    """
    top = what.topology if isinstance(what, System) else what
    s, bonds = top.structure, top.bonds
    a, b = bonds.a.astype(np.int64), bonds.b.astype(np.int64)
    out = {
        "z": np.array([ATOMIC_NUMBER.get(e, 0) for e in s.atoms.element.tolist()], np.int64),
        "pos": s.xyz[0].astype(np.float32),
        "formal_charge": s.atoms.charge.astype(np.int64),
        "residue": s.atoms.residue.astype(np.int64),
        "chain": s.residues.chain[s.atoms.residue].astype(np.int64),
        "molecule": top.molecules.astype(np.int64),
        "edge_index": np.stack([np.r_[a, b], np.r_[b, a]]),
        "bond_order": np.r_[bonds.order, bonds.order].astype(np.int64),
        "aromatic": np.r_[bonds.aromatic, bonds.aromatic],
        "polymer": np.isin(s.residue_kind, KINDS_OF_POLYMER),
        "segment": top.segments.astype(np.int64),
        "residue_name": s.residues.name,
    }
    if isinstance(what, System):
        out["partial_charge"] = what.particles.charge.astype(np.float32)
    if radius is not None:
        from .._native import neighbors

        pairs = neighbors(s.xyz[0], s.xyz[0], radius)
        out["radius_index"] = pairs[pairs[:, 0] != pairs[:, 1]].T.astype(np.int64)
    return out


def to_torch(what: Topology | System, *, radius: float | None = None) -> dict:
    """`graph_arrays` as tensors. Names of residues stay a list of strings.

    For PyTorch Geometric: `torch_geometric.data.Data(**to_torch(topology))`.
    """
    import torch

    arrays = graph_arrays(what, radius=radius)
    names = arrays.pop("residue_name").tolist()
    return {k: torch.from_numpy(np.array(v)) for k, v in arrays.items()} | {"residue_name": names}
