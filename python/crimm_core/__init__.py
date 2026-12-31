"""Biomolecular structures as flat arrays, with their chemistry.

>>> import crimm_core as cc
>>> s = cc.read("1abc.cif")            # everything in the file
>>> s = s.assembly("1").conformer()    # one biological unit, one location per atom
>>> top = s.topology()                 # bonds, angles, dihedrals, breaks, missing atoms
"""

from importlib.metadata import version

from .cif import CifError
from .components import ComponentLibrary
from .errors import CrimmError, Issue, StructureError
from .forcefield import ForceField, System
from .minimize import Minimized, Restraint, minimize
from .mmcif import fetch, read
from .prepare import Plan, prepare
from .structure import Structure, concatenate
from .topology import Topology
from .write import write_cif, write_pdb

__version__ = version("crimm-core")
__all__ = [
    "CifError",
    "ComponentLibrary",
    "CrimmError",
    "ForceField",
    "Issue",
    "Minimized",
    "Plan",
    "Restraint",
    "Structure",
    "StructureError",
    "System",
    "Topology",
    "concatenate",
    "fetch",
    "minimize",
    "prepare",
    "read",
    "write_cif",
    "write_pdb",
]
