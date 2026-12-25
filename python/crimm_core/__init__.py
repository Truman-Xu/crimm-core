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
from .mmcif import read
from .structure import Structure, concatenate
from .topology import Topology

__version__ = version("crimm-core")
__all__ = [
    "CifError",
    "ComponentLibrary",
    "CrimmError",
    "Issue",
    "Structure",
    "StructureError",
    "Topology",
    "concatenate",
    "read",
]
