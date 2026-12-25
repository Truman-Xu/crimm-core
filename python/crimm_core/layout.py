"""Residues laid over the definitions of their components."""

import numpy as np

from .components import ComponentLibrary
from .structure import Structure

HYDROGENS = ("H", "D")


class Layout:
    """Every residue laid over its definition: one slot for each defined atom, holding the
    row of the atom or -1. Bonds and missing atoms are then lookups."""

    def __init__(self, s: Structure, library: ComponentLibrary):
        self.library = library
        self.component = library.find(s.residues.name)
        n_defined = np.diff(library.atom_offsets)
        self.undefined = np.flatnonzero(self.component < 0)
        self.count = np.where(self.component >= 0, n_defined[self.component], 0)
        self.base = np.cumsum(self.count) - self.count
        self.atom = np.full(int(self.count.sum()), -1, np.int64)

        position = self._positions(s)
        found = position >= 0
        self.atom[self.base[s.atoms.residue[found]] + position[found]] = np.flatnonzero(found)
        defined = self.component[s.atoms.residue] >= 0
        self.unexpected = np.flatnonzero(defined & ~found)

    def _positions(self, s: Structure) -> np.ndarray:
        """Where each atom stands in its component's definition; -1 if it does not."""
        defined = self.library.atoms
        names, code = np.unique(np.concatenate([defined.name, s.atoms.name]), return_inverse=True)
        n, span = len(defined), len(names)
        keys = defined.component.astype(np.int64) * span + code[:n]
        order = np.argsort(keys, kind="stable")
        component = self.component[s.atoms.residue]
        wanted = component * span + code[n:]
        at = np.searchsorted(keys[order], wanted)
        at = order[np.minimum(at, n - 1)] if n else np.zeros(len(wanted), np.int64)
        if n == 0:
            return np.full(len(wanted), -1)
        hit = (component >= 0) & (keys[at] == wanted)
        return np.where(hit, at - self.library.atom_offsets[component], -1)


def lay_out(s: Structure, components: ComponentLibrary | None) -> "Layout":
    """Match the residues to their definitions.

    The CCD goes before the file's own definitions, which lack charges and leaving atoms.
    But the CCD may have renamed atoms since the entry was written (QPJ in 7RBI), so a
    component whose atoms it does not know is taken from the file.
    """
    library = ComponentLibrary.gather(
        s.residues.name, components, ComponentLibrary.ccd(), s.components
    )
    slots = Layout(s, library)
    strange = slots.unexpected[~np.isin(s.atoms.element[slots.unexpected], HYDROGENS)]
    if len(strange) == 0:
        return slots
    own = ComponentLibrary.gather(s.residues.name[s.atoms.residue[strange]], s.components)
    own = own.take(np.flatnonzero(np.diff(own.atom_offsets) > 0))
    if len(own) == 0:
        return slots
    other = Layout(s, own | library)
    return other if len(other.unexpected) < len(slots.unexpected) else slots
