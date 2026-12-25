"""The chemistry of residues: atoms and bonds of every chemical component.

Definitions come from the wwPDB Chemical Component Dictionary (CCD), or from the copy that
an mmCIF file carries for its own components. They say what a residue is chemically and
know nothing about force fields.
"""

import dataclasses
import functools
import importlib.resources
from typing import Self

import numpy as np

from . import cif
from .columns import Columns, offsets, ranges

BOND_ORDERS = {"SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4}


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ComponentEntries(Columns):
    name: np.ndarray  # component id, e.g. MSE
    type: np.ndarray  # chem_comp.type in lower case, e.g. "l-peptide linking"
    parent: np.ndarray  # the standard residue it derives from, e.g. MET; "" if none


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ComponentAtoms(Columns):
    component: np.ndarray  # row of ComponentEntries, ascending
    name: np.ndarray
    element: np.ndarray
    charge: np.ndarray  # formal charge
    leaving: np.ndarray  # leaves when the component is linked to another
    xyz: np.ndarray  # (n, 3) idealized coordinates in Angstrom; NaN if not known


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ComponentBonds(Columns):
    component: np.ndarray  # row of ComponentEntries, ascending
    a: np.ndarray  # atom, counted within the component
    b: np.ndarray
    order: np.ndarray  # 1 to 4; 0 if not known
    aromatic: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class ComponentLibrary:
    entries: ComponentEntries
    atoms: ComponentAtoms
    bonds: ComponentBonds

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def __repr__(self) -> str:
        return f"<ComponentLibrary: {len(self)} components>"

    @functools.cached_property
    def _index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.entries.name.tolist())}

    @functools.cached_property
    def atom_offsets(self) -> np.ndarray:
        return offsets(self.atoms.component, len(self))

    @functools.cached_property
    def bond_offsets(self) -> np.ndarray:
        return offsets(self.bonds.component, len(self))

    def find(self, names) -> np.ndarray:
        """The row of each component name; -1 for a name that is not in the library."""
        distinct, inverse = np.unique(names, return_inverse=True)
        rows = [self._index.get(name, -1) for name in distinct.tolist()]
        return np.array(rows, np.int64)[inverse]

    def take(self, rows) -> Self:
        """The library reduced to some of its components."""
        rows = np.asarray(rows, np.int64)

        def pick(table, starts):
            counts = np.diff(starts)[rows]
            picked = table[ranges(starts[rows], counts)]
            return picked.replace(component=np.repeat(np.arange(len(rows)), counts))

        return type(self)(
            self.entries[rows],
            pick(self.atoms, self.atom_offsets),
            pick(self.bonds, self.bond_offsets),
        )

    def __or__(self, other: Self) -> Self:
        """Both libraries; for a component in both, the definition of the left one."""
        extra = other.take(np.flatnonzero(self.find(other.entries.name) < 0))

        def join(left, right):
            right = right.replace(component=right.component + len(self))
            return type(left).concatenate([left, right])

        return type(self)(
            ComponentEntries.concatenate([self.entries, extra.entries]),
            join(self.atoms, extra.atoms),
            join(self.bonds, extra.bonds),
        )

    @classmethod
    def gather(cls, names, *libraries: Self | None) -> Self:
        """The definitions of the named components, each from the first library that has it.

        This is the one place that sets precedence: definitions given by the caller, then
        the CCD, then those in the file, which may be names without atoms.
        """
        names = np.unique(names)
        picked = cls.empty()
        for library in filter(None, libraries):
            rows = library.find(names)
            picked = picked | library.take(rows[rows >= 0])
        return picked

    @classmethod
    def empty(cls) -> Self:
        return cls.ccd().take([])

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_blocks(cls, blocks) -> Self:
        """Read the chem_comp categories of an mmCIF entry, or of every block of the CCD."""
        names, types, parents, atoms, bonds = [], [], [], [], []
        for block in blocks:
            table = block["chem_comp"]
            base = len(names)
            names += cif.strings(table, "id", "").tolist()
            types += np.char.lower(cif.strings(table, "type", "")).tolist()
            parents += cif.strings(table, "mon_nstd_parent_comp_id", "").tolist()
            row_of = {name: base + i for i, name in enumerate(names[base:])}
            atoms.append(_read_atoms(block["chem_comp_atom"], row_of))
            bonds.append(_read_bonds(block["chem_comp_bond"], row_of))
        entries = ComponentEntries(
            np.array(names, str), np.array(types, str), np.array(parents, str)
        )
        return cls._assemble(entries, atoms, bonds)

    @classmethod
    def _assemble(cls, entries, atoms, bonds) -> Self:
        atoms = [np.concatenate(column) for column in zip(*atoms, strict=True)]
        bonds = [np.concatenate(column) for column in zip(*bonds, strict=True)]
        known = atoms[0] >= 0
        atoms = ComponentAtoms(*(column[known] for column in atoms))
        atoms = atoms[np.argsort(atoms.component, kind="stable")]
        # bonds name their atoms: turn names into positions within the component
        starts = offsets(atoms.component, len(entries))
        position = np.arange(len(atoms)) - starts[atoms.component]
        where = dict(
            zip(
                zip(atoms.component.tolist(), atoms.name.tolist(), strict=True),
                position.tolist(),
                strict=True,
            )
        )
        component, name_a, name_b, order, aromatic = bonds
        ends = [
            np.array(
                [where.get(key, -1) for key in zip(component.tolist(), n.tolist(), strict=True)],
                np.int64,
            )
            for n in (name_a, name_b)
        ]
        table = ComponentBonds(component, *ends, order, aromatic)
        table = table[(table.a >= 0) & (table.b >= 0) & (table.a != table.b)]
        return cls(entries, atoms, table[np.argsort(table.component, kind="stable")])

    def save(self, path) -> None:
        columns = {
            f"{part}.{name}": column
            for part in ("entries", "atoms", "bonds")
            for name, column in getattr(self, part)._columns().items()
        }
        columns["atoms.xyz"] = _pack_xyz(columns["atoms.xyz"])
        np.savez_compressed(path, **columns)

    @classmethod
    def load(cls, path) -> Self:
        with np.load(path) as data:
            parts = {"entries": {}, "atoms": {}, "bonds": {}}
            for key in data.files:
                part, name = key.split(".")
                parts[part][name] = data[key]
        parts["atoms"]["xyz"] = _unpack_xyz(parts["atoms"]["xyz"])
        return cls(
            ComponentEntries(**parts["entries"]),
            ComponentAtoms(**parts["atoms"]),
            ComponentBonds(**parts["bonds"]),
        )

    @classmethod
    @functools.lru_cache(maxsize=1)
    def ccd(cls) -> Self:
        """The bundled Chemical Component Dictionary (built by tools/build_ccd.py)."""
        with importlib.resources.as_file(importlib.resources.files(__package__) / "ccd.npz") as p:
            return cls.load(p)


def _rows(table: cif.Table, row_of: dict[str, int]) -> np.ndarray:
    codes, names = table.codes("comp_id", "")
    return np.array([row_of.get(n, -1) for n in names], np.int64)[codes] if names else codes


def _flags(table: cif.Table, column: str) -> np.ndarray:
    codes, values = table.codes(column, "N")
    return (
        np.array([v.upper() == "Y" for v in values], bool)[codes] if values else codes.astype(bool)
    )


def _read_atoms(table: cif.Table, row_of: dict[str, int]) -> tuple:
    return (
        _rows(table, row_of),
        cif.strings(table, "atom_id", ""),
        normalize_elements(cif.strings(table, "type_symbol", "X")),
        table.ints("charge", 0).astype(np.int8),
        _flags(table, "pdbx_leaving_atom_flag"),
        _read_xyz(table),
    )


def _read_xyz(table: cif.Table) -> np.ndarray:
    """The ideal coordinates; those of the model for components that have none."""

    def columns(pattern):
        return np.stack([table.floats(pattern.format(axis), np.nan) for axis in "xyz"], axis=1)

    ideal, model = columns("pdbx_model_Cartn_{}_ideal"), columns("model_Cartn_{}")
    component, names = table.codes("comp_id", "")
    incomplete = np.zeros(len(names), bool)
    incomplete[component[np.isnan(ideal).any(axis=1)]] = True
    return np.where(incomplete[component][:, None], model, ideal).astype(np.float32)


def _pack_xyz(xyz: np.ndarray) -> np.ndarray:
    """Coordinates as 16-bit integers in units of 0.002 Angstrom; the smallest means NaN."""
    lost = ~(np.abs(xyz) < 65).all(axis=1)
    packed = np.round(np.where(lost[:, None], 0, xyz) * 500).astype(np.int16)
    packed[lost] = np.iinfo(np.int16).min
    return packed


def _unpack_xyz(packed: np.ndarray) -> np.ndarray:
    xyz = packed.astype(np.float32) / 500
    xyz[packed[:, 0] == np.iinfo(np.int16).min] = np.nan
    return xyz


def _read_bonds(table: cif.Table, row_of: dict[str, int]) -> tuple:
    codes, orders = table.codes("value_order", "")
    known = np.array([BOND_ORDERS.get(o.upper(), 0) for o in orders], np.int8)
    return (
        _rows(table, row_of),
        cif.strings(table, "atom_id_1", ""),
        cif.strings(table, "atom_id_2", ""),
        known[codes] if orders else codes.astype(np.int8),
        _flags(table, "pdbx_aromatic_flag"),
    )


def normalize_elements(symbols: np.ndarray) -> np.ndarray:
    """Element symbols as in the periodic table: "FE" becomes "Fe"."""
    return np.char.capitalize(symbols) if len(symbols) else symbols
