"""The structure: flat tables of atoms, residues and chains, linked by row index.

    atoms.residue -> residues.chain -> chains.entity -> entities

Rows are grouped, so the atoms of a residue and the residues of a chain are contiguous.
Structures are values: tables are read-only and every operation returns a new structure.
"""

import dataclasses
import functools
from typing import Self

import numpy as np

from ._native import neighbors
from .columns import Columns, offsets, ranges
from .components import ComponentLibrary
from .errors import Issue, StructureError

ON_AXIS = 1.0  # Angstrom; symmetry copies of one molecule closer than this are the same molecule


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Atoms(Columns):
    name: np.ndarray
    element: np.ndarray  # periodic table spelling: "C", "Fe"
    altloc: np.ndarray  # "" for an atom with one location
    residue: np.ndarray  # row of Residues, ascending
    occupancy: np.ndarray
    b_iso: np.ndarray
    charge: np.ndarray  # formal charge as deposited
    serial: np.ndarray  # atom_site.id


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Residues(Columns):
    name: np.ndarray  # chemical component, e.g. "ALA"
    chain: np.ndarray  # row of Chains, ascending
    seq_id: np.ndarray  # position in the entity's sequence from 1; 0 outside polymers
    auth_seq_id: np.ndarray  # the authors' number
    ins_code: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Chains(Columns):
    id: np.ndarray  # label_asym_id, unique; copies made by an assembly are "A-2", "A-3"
    auth_id: np.ndarray  # the authors' chain, shared by a polymer and its ligands
    entity: np.ndarray  # row of Entities


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Entities(Columns):
    id: np.ndarray
    kind: np.ndarray  # protein, dna, rna, hybrid, pna, polymer, glycan, ligand, ion, water
    polymer_type: np.ndarray  # entity_poly.type; "" for the others
    description: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Sequences(Columns):
    """The deposited sequences. Two rows share a seq_id where the sample is a mixture."""

    entity: np.ndarray  # row of Entities
    seq_id: np.ndarray
    name: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Links(Columns):
    """Connections stated in the file (struct_conn), as pairs of atom rows."""

    a: np.ndarray
    b: np.ndarray
    kind: np.ndarray  # covale, disulf, metalc, hydrog, ...
    in_place: np.ndarray  # False if one end is a symmetry copy


@dataclasses.dataclass(frozen=True)
class Cell:
    lengths: tuple[float, float, float]
    angles: tuple[float, float, float]
    space_group: str


@dataclasses.dataclass(frozen=True, eq=False)
class Assembly:
    """A biological assembly: which chains to copy with which operators."""

    id: str
    details: str
    # (chain ids, rotations of shape (n, 3, 3), translations of shape (n, 3))
    generators: tuple[tuple[tuple[str, ...], np.ndarray, np.ndarray], ...]


@dataclasses.dataclass(frozen=True)
class Info:
    id: str = ""
    title: str = ""
    method: str = ""
    resolution: float | None = None
    deposited: str = ""


KINDS_OF_POLYMER = ("protein", "dna", "rna", "hybrid", "pna", "polymer")


@dataclasses.dataclass(frozen=True, eq=False)
class Structure:
    atoms: Atoms
    residues: Residues
    chains: Chains
    entities: Entities
    sequences: Sequences
    xyz: np.ndarray  # (models, atoms, 3) in Angstrom; NaN where a model lacks the atom
    links: Links
    components: ComponentLibrary  # chemistry carried by the file itself
    cell: Cell | None = None
    assemblies: tuple[Assembly, ...] = ()
    info: Info = Info()
    issues: tuple[Issue, ...] = ()

    def __post_init__(self):
        xyz = np.asarray(self.xyz, np.float64)
        if xyz.ndim != 3 or xyz.shape[1:] != (len(self.atoms), 3):
            raise ValueError(f"xyz has shape {xyz.shape} for {len(self.atoms)} atoms")
        if xyz.flags.writeable:
            xyz = xyz.view()
            xyz.flags.writeable = False
        object.__setattr__(self, "xyz", xyz)

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:
        kinds, counts = np.unique(self.entities.kind[self.chains.entity], return_counts=True)
        chains = ", ".join(f"{n} {k}" for k, n in zip(kinds.tolist(), counts, strict=True))
        models = f", {self.n_models} models" if self.n_models > 1 else ""
        name = self.info.id or "unnamed"
        return (
            f"<Structure {name}: {len(self)} atoms, {len(self.residues)} residues, "
            f"{len(self.chains)} chains ({chains}){models}>"
        )

    # ------------------------------------------------------------------- navigation

    @property
    def n_models(self) -> int:
        return len(self.xyz)

    @functools.cached_property
    def atom_offsets(self) -> np.ndarray:
        """The atoms of residue r are atom_offsets[r]:atom_offsets[r + 1]."""
        return offsets(self.atoms.residue, len(self.residues))

    @functools.cached_property
    def residue_offsets(self) -> np.ndarray:
        """The residues of chain c are residue_offsets[c]:residue_offsets[c + 1]."""
        return offsets(self.residues.chain, len(self.chains))

    @functools.cached_property
    def residue_kind(self) -> np.ndarray:
        return self.entities.kind[self.chains.entity[self.residues.chain]]

    @property
    def has_altlocs(self) -> bool:
        return bool((self.atoms.altloc != "").any())

    def label(self, residue: int) -> str:
        """A residue as people name it: chain, component, number, insertion code."""
        r, chain = self.residues, self.residues.chain[residue]
        number = f"{r.auth_seq_id[residue]}{r.ins_code[residue]}"
        return f"{self.chains.auth_id[chain]}/{r.name[residue]}{number} ({self.chains.id[chain]})"

    # -------------------------------------------------------------------- selection

    def mask(self, **criteria) -> np.ndarray:
        """Atoms that meet every criterion, as a boolean mask.

        Criteria: `atom`, `element`, `altloc`; `residue`, `seq_id`, `auth_seq_id`;
        `chain`, `auth_chain`, `kind`. A value is one item or a collection of them:

            s[s.mask(kind="protein", atom=("N", "CA", "C"))]
        """
        chain = self.residues.chain
        columns = {
            "atom": (self.atoms.name, "atom"),
            "element": (self.atoms.element, "atom"),
            "altloc": (self.atoms.altloc, "atom"),
            "residue": (self.residues.name, "residue"),
            "seq_id": (self.residues.seq_id, "residue"),
            "auth_seq_id": (self.residues.auth_seq_id, "residue"),
            "chain": (self.chains.id, "chain"),
            "auth_chain": (self.chains.auth_id, "chain"),
            "kind": (self.entities.kind[self.chains.entity], "chain"),
        }
        keep = np.ones(len(self), bool)
        for name, wanted in criteria.items():
            if name not in columns:
                raise TypeError(f"unknown criterion {name!r}; use one of {', '.join(columns)}")
            column, level = columns[name]
            single = isinstance(wanted, str) or not hasattr(wanted, "__iter__")
            hit = np.isin(column, [wanted] if single else list(wanted))
            if level == "chain":
                hit = hit[chain]
            keep &= hit if level == "atom" else hit[self.atoms.residue]
        return keep

    def __getitem__(self, atoms) -> Self:
        """The structure reduced to a mask or an index array of atoms, in file order.

        Residues and chains left without atoms are dropped, and so are links with a lost
        end. Entities and sequences stay, so missing residues can still be told.
        """
        keep = np.zeros(len(self), bool)
        keep[atoms] = True
        if keep.all():
            return self
        kept_residues, residue = np.unique(self.atoms.residue[keep], return_inverse=True)
        residues = self.residues[kept_residues]
        kept_chains, chain = np.unique(residues.chain, return_inverse=True)
        new_row = np.cumsum(keep) - 1
        links = self.links[keep[self.links.a] & keep[self.links.b]]
        return dataclasses.replace(
            self,
            atoms=self.atoms[keep].replace(residue=residue),
            residues=residues.replace(chain=chain),
            chains=self.chains[kept_chains],
            xyz=self.xyz[:, keep],
            links=links.replace(a=new_row[links.a], b=new_row[links.b]),
        )

    def residue_indices(self, atoms) -> np.ndarray:
        """Unique residue rows containing atoms selected by a mask or row indices."""
        return np.unique(self.atoms.residue[atoms])

    def whole_residues(self, atoms) -> np.ndarray:
        """Atom mask expanded to all atoms of every touched residue, including other chains."""
        return np.isin(self.atoms.residue, self.residue_indices(atoms))

    def select(self, **criteria) -> Self:
        """The structure reduced to the atoms that meet every criterion; see `mask`."""
        return self[self.mask(**criteria)]

    def model(self, index: int) -> Self:
        """One model of an ensemble, without the atoms it lacks."""
        xyz = self.xyz[index]
        single = dataclasses.replace(self, xyz=xyz[None])
        return single[~np.isnan(xyz[:, 0])]

    # ---------------------------------------------------------------- transformation

    def with_xyz(self, xyz) -> Self:
        xyz = np.asarray(xyz, np.float64)
        return dataclasses.replace(self, xyz=xyz[None] if xyz.ndim == 2 else xyz)

    def with_issues(self, *issues: Issue) -> Self:
        return dataclasses.replace(self, issues=self.issues + issues)

    def conformer(self, altloc: str = "occupancy") -> Self:
        """One location for every atom and one residue at every position.

        `altloc` is "occupancy", "first" or a label such as "B"; see
        `crimm_core.conformers.select_conformer`.
        """
        from .conformers import select_conformer

        return select_conformer(self, altloc)

    def assembly(self, id: str = "1") -> Self:
        """The biological assembly `id`, built by applying its symmetry operators.

        An ion, water or ligand on a symmetry axis is copied onto itself; it is kept once, and
        `issues` says how many copies were left out.
        """
        found = next((a for a in self.assemblies if a.id == str(id)), None)
        if found is None:
            known = ", ".join(a.id for a in self.assemblies) or "none"
            raise StructureError(f"no assembly {id!r} in {self.info.id}; it has: {known}")
        copies, seen, source = [], {}, []
        for chain_ids, rotations, translations in found.generators:
            wanted = self.mask(chain=chain_ids)
            part = self[wanted]
            if len(part) == 0:
                continue
            rows = np.unique(self.atoms.residue[wanted])
            for rotation, translation in zip(rotations, translations, strict=True):
                source.append(rows)
                names = []
                for name in part.chains.id.tolist():
                    seen[name] = seen.get(name, 0) + 1
                    names.append(name if seen[name] == 1 else f"{name}-{seen[name]}")
                copies.append(
                    dataclasses.replace(
                        part,
                        chains=part.chains.replace(id=np.array(names)),
                        xyz=part.xyz @ rotation.T + translation,
                    )
                )
        if not copies:
            raise StructureError(f"assembly {id!r} uses no chain of this structure")
        whole = dataclasses.replace(concatenate(copies), assemblies=())
        return _without_repeats(whole, np.concatenate(source))

    def topology(self, components: ComponentLibrary | None = None):
        """Bonds, angles, dihedrals and what is missing; see `crimm_core.topology`."""
        from .topology import build_topology

        return build_topology(self, components)

    # --------------------------------------------------------------------- sequence

    @functools.cached_property
    def unobserved(self) -> Residues:
        """Residues of the polymer sequences that have no atom in this structure.

        As a `Residues` table; their auth_seq_id is not known and given as 0.
        """
        r, seq = self.residues, self.sequences
        span = int(max(seq.seq_id.max(initial=0), r.seq_id.max(initial=0))) + 1
        polymer = r.seq_id > 0
        present = np.unique(r.chain[polymer].astype(np.int64) * span + r.seq_id[polymer])
        starts = offsets(seq.entity, len(self.entities))
        entity = self.chains.entity
        counts = np.diff(starts)[entity]
        rows = seq[ranges(starts[entity], counts)]
        chain = np.repeat(np.arange(len(self.chains)), counts)
        absent = ~np.isin(chain.astype(np.int64) * span + rows.seq_id, present)
        n = int(absent.sum())
        return Residues(
            name=rows.name[absent],
            chain=chain[absent],
            seq_id=rows.seq_id[absent],
            auth_seq_id=np.zeros(n, np.int64),
            ins_code=np.full(n, ""),
        )


def _without_repeats(s: Structure, source: np.ndarray) -> Structure:
    """An assembly without the copies of a molecule that lie on the molecule itself. `source`
    has the original row of each residue."""
    single = np.flatnonzero(s.residues.seq_id[s.atoms.residue] == 0)
    xyz = s.xyz[0][single]
    pairs = s.atoms.residue[single[neighbors(xyz, xyz, ON_AXIS)]]
    first, second = pairs[(pairs[:, 0] < pairs[:, 1])].T
    repeated = np.unique(second[source[first] == source[second]])
    if len(repeated) == 0:
        return s
    issue = Issue("on-axis", "copies of molecules on a symmetry axis left out", len(repeated))
    return s[~np.isin(s.atoms.residue, repeated)].with_issues(issue)


def concatenate(structures) -> Structure:
    """Put structures side by side. Chain ids must be distinct, models equal in number."""
    structures = list(structures)
    first = structures[0]
    entity_shift, entities, sequences = _merge_entities(structures)
    n_atoms = np.cumsum([0] + [len(s.atoms) for s in structures])
    n_residues = np.cumsum([0] + [len(s.residues) for s in structures])
    n_chains = np.cumsum([0] + [len(s.chains) for s in structures])
    chains = Chains.concatenate(
        s.chains.replace(entity=s.chains.entity + shift)
        for s, shift in zip(structures, entity_shift, strict=True)
    )
    if len(np.unique(chains.id)) < len(chains):
        raise StructureError("chain ids repeat; rename the chains before joining structures")
    components = first.components
    for s in structures[1:]:
        if s.components is not first.components:
            components = components | s.components
    return dataclasses.replace(
        first,
        atoms=Atoms.concatenate(
            s.atoms.replace(residue=s.atoms.residue + n)
            for s, n in zip(structures, n_residues, strict=False)
        ),
        residues=Residues.concatenate(
            s.residues.replace(chain=s.residues.chain + n)
            for s, n in zip(structures, n_chains, strict=False)
        ),
        chains=chains,
        entities=entities,
        sequences=sequences,
        xyz=np.concatenate([s.xyz for s in structures], axis=1),
        links=Links.concatenate(
            s.links.replace(a=s.links.a + n, b=s.links.b + n)
            for s, n in zip(structures, n_atoms, strict=False)
        ),
        components=components,
    )


def _merge_entities(structures):
    """Entity tables of the parts, stored once when the parts share them."""
    shifts, tables, sequences, seen = [], [], [], {}
    total = 0
    for s in structures:
        if id(s.entities) not in seen:
            seen[id(s.entities)] = total
            tables.append(s.entities)
            sequences.append(s.sequences.replace(entity=s.sequences.entity + total))
            total += len(s.entities)
        shifts.append(seen[id(s.entities)])
    if len(tables) == 1:
        return shifts, tables[0], sequences[0]
    return shifts, Entities.concatenate(tables), Sequences.concatenate(sequences)
