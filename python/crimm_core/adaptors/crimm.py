"""crimm: a topology as crimm's own `Structure` of models, chains, residues and atoms.

crimm derives bonds, angles and dihedrals from CHARMM's definitions whenever it generates
topology, so those of crimm-core are not passed on. It gets what it cannot derive: the full
sequences, the assembly, one location per atom, and the links between residues.
"""

import dataclasses
import re

import numpy as np

from ..columns import offsets
from ..errors import StructureError
from ..structure import KINDS_OF_POLYMER, Structure
from ..topology import Topology

# crimm keeps links in the categories of struct_conn.
LINK_CATEGORY = {"disulfide": "disulf", "link": "covale"}

AMINO_ACIDS = dict(
    zip(
        [
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        ],
        "ARNDCQEGHILKMFPSTWYV",
        strict=True,
    )
)
NUCLEOTIDES = {"A": "A", "C": "C", "G": "G", "U": "U", "I": "I", "N": "N"}
NUCLEOTIDES |= {"DA": "A", "DC": "C", "DG": "G", "DT": "T", "DU": "U", "DI": "I", "DN": "N"}
LETTERS = AMINO_ACIDS | NUCLEOTIDES
# Polymer residues that the archive writes as ATOM; any other is a HETATM, which crimm marks.
STANDARD = LETTERS.keys() | {"UNK"}


@dataclasses.dataclass(frozen=True)
class _Sequence:
    reported: list[tuple[int, str]]  # (position, component) of every residue of the sample
    missing: list[tuple[int, str]]
    letters: str  # one per residue: X where a component derives from no standard residue
    deposited: str  # the same, with (MSE) for a modified residue


def to_crimm(topology: Topology):
    """Build a `crimm.StructEntities.Structure` with every model of the structure.

    Chains have their label_asym_id. crimm's segment ids allow only letters there, so the
    copies made by `Structure.assembly` ("A-2") get the next free letters instead;
    `chain_names` gives the correspondence. Hydrogens are passed on if there are any.
    """
    from crimm.StructEntities.Structure import Structure as CrimmStructure

    s = topology.structure
    out = CrimmStructure(s.info.id)
    for index in range(s.n_models):
        out.add(_model(topology, index))
    out.set_pdb_id(s.info.id)
    out.method, out.resolution = s.info.method or None, s.info.resolution
    out.header = {
        "name": s.info.id,
        "keywords": None,
        "citation": None,
        "idcode": {"title": s.info.title},
        "deposition_date": s.info.deposited or None,
    }
    out.assemblies = {a.id: [c for g in a.generators for c in g[0]] for a in s.assemblies} or None
    if s.cell is not None:
        names = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
        out.cell_info = dict(zip(names, s.cell.lengths + s.cell.angles, strict=True))
    return out


def chain_names(structure: Structure) -> dict[str, str]:
    """The name in crimm of every chain, by its id here."""
    from crimm.Utils.StructureUtils import index_to_letters

    ids = structure.chains.id.tolist()
    names = {i: i for i in ids if re.fullmatch("[A-Za-z]+", i)}
    index = 0
    for i in ids:
        if i not in names:
            while (name := index_to_letters(index)) in names.values():
                index += 1
            names[i] = name
    return names


def _model(topology: Topology, index: int):
    from crimm.StructEntities.Atom import Atom
    from crimm.StructEntities.Chain import Heterogens
    from crimm.StructEntities.Model import Model
    from crimm.StructEntities.Residue import Heterogen, Residue

    s, xyz = topology.structure, topology.structure.xyz[index]
    model = Model(index + 1)
    names, position, polymer = chain_names(s), _positions(s), s.residues.seq_id > 0
    atoms = s.atoms
    columns = zip(
        atoms.name.tolist(),
        np.char.upper(atoms.element).tolist(),
        atoms.b_iso.tolist(),
        atoms.occupancy.tolist(),
        atoms.serial.tolist(),
        strict=True,
    )
    built = [
        Atom(name, xyz[i], b, occupancy, " ", name, serial, element)
        for i, (name, element, b, occupancy, serial) in enumerate(columns)
    ]
    present = ~np.isnan(xyz[:, 0])
    for c, chain_id in enumerate(s.chains.id.tolist()):
        chain = _empty_chain(topology, c, names[chain_id])
        kind = s.entities.kind[s.chains.entity[c]]
        for r in range(s.residue_offsets[c], s.residue_offsets[c + 1]):
            rows = np.arange(s.atom_offsets[r], s.atom_offsets[r + 1])
            rows = rows[present[rows]]
            if len(rows) == 0:
                continue
            name = str(s.residues.name[r])
            if kind == "water":
                field = "W"
            else:
                field = " " if polymer[r] and name in STANDARD else f"H_{name}"
            key = (field, int(position[r]), str(s.residues.ins_code[r]) or " ")
            if isinstance(chain, Heterogens):
                residue = Heterogen(key, name, " ")
            else:
                residue = Residue(key, name, " ", int(s.residues.auth_seq_id[r]))
            for i in rows.tolist():
                residue.add(built[i])
            chain.add(residue)
        if len(chain) == 0:
            continue
        if isinstance(chain, Heterogens):
            chain.update()
        model.add(chain)
    _connect(model, topology, built, present)
    return model


def _positions(s: Structure) -> np.ndarray:
    """Residue numbers as crimm has them: the sequence position, or outside polymers a count
    from 1 in every chain."""
    count = np.arange(len(s.residues)) - s.residue_offsets[s.residues.chain] + 1
    return np.where(s.residues.seq_id > 0, s.residues.seq_id, count)


def _empty_chain(topology: Topology, c: int, name: str):
    from crimm.StructEntities.Chain import (
        Chain,
        Heterogens,
        Oligosaccharide,
        PolymerChain,
        Solvent,
    )

    s = topology.structure
    entity = s.chains.entity[c]
    kind = str(s.entities.kind[entity])
    if kind in KINDS_OF_POLYMER:
        if not (s.sequences.entity == entity).any():
            # crimm finds gaps by the reported sequence; one made up here would hide them
            return Chain(name)
        sequence = _sequence(topology, c)
        chain = PolymerChain(
            name,
            str(s.entities.id[entity]),
            str(s.chains.auth_id[c]),
            str(s.entities.polymer_type[entity]) or "other",
            sequence.deposited,
            sequence.letters,
            sequence.reported,
            sequence.missing,
        )
    elif kind == "water":
        chain = Solvent(name)
        chain.source = "PDB"
    elif kind == "glycan":
        chain = Oligosaccharide(name)
    elif kind in ("ligand", "ion"):
        chain = Heterogens(name)
    else:
        raise StructureError(f"crimm has no chain type for an entity of kind {kind!r}")
    chain.pdbx_description = str(s.entities.description[entity]) or None
    return chain


def _sequence(topology: Topology, c: int) -> _Sequence:
    """The sequence of a chain. Of alternative residues at one position, the one that is
    there; the first where none is."""
    s = topology.structure
    starts = offsets(s.sequences.entity, len(s.entities))
    entity = s.chains.entity[c]
    listed = s.sequences[starts[entity] : starts[entity + 1]]
    here = s.residues[s.residue_offsets[c] : s.residue_offsets[c + 1]]
    present = dict(zip(here.seq_id.tolist(), here.name.tolist(), strict=True))
    names: dict[int, str] = {}
    for number, name in zip(listed.seq_id.tolist(), listed.name.tolist(), strict=True):
        if number not in names or present.get(number) == name:
            names[number] = name
    reported = sorted(names.items())
    parent = _parents(topology, set(names.values()))
    return _Sequence(
        reported=reported,
        missing=[item for item in reported if item[0] not in present],
        letters="".join(LETTERS.get(parent[n], "X") for _, n in reported),
        deposited="".join(n if len(n) == 1 else AMINO_ACIDS.get(n, f"({n})") for _, n in reported),
    )


def _parents(topology: Topology, names: set[str]) -> dict[str, str]:
    """The standard residue that each component is or derives from."""
    library = type(topology.components).gather(
        sorted(names), topology.components, type(topology.components).ccd()
    )
    parent = dict(zip(library.entries.name.tolist(), library.entries.parent.tolist(), strict=True))
    return {n: n if n in LETTERS else parent.get(n, "") for n in names}


def _connect(model, topology: Topology, built, present) -> None:
    """Fill crimm's two views of the links: the records, and the pairs of atoms."""
    bonds = topology.bonds
    pairs = [
        (category, bonds.a[bonds.kind == kind], bonds.b[bonds.kind == kind])
        for kind, category in LINK_CATEGORY.items()
    ]
    pairs.append(("metalc", topology.contacts[:, 0], topology.contacts[:, 1]))
    for category, a, b in pairs:
        both = present[a] & present[b]
        if not both.any():
            continue
        atoms = [
            (built[i], built[j]) for i, j in zip(a[both].tolist(), b[both].tolist(), strict=True)
        ]
        model.connect_atoms[category] = atoms
        model.connect_dict[category] = [tuple(_record(atom) for atom in pair) for pair in atoms]


def _record(atom) -> dict:
    residue = atom.parent
    return {
        "chain": residue.parent.id,
        "resname": residue.resname,
        "resseq": residue.id[1],
        "atom_id": atom.name,
        "altloc": None,
    }
