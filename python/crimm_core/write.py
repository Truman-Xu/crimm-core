"""Write structures as mmCIF or PDB files."""

import re
from pathlib import Path

import numpy as np

from .errors import StructureError
from .structure import KINDS_OF_POLYMER, Structure
from .topology import Topology

PLAIN = re.compile(r"[A-Za-z0-9+.][^\s\"']*")
RESERVED = re.compile(r"(?i)(data_|save_|loop_|stop_|global_).*")
PDB_CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def write_cif(what: Structure | Topology, path=None) -> str:
    """Write a structure as mmCIF and return the text.

    Of a topology, the bonds between residues that a reader could not know are written as
    `struct_conn`, so that reading the file gives the same topology.
    """
    s = what.structure if isinstance(what, Topology) else what
    name = s.info.id or "structure"
    parts = [f"data_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}\n#\n_entry.id {_quote(name)}\n#\n"]
    used = np.unique(s.chains.entity)
    ids = s.entities.id
    kinds = s.entities.kind[used]
    types = {"water": "water", "glycan": "branched"}
    general = [
        "polymer" if k in KINDS_OF_POLYMER else types.get(k, "non-polymer") for k in kinds.tolist()
    ]
    parts.append(_loop("entity", id=ids[used], type=general))
    polymers = used[np.isin(kinds, KINDS_OF_POLYMER)]
    if len(polymers):
        parts.append(
            _loop("entity_poly", entity_id=ids[polymers], type=s.entities.polymer_type[polymers])
        )
    seq = s.sequences[np.isin(s.sequences.entity, used)]
    if len(seq):
        columns = {"entity_id": ids[seq.entity], "num": seq.seq_id, "mon_id": seq.name}
        parts.append(_loop("entity_poly_seq", **columns))
    parts.append(_loop("struct_asym", id=s.chains.id, entity_id=ids[s.chains.entity]))
    if isinstance(what, Topology):
        parts.append(_connections(what))
    parts.append(atom_site(s))
    text = "".join(parts)
    if path is not None:
        Path(path).write_text(text)
    return text


def atom_site(s: Structure) -> str:
    models = []
    r, atoms = s.residues, s.atoms
    chain = r.chain[atoms.residue]
    seq_id = np.where(r.seq_id > 0, r.seq_id.astype(str), ".")[atoms.residue]
    for m, xyz in enumerate(s.xyz, 1):
        there = np.flatnonzero(~np.isnan(xyz[:, 0]))
        a, row = atoms[there], atoms.residue[there]
        c = chain[there]
        polymer = np.isin(s.entities.kind[s.chains.entity[c]], KINDS_OF_POLYMER)
        models.append(
            {
                "group_PDB": np.where(polymer, "ATOM", "HETATM"),
                "type_symbol": np.char.upper(a.element),
                "label_atom_id": a.name,
                "label_alt_id": np.where(a.altloc == "", ".", a.altloc),
                "label_comp_id": r.name[row],
                "label_asym_id": s.chains.id[c],
                "label_entity_id": s.entities.id[s.chains.entity[c]],
                "label_seq_id": seq_id[there],
                "pdbx_PDB_ins_code": np.where(r.ins_code[row] == "", "?", r.ins_code[row]),
                "Cartn_x": np.char.mod("%.3f", xyz[there, 0]),
                "Cartn_y": np.char.mod("%.3f", xyz[there, 1]),
                "Cartn_z": np.char.mod("%.3f", xyz[there, 2]),
                "occupancy": np.char.mod("%.2f", a.occupancy),
                "B_iso_or_equiv": np.char.mod("%.2f", a.b_iso),
                "pdbx_formal_charge": a.charge,
                "auth_seq_id": r.auth_seq_id[row],
                "auth_asym_id": s.chains.auth_id[c],
                "pdbx_PDB_model_num": np.full(len(there), m),
            }
        )
    columns = {k: np.concatenate([m[k] for m in models]) for k in models[0]}
    return _loop("atom_site", id=np.arange(1, len(columns["Cartn_x"]) + 1), **columns)


def _connections(top: Topology) -> str:
    s, bonds = top.structure, top.bonds
    outside = (s.residues.seq_id == 0)[s.atoms.residue]  # caps are not in the sequence
    rows = np.flatnonzero(
        np.isin(bonds.kind, ("link", "disulfide"))
        | ((bonds.kind == "backbone") & (outside[bonds.a] | outside[bonds.b]))
    )
    a = np.r_[bonds.a[rows], top.contacts[:, 0]]
    b = np.r_[bonds.b[rows], top.contacts[:, 1]]
    if len(a) == 0:
        return ""
    kind = np.where(bonds.kind[rows] == "disulfide", "disulf", "covale")
    columns = {
        "id": [f"link{i}" for i in range(1, len(a) + 1)],
        "conn_type_id": np.r_[kind, np.full(len(top.contacts), "metalc")],
    }
    r = s.residues
    for k, atom in (("ptnr1", a), ("ptnr2", b)):
        row = s.atoms.residue[atom]
        columns |= {
            f"{k}_label_asym_id": s.chains.id[r.chain[row]],
            f"{k}_label_comp_id": r.name[row],
            f"{k}_label_seq_id": np.where(r.seq_id[row] > 0, r.seq_id[row].astype(str), "."),
            f"{k}_label_atom_id": s.atoms.name[atom],
            f"{k}_auth_asym_id": s.chains.auth_id[r.chain[row]],
            f"{k}_auth_seq_id": r.auth_seq_id[row],
            f"pdbx_{k}_PDB_ins_code": s.residues.ins_code[row],
            f"{k}_symmetry": np.full(len(atom), "1_555"),
        }
    return _loop("struct_conn", **columns)


def _loop(category: str, **columns) -> str:
    head = "".join(f"_{category}.{name}\n" for name in columns)
    cells = [_quoted(column) for column in columns.values()]
    body = "".join(" ".join(row) + "\n" for row in zip(*cells, strict=True))
    return f"loop_\n{head}{body}#\n"


def _quoted(column) -> list[str]:
    """The values of a column as CIF; each distinct value is looked at once."""
    distinct, index = np.unique(np.asarray(column, str), return_inverse=True)
    shown = [v if v in (".", "?") else _quote(v) for v in distinct.tolist()]
    return [shown[i] for i in index.tolist()]


def _quote(value: str) -> str:
    if value == "":
        return "?"
    if (
        PLAIN.fullmatch(value.lstrip("-"))
        and not RESERVED.fullmatch(value)
        and value not in (".", "?")
    ):
        return value
    for mark in "'\"":
        if mark + " " not in value and "\n" not in value:
            return f"{mark}{value}{mark}"
    return f"\n;{value}\n;\n"


def write_pdb(what: Structure | Topology, path=None) -> str:
    """Write the first model in PDB format and return the text.

    The format holds 99,999 atoms, 62 chains and names of 3 letters; use `write_cif` beyond
    that. Of a topology, bonds outside standard polymers are written as CONECT records.
    """
    s = what.structure if isinstance(what, Topology) else what
    r = s.residues
    if len(s) > 99_999 or len(s.chains) > len(PDB_CHAINS) or np.char.str_len(r.name).max() > 3:
        raise StructureError(
            "the structure does not fit into PDB format (99,999 atoms, 62 chains, 3-letter "
            "names); use write_cif"
        )
    own = s.chains.id.tolist()
    simple = all(len(c) == 1 for c in own)
    letters = own if simple else list(PDB_CHAINS[: len(own)])
    polymer = np.isin(s.residue_kind, KINDS_OF_POLYMER)
    lines = []
    chain = r.chain[s.atoms.residue].tolist()
    for i, (name, element, alt, row, occupancy, b, charge) in enumerate(
        zip(
            s.atoms.name.tolist(), s.atoms.element.tolist(), s.atoms.altloc.tolist(),
            s.atoms.residue.tolist(), s.atoms.occupancy.tolist(), s.atoms.b_iso.tolist(),
            s.atoms.charge.tolist(), strict=True,
        )
    ):  # fmt: skip
        if i and chain[i] != chain[i - 1] and polymer[s.atoms.residue[i - 1]]:
            lines.append("TER")
        shown = name if len(name) == 4 or len(element) == 2 else " " + name
        x, y, z = s.xyz[0][i]
        sign = f"{abs(charge)}{'-' if charge < 0 else '+'}" if charge else ""
        lines.append(
            f"{'ATOM' if polymer[row] else 'HETATM':<6}{i + 1:>5} {shown:<4}{alt[:1]:1}"
            f"{r.name[row]:>3} {letters[chain[i]]}{r.auth_seq_id[row] % 10000:>4}"
            f"{r.ins_code[row][:1]:1}   {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{min(b, 999):6.2f}"
            f"          {element.upper():>2}{sign:2}"
        )
    if isinstance(what, Topology):
        lines += _conect(what)
    text = "\n".join([*lines, "END", ""])
    if path is not None:
        Path(path).write_text(text)
    return text


def _conect(top: Topology) -> list[str]:
    s, bonds = top.structure, top.bonds
    polymer = np.isin(s.residue_kind, KINDS_OF_POLYMER)[s.atoms.residue]
    rows = np.isin(bonds.kind, ("link", "disulfide")) | ~(polymer[bonds.a] | polymer[bonds.b])
    near: dict[int, list[int]] = {}
    for a, b in zip(bonds.a[rows].tolist(), bonds.b[rows].tolist(), strict=True):
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    lines = []
    for a in sorted(near):
        for k in range(0, len(near[a]), 4):
            others = "".join(f"{b + 1:>5}" for b in sorted(near[a])[k : k + 4])
            lines.append(f"CONECT{a + 1:>5}{others}")
    return lines
