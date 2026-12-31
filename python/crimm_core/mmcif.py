"""Build a Structure from an mmCIF file.

The reader changes nothing it can represent and guesses only what a file leaves out,
recording each such case as an `Issue`.
"""

import re

import numpy as np

from . import cif
from .columns import dense
from .components import ComponentLibrary, normalize_elements
from .errors import Issue, StructureError
from .structure import (
    KINDS_OF_POLYMER,
    Assembly,
    Atoms,
    Cell,
    Chains,
    Entities,
    Info,
    Links,
    Residues,
    Sequences,
    Structure,
)

POLYMER_KINDS = {
    "polypeptide(L)": "protein",
    "polypeptide(D)": "protein",
    "cyclic-pseudo-peptide": "protein",
    "polydeoxyribonucleotide": "dna",
    "polyribonucleotide": "rna",
    "polydeoxyribonucleotide/polyribonucleotide hybrid": "hybrid",
    "peptide nucleic acid": "pna",
}
WATERS = ("HOH", "DOD", "WAT")
LINKING = ("linking", "terminus")  # endings of the chem_comp.type of polymer residues


def fetch(pdb_id: str, *, path=None, timeout: float = 30.0) -> Structure:
    """Download an RCSB mmCIF, optionally save the original bytes, and return all models.

    `path` is an uncompressed file name. The network timeout is in seconds.
    """
    from io import BytesIO
    from pathlib import Path
    from urllib.request import urlopen

    if not re.fullmatch(r"[1-9][a-z0-9]{3}|pdb_[a-z0-9]{8}", pdb_id, re.I | re.ASCII):
        raise ValueError(f"expected a PDB ID such as 1UBQ, got {pdb_id!r}")
    name = pdb_id.upper() if len(pdb_id) == 4 else pdb_id.lower()
    if name.startswith("pdb_0000") and name[8] in "123456789":
        name = name[-4:].upper()
    url = f"https://files.rcsb.org/download/{name}.cif"
    with urlopen(url, timeout=timeout) as response:
        data = response.read()
    structure = read(BytesIO(data))
    if structure.info.id.lower() not in (name.lower(), "pdb_0000" + name.lower()):
        raise StructureError(f"expected {name} from RCSB, got {structure.info.id!r}")
    if path is not None:
        Path(path).write_bytes(data)
    return structure


def read(source, block: str | int = 0) -> Structure:
    """Read an mmCIF file: a path or an open file, gzip-compressed or not.

    `block` picks a data block by position or name if the file has several. All models,
    alternate locations and hydrogens are read; reduce the result with `Structure.model`,
    `Structure.conformer` and selections.
    """
    blocks = cif.read(source).blocks
    if isinstance(block, str):
        found = next((b for b in blocks if b.name.lower() == block.lower()), None)
    else:
        found = blocks[block] if -len(blocks) <= block < len(blocks) else None
    if found is None:
        raise StructureError(f"no data block {block!r}; the file has {[b.name for b in blocks]}")
    return from_block(found)


def from_block(block: cif.Block) -> Structure:
    """Build the structure described by one data block."""
    site = block["atom_site"]
    if len(site) == 0:
        raise StructureError(f"block {block.name!r} has no atoms (_atom_site)")
    issues: list[Issue] = []
    rows = _SiteRows(site)
    components = ComponentLibrary.from_blocks([block])
    entities, entity_row = _read_entities(block, rows, components, issues)
    atoms, residues, chains, xyz = rows.tables(entity_row, issues)
    residues = _number_polymers(residues, chains, entities, components, issues)
    return Structure(
        atoms=atoms,
        residues=residues,
        chains=chains,
        entities=entities,
        sequences=_read_sequences(block, entity_row),
        xyz=xyz,
        links=_read_links(block, atoms, residues, chains, issues),
        components=components,
        cell=_read_cell(block),
        assemblies=_read_assemblies(block, issues),
        info=_read_info(block),
        issues=tuple(issues),
    )


class _SiteRows:
    """The rows of atom_site, as integer codes until the final tables are made."""

    def __init__(self, site: cif.Table):
        self.site = site

        def either(label: str, author: str):
            """The label column; the author column where the file has no label column."""
            return site.codes(label if label in site else author, "")

        self.chain, self.chain_ids = either("label_asym_id", "auth_asym_id")
        self.auth_chain, self.auth_chain_ids = either("auth_asym_id", "label_asym_id")
        self.entity, self.entity_ids = site.codes("label_entity_id", "")
        if "" in self.entity_ids:  # a chain without an entity is one of its own
            unknown = self.entity == self.entity_ids.index("")
            self.entity = np.where(unknown, len(self.entity_ids) + self.chain, self.entity)
            self.entity_ids += [f"chain {name}" for name in self.chain_ids]
        self.residue, self.residue_names = either("label_comp_id", "auth_comp_id")
        self.atom, self.atom_names = either("label_atom_id", "auth_atom_id")
        self.altloc, self.altlocs = site.codes("label_alt_id", "")
        self.ins_code, self.ins_codes = site.codes("pdbx_PDB_ins_code", "")
        self.model, _ = site.codes("pdbx_PDB_model_num", "1")
        self.seq_id = site.ints("label_seq_id", 0)
        fallback = "label_seq_id" if "auth_seq_id" not in site else "auth_seq_id"
        self.auth_seq_id = site.ints(fallback, 0)

    def tables(self, entity_row: dict[str, int], issues: list[Issue]):
        site = self.site
        residue_key, _ = dense(
            self.chain, self.seq_id, self.auth_seq_id, self.ins_code, self.residue
        )
        # One key per distinct atom: models of an ensemble share the atoms they have in
        # common, whatever their order in the file.
        key, first = dense(residue_key, self.atom, self.altloc)
        cells, _ = dense(self.model, key)
        n_repeated = len(key) - (int(cells.max()) + 1)
        if n_repeated:
            issues.append(
                Issue(
                    "repeated-atom",
                    "atoms listed twice in a model; the last is kept",
                    n_repeated,
                )
            )
        # Group: chains by first appearance, then sequence position, then file order.
        residue_of = residue_key[first]
        place = _filled(self.seq_id, self.chain)[first]
        order = np.lexsort((first, residue_of, place, self.chain[first]))
        position = np.empty_like(order)
        position[order] = np.arange(len(order))
        rows = first[order]

        n_models = int(self.model.max()) + 1
        xyz = np.full((n_models, len(rows), 3), np.nan)
        for axis, column in enumerate(("Cartn_x", "Cartn_y", "Cartn_z")):
            xyz[self.model, position[key], axis] = site.floats(column)
        n_partial = int(np.isnan(xyz[:, :, 0]).any(axis=0).sum())
        if n_partial:
            issues.append(
                Issue(
                    "models-differ",
                    "atoms that some models lack; their xyz is NaN there",
                    n_partial,
                )
            )

        starts_residue = np.r_[True, np.diff(residue_of[order]) != 0]
        first_of_residue = rows[starts_residue]
        chain = self.chain[first_of_residue]
        starts_chain = np.r_[True, np.diff(chain) != 0]
        first_of_chain = first_of_residue[starts_chain]

        def text(categories, codes):
            return np.array(categories, str)[codes[rows]]

        elements = normalize_elements(cif.strings(site, "type_symbol", "X"))
        atoms = Atoms(
            name=text(self.atom_names, self.atom),
            element=elements[rows],
            altloc=text(self.altlocs, self.altloc),
            residue=np.cumsum(starts_residue) - 1,
            occupancy=site.floats("occupancy", 1.0)[rows],
            b_iso=site.floats("B_iso_or_equiv", 0.0)[rows],
            charge=site.ints("pdbx_formal_charge", 0)[rows].astype(np.int8),
            serial=site.ints("id", 0)[rows],
        )
        residues = Residues(
            name=np.array(self.residue_names)[self.residue[first_of_residue]],
            chain=np.cumsum(starts_chain) - 1,
            seq_id=self.seq_id[first_of_residue],
            auth_seq_id=self.auth_seq_id[first_of_residue],
            ins_code=np.array(self.ins_codes)[self.ins_code[first_of_residue]],
        )
        entity_of = np.array([entity_row.get(i, -1) for i in self.entity_ids])
        chains = Chains(
            id=np.array(self.chain_ids)[self.chain[first_of_chain]],
            auth_id=np.array(self.auth_chain_ids)[self.auth_chain[first_of_chain]],
            entity=entity_of[self.entity[first_of_chain]],
        )
        return atoms, residues, chains, xyz


def _filled(seq_id: np.ndarray, chain: np.ndarray) -> np.ndarray:
    """Sequence numbers in which residues without one, such as added caps, have that of
    the residue before them in the chain; so they keep their place in the file."""
    if not ((seq_id == 0).any() and (seq_id > 0).any()):
        return seq_id
    order = np.argsort(chain, kind="stable")
    numbers = seq_id[order]
    starts = np.r_[True, np.diff(chain[order]) != 0]
    row = np.where((numbers > 0) | starts, np.arange(len(order)), 0)
    out = np.empty_like(seq_id)
    out[order] = numbers[np.maximum.accumulate(row)]
    return out


# ------------------------------------------------------------------------------ entities


def _read_entities(block, rows: _SiteRows, components, issues):
    """The entities, and the row of each entity id."""
    table = block["entity"]
    found = {i: (kind, about) for i, kind, about in table.rows("id", "type", "pdbx_description")}
    polymers = dict(block["entity_poly"].rows("entity_id", "type"))
    _, firsts = dense(rows.entity)
    first_row = {rows.entity_ids[rows.entity[row]]: row for row in firsts.tolist()}
    guessed = [i for i in first_row if i not in found]
    if guessed:
        issues.append(
            Issue(
                "entity-missing",
                "entities used but not described; kind is guessed",
                len(guessed),
            )
        )
    names, kinds, types, about = [], [], [], []
    for name in [*found, *guessed]:
        stated, description = found.get(name, (None, None))
        polymer_type = polymers.get(name)
        names.append(name)
        types.append(polymer_type or "")
        about.append(description or "")
        kinds.append(_kind(stated, polymer_type, first_row.get(name), rows, components))
    entities = Entities(*(np.array(c, str) for c in (names, kinds, types, about)))
    return entities, {name: i for i, name in enumerate(names)}


def _kind(stated, polymer_type, row, rows: _SiteRows, components) -> str:
    """The kind of an entity; `row` is its first row in atom_site, None if it has none."""
    if polymer_type:
        return POLYMER_KINDS.get(polymer_type, "polymer")
    if row is None:
        return {"polymer": "polymer", "water": "water", "branched": "glycan"}.get(stated, "ligand")
    residue = rows.residue_names[rows.residue[row]]
    if stated == "water" or residue in WATERS:
        return "water"
    if stated == "branched":
        return "glycan"
    component_type = str(_component_types([residue], components)[0])
    if stated is None and component_type.endswith(LINKING):
        same = rows.entity == rows.entity[row]
        stated = "polymer" if len(np.unique(rows.auth_seq_id[same])) > 1 else None
    if stated == "polymer":
        words = (("peptide", "protein"), ("dna", "dna"), ("rna", "rna"))
        return next((kind for word, kind in words if word in component_type), "polymer")
    return "ion" if _is_single_atom(residue, components) else "ligand"


def _component_types(names, components: ComponentLibrary) -> np.ndarray:
    """The chem_comp.type of each component, "" if neither the CCD nor the file has it."""
    types = np.full(len(names), "", dtype="U64")
    for library in (components, ComponentLibrary.ccd()):  # the CCD goes last and wins
        rows = library.find(names)
        types[rows >= 0] = library.entries.type[rows[rows >= 0]]
    return types


def _is_single_atom(residue: str, components: ComponentLibrary) -> bool:
    for library in (ComponentLibrary.ccd(), components):
        (row,) = library.find([residue])
        if row >= 0:
            return bool(np.diff(library.atom_offsets)[row] == 1)
    return False


def _number_polymers(residues: Residues, chains, entities, components, issues) -> Residues:
    """Number the residues of polymer chains for which the file gives no label_seq_id.

    Positions count the residues present, so a gap in the chain shows only as a distance.
    """
    polymer = np.isin(entities.kind, KINDS_OF_POLYMER)[chains.entity]
    polymer[residues.chain[residues.seq_id > 0]] = False
    candidates = np.flatnonzero(polymer[residues.chain])
    if len(candidates) == 0:
        return residues
    types = _component_types(residues.name[candidates], components)
    rows = candidates[np.char.endswith(types, LINKING[0]) | np.char.endswith(types, LINKING[1])]
    if len(rows) == 0:
        return residues
    chain = residues.chain[rows]
    ins_code = np.unique(residues.ins_code[rows], return_inverse=True)[1]
    place, _ = dense(chain, residues.auth_seq_id[rows], ins_code)
    _, first, inverse = np.unique(chain, return_index=True, return_inverse=True)
    seq_id = residues.seq_id.copy()
    seq_id[rows] = place - place[first][inverse] + 1
    issues.append(
        Issue("sequence-missing", "polymer chains numbered by the residues present", len(first))
    )
    return residues.replace(seq_id=seq_id)


def _read_sequences(block, entity_row) -> Sequences:
    table = block["entity_poly_seq"]
    entity = np.array([entity_row.get(i, -1) for (i,) in table.rows("entity_id")], np.int64)
    sequences = Sequences(entity, table.ints("num"), cif.strings(table, "mon_id"))
    sequences = sequences[entity >= 0]
    return sequences[np.lexsort((sequences.seq_id, sequences.entity))]


# --------------------------------------------------------------------------------- links


def _read_links(block, atoms: Atoms, residues: Residues, chains: Chains, issues) -> Links:
    table = block["struct_conn"]
    if len(table) == 0:
        none = np.empty(0, np.int64)
        return Links(none, none, np.empty(0, "U6"), np.empty(0, bool))
    columns = ["conn_type_id"]
    for i in (1, 2):
        author = f"ptnr{i}_auth_seq_id"
        columns += [
            f"ptnr{i}_label_asym_id",
            author if author in table else f"ptnr{i}_label_seq_id",
            f"pdbx_ptnr{i}_PDB_ins_code",
            f"ptnr{i}_label_comp_id",
            f"ptnr{i}_label_atom_id",
            f"pdbx_ptnr{i}_label_alt_id",
        ]
    columns += ["ptnr1_symmetry", "ptnr2_symmetry"]
    records = table.rows(*columns)

    # Waters have no label_seq_id, so residues are found by the authors' number.
    wanted = {(r[k], r[k + 1], r[k + 2] or "", r[k + 3]) for r in records for k in (1, 7)}
    in_linked_chain = np.isin(chains.id, list({w[0] or "" for w in wanted}))[residues.chain]
    where = {}
    for row in np.flatnonzero(in_linked_chain).tolist():
        key = (
            str(chains.id[residues.chain[row]]),
            str(residues.auth_seq_id[row]),
            str(residues.ins_code[row]),
            str(residues.name[row]),
        )
        if key in wanted:
            where[key] = row
    starts = np.searchsorted(atoms.residue, np.arange(len(residues) + 1))

    def find(record, k) -> int:
        row = where.get((record[k], record[k + 1], record[k + 2] or "", record[k + 3]))
        if row is None:
            return -1
        span = slice(starts[row], starts[row + 1])
        hits = np.flatnonzero(atoms.name[span] == record[k + 4])
        if record[k + 5] is not None:
            hits = hits[atoms.altloc[span][hits] == record[k + 5]]
        return int(starts[row] + hits[0]) if len(hits) else -1

    ends = np.array([(find(r, 1), find(r, 7)) for r in records], np.int64)
    known = (ends >= 0).all(axis=1)
    if not known.all():
        issues.append(
            Issue(
                "link-without-atom",
                "struct_conn records name atoms that are absent",
                int((~known).sum()),
            )
        )
    in_place = np.array([(r[13] or "1_555") == (r[14] or "1_555") for r in records], bool)
    kinds = np.array([r[0] or "" for r in records])
    return Links(ends[known, 0], ends[known, 1], kinds[known], in_place[known])


# --------------------------------------------------------------------- crystal, assembly


def _read_cell(block) -> Cell | None:
    table = block["cell"]
    if len(table) == 0:
        return None
    lengths = tuple(float(table.floats(f"length_{x}", np.nan)[0]) for x in "abc")
    angles = tuple(float(table.floats(f"angle_{x}", np.nan)[0]) for x in ("alpha", "beta", "gamma"))
    # NMR and EM entries carry a 1 x 1 x 1 placeholder
    if not np.isfinite(lengths + angles).all() or max(lengths) <= 1.0:
        return None
    group = _single(block, "symmetry", "space_group_name_H-M")
    return Cell(lengths, angles, group or _single(block, "space_group", "name_H-M_alt") or "")


def expand_operators(expression: str) -> list[tuple[str, ...]]:
    """The operator ids of an oper_expression, one tuple per copy.

    "1,2" gives two copies; "(1-60)(P)" gives sixty, each applying P first.
    """
    groups = re.findall(r"\(([^()]*)\)", expression) or [expression]
    copies: list[tuple[str, ...]] = [()]
    for group in groups:
        ids = []
        for item in group.replace(" ", "").split(","):
            span = re.fullmatch(r"(\d+)-(\d+)", item)
            ids += map(str, range(int(span[1]), int(span[2]) + 1)) if span else [item]
        copies = [(*copy, i) for copy in copies for i in ids]
    return copies


def _read_assemblies(block, issues) -> tuple[Assembly, ...]:
    table = block["pdbx_struct_oper_list"]
    ids = [i for (i,) in table.rows("id")]
    rotations = np.empty((len(ids), 3, 3))
    translations = np.empty((len(ids), 3))
    for i in range(3):
        translations[:, i] = table.floats(f"vector[{i + 1}]", np.nan)
        for j in range(3):
            rotations[:, i, j] = table.floats(f"matrix[{i + 1}][{j + 1}]", np.nan)
    operators = {i: (r, t) for i, r, t in zip(ids, rotations, translations, strict=True)}

    generators: dict[str, list] = {}
    n_bad = 0
    for name, expression, chains in block["pdbx_struct_assembly_gen"].rows(
        "assembly_id", "oper_expression", "asym_id_list"
    ):
        combined = []
        for copy in expand_operators(expression or ""):
            rotation, translation = np.eye(3), np.zeros(3)
            for i in copy:  # the last operator is applied first
                r, t = operators.get(i, (np.full((3, 3), np.nan), np.full(3, np.nan)))
                rotation, translation = rotation @ r, rotation @ t + translation
            combined.append((rotation, translation))
        if not np.isfinite([t for _, t in combined]).all():
            n_bad += 1
            continue
        chain_ids = tuple(c.strip() for c in (chains or "").split(","))
        generators.setdefault(name, []).append(
            (
                chain_ids,
                np.array([r for r, _ in combined]),
                np.array([t for _, t in combined]),
            )
        )
    if n_bad:
        issues.append(Issue("assembly-operator", "assemblies use operators not in the file", n_bad))
    details = dict(block["pdbx_struct_assembly"].rows("id", "details"))
    return tuple(
        Assembly(name, details.get(name) or "", tuple(parts)) for name, parts in generators.items()
    )


# -------------------------------------------------------------------------- description


def _single(block, category: str, column: str) -> str | None:
    rows = block[category].rows(column)
    return next((value for (value,) in rows if value is not None), None)


def _read_info(block) -> Info:
    resolution = None
    for category, column in (
        ("refine", "ls_d_res_high"),
        ("em_3d_reconstruction", "resolution"),
        ("reflns", "d_resolution_high"),
    ):
        values = block[category].floats(column, np.nan)
        if np.isfinite(values).any():
            resolution = float(values[np.isfinite(values)][0])
            break
    return Info(
        id=_single(block, "entry", "id") or block.name,
        title=_single(block, "struct", "title") or "",
        method=_single(block, "exptl", "method") or "",
        resolution=resolution,
        deposited=_single(block, "pdbx_database_status", "recvd_initial_deposition_date") or "",
    )
