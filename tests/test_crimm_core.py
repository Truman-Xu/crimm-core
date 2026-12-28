"""Behaviour of crimm_core on real entries and on small files made for one case each."""

import dataclasses
import gzip
import io
from pathlib import Path

import crimm_core as cc
import numpy as np
import pytest
from crimm_core import cif
from crimm_core.columns import dense, ranges
from crimm_core.mmcif import expand_operators
from crimm_core.structure import Assembly

DATA = Path(__file__).parent / "data"


def load(name):
    return cc.read(DATA / f"{name}.cif.gz")


COLUMNS = [
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "auth_seq_id",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "pdbx_PDB_model_num",
]


def make(*rows, extra=""):
    """A structure from rows of (atom, altloc, residue, chain, entity, seq, auth, x, occ, model)."""
    lines = ["data_TEST", "loop_", *(f"_atom_site.{c}" for c in COLUMNS)]
    for i, (atom, alt, residue, chain, entity, seq, auth, x, occ, model) in enumerate(rows, 1):
        element = atom.strip('"')[0]
        lines.append(
            f"{i} {element} {atom} {alt} {residue} {chain} {entity} {seq} {auth} "
            f"{x} 0 0 {occ} {model}"
        )
    return cc.read(io.StringIO("\n".join(lines) + "\n" + extra))


def names(structure, residue=None):
    rows = slice(None) if residue is None else structure.atoms.residue == residue
    return structure.atoms.name[rows].tolist()


# ---------------------------------------------------------------------------------- CIF


def test_text_stays_text():
    """A component called 004 is not the number 4 and a quoted dot is a value."""
    block = cif.parse(b"data_X\nloop_\n_c.id\n_c.v\n004 '.'\n1E5 .\n").blocks[0]
    assert cif.strings(block["c"], "id").tolist() == ["004", "1E5"]
    assert block["c"].rows("v", "nope") == [[".", None], [None, None]]


def test_absent_and_malformed_columns():
    table = cif.parse(b"data_X\nloop_\n_c.n\n1\n?\nx\n").blocks[0]["c"]
    assert table.floats("other", 2.0).tolist() == [2.0, 2.0, 2.0]
    with pytest.raises(KeyError, match=r"_c\.other"):
        table.floats("other")
    with pytest.raises(ValueError, match="row 2"):
        table.ints("n")
    with pytest.raises(ValueError, match="row 3: x"):
        table.ints("n", 0)


@pytest.mark.parametrize(
    "text, line",
    [("data_X\n_a.b 'open\n", 2), ("data_X\n_a.b\n;never closed\n", 3), ("_a.b 1\n", 1)],
)
def test_malformed_files_name_the_line(text, line):
    with pytest.raises(cc.CifError, match=f"line {line}:"):
        cif.parse(text.encode())


def test_sources_give_the_same_structure():
    path = DATA / "1ejg.cif.gz"
    text = gzip.decompress(path.read_bytes()).decode()
    for source in (path, str(path), io.StringIO(text), io.BytesIO(text.encode())):
        assert len(cc.read(source)) == 843


# ------------------------------------------------------------------------------ columns


def test_dense_labels_in_order_of_appearance():
    label, first = dense(np.array([5, 5, -1, 5]), np.array([0, 1, 0, 0]))
    assert label.tolist() == [0, 1, 2, 0]
    assert first.tolist() == [0, 1, 2]


def test_dense_does_not_overflow():
    big = np.array([0, 2**40, 2**40])
    label, _ = dense(big, big[::-1].copy(), np.array([0, 1, 1]))
    assert label.tolist() == [0, 1, 2]


def test_ranges():
    assert ranges([3, 10, 7], [2, 0, 1]).tolist() == [3, 4, 7]


def test_tables_are_read_only():
    s = load("1ejg")
    with pytest.raises(ValueError):
        s.atoms.name[0] = "X"
    with pytest.raises(ValueError):
        s.xyz[0, 0, 0] = 1.0


# ------------------------------------------------------------------------------- reader


def test_scattered_residue_is_gathered():
    s = make(
        ("N", ".", "ALA", "A", 1, 1, 1, 0, 1, 1),
        ("N", ".", "GLY", "A", 1, 2, 2, 5, 1, 1),
        ("CA", ".", "ALA", "A", 1, 1, 1, 1, 1, 1),
    )
    assert s.residues.name.tolist() == ["ALA", "GLY"]
    assert names(s) == ["N", "CA", "N"]
    assert s.xyz[0, :, 0].tolist() == [0, 1, 5]


def test_models_with_different_atoms_share_one_table():
    s = make(
        ("N", ".", "ALA", "A", 1, 1, 1, 0, 1, 1),
        ("CA", ".", "ALA", "A", 1, 1, 1, 1, 1, 1),
        ("CA", ".", "ALA", "A", 1, 1, 1, 7, 1, 2),
        ("CB", ".", "ALA", "A", 1, 1, 1, 8, 1, 2),
    )
    assert s.xyz.shape == (2, 3, 3)
    assert names(s.model(0)) == ["N", "CA"]
    assert names(s.model(1)) == ["CA", "CB"]
    assert s.model(1).xyz[0, :, 0].tolist() == [7, 8]
    assert [i.code for i in s.issues] == ["entity-missing", "models-differ"]


def test_waters_are_separate_residues():
    s = make(*(("O", ".", "HOH", "B", 2, ".", n, n, 1, 1) for n in (1, 2, 3)))
    assert len(s.residues) == 3
    assert s.entities.kind.tolist() == ["water"]


def test_kinds():
    assert load("100d").entities.kind.tolist() == ["hybrid", "ligand", "water"]
    assert set(load("6xu4").entities.kind.tolist()) == {"protein", "ion", "water"}


def test_file_without_entities_or_sequence_numbers():
    """Files from programs that write little more than coordinates still get a backbone."""
    path = DATA / "1ejg.cif.gz"
    gemmi = pytest.importorskip("gemmi")
    pdb = gemmi.read_pdb_string(gemmi.read_structure(str(path)).make_pdb_string())
    s = cc.read(io.StringIO(pdb.make_mmcif_document().as_string()))
    assert s.entities.kind.tolist() == ["protein"]
    assert "sequence-missing" in [i.code for i in s.issues]
    c = s.conformer("B")
    assert c.residues.seq_id.tolist() == list(range(1, 47))
    t = c.topology()
    assert np.sum(t.bonds.kind == "backbone") == 45 and t.molecules.max() == 0


def test_chain_without_entity_is_classified_on_its_own():
    s = make(
        ("N", ".", "ALA", "A", "?", 1, 1, 0, 1, 1),
        ("N", ".", "GLY", "A", "?", 2, 2, 5, 1, 1),
        ("O", ".", "HOH", "B", "?", ".", 1, 9, 1, 1),
        ("ZN", ".", "ZN", "C", "?", ".", 1, 12, 1, 1),
    )
    assert s.entities.kind[s.chains.entity].tolist() == ["protein", "water", "ion"]


def test_file_without_atoms_and_unknown_block():
    with pytest.raises(cc.StructureError, match="no atoms"):
        cc.read(io.StringIO("data_X\n_a.b 1\n"))
    with pytest.raises(cc.StructureError, match="no data block"):
        cc.read(DATA / "1ejg.cif.gz", block="other")


# ---------------------------------------------------------------------------- selection


def test_selection_renumbers_every_level():
    s = load("6xu4")
    part = s.select(kind="protein", chain="B", atom=["N", "CA", "C", "O"])
    assert part.chains.id.tolist() == ["B"]
    assert set(part.atoms.name.tolist()) == {"N", "CA", "C", "O"}
    assert part.atoms.residue[0] == 0 and part.residues.chain.max() == 0
    assert np.all(np.diff(part.atoms.residue) >= 0)
    whole = s.select(chain="B")
    assert len(whole.unobserved) == np.sum(s.unobserved.chain == 1)


def test_unknown_criterion():
    with pytest.raises(TypeError, match="use one of"):
        load("1ejg").mask(resname="ALA")


# ----------------------------------------------------------------------------- assembly


@pytest.mark.parametrize(
    "expression, copies",
    [
        ("1", [("1",)]),
        ("1,3", [("1",), ("3",)]),
        ("(1-3)", [("1",), ("2",), ("3",)]),
        ("(1,2)(P,X0)", [("1", "P"), ("1", "X0"), ("2", "P"), ("2", "X0")]),
        ("P", [("P",)]),
    ],
)
def test_expand_operators(expression, copies):
    assert expand_operators(expression) == copies


@pytest.mark.parametrize("name", ["1a34", "4jqh", "1ejg"])
def test_assembly_matches_gemmi(name):
    """1A34 lists operators P and X0 before 1; 4JQH uses two generators for assembly 1."""
    gemmi = pytest.importorskip("gemmi")
    reference = gemmi.read_structure(str(DATA / f"{name}.cif.gz"))
    copy = gemmi.make_assembly(
        reference.assemblies[0], reference[0], gemmi.HowToNameCopiedChain.Short
    )
    polymer = gemmi.EntityType.Polymer  # gemmi keeps the copies on a symmetry axis
    expected = np.array(
        [h.atom.pos.tolist() for h in copy.all() if h.residue.entity_type == polymer]
    )
    s = load(name)
    got = s.assembly(s.assemblies[0].id)
    got = got[got.residues.seq_id[got.atoms.residue] > 0]

    assert len(got) == len(expected)
    np.testing.assert_allclose(got.xyz[0].mean(0), expected.mean(0), atol=1e-3)
    np.testing.assert_allclose(np.cov(got.xyz[0].T), np.cov(expected.T), atol=1e-2)
    assert len(np.unique(got.chains.id)) == len(got.chains)


def test_assembly_keeps_handedness_and_bonds():
    s = load("1a34").select(kind="protein").conformer()
    one, all_copies = s.topology(), s.assembly("1").topology()
    assert len(all_copies.bonds) == 60 * len(one.bonds)
    for _chains, rotations, _shifts in s.assemblies[0].generators:
        np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-5)


def test_ion_on_a_symmetry_axis_is_kept_once():
    """An axis along y: one ion lies on it, the other does not."""
    s = make(
        ("CA", ".", "ALA", "A", 1, 1, 1, 5.0, 1.0, 1),
        ("CA", ".", "CA", "B", 2, ".", 1, 0.01, 0.5, 1),
        ("CA", ".", "CA", "C", 2, ".", 2, 9.0, 1.0, 1),
    )
    half_turn = np.diag([-1.0, 1.0, -1.0])
    rotations, shifts = np.stack([np.eye(3), half_turn]), np.zeros((2, 3))
    pair = Assembly("1", "", ((("A", "B", "C"), rotations, shifts),))
    s = dataclasses.replace(s, assemblies=(pair,))
    whole = s.assembly("1")
    assert whole.chains.id[whole.residues.chain].tolist() == ["A", "B", "C", "A-2", "C-2"]
    assert [(i.code, i.count) for i in whole.issues if i.code == "on-axis"] == [("on-axis", 1)]


def test_molecules_on_the_axes_of_a_virus():
    """1A34 has 60 copies of everything but a sulfate and four waters on its 5-fold, 3-fold and
    2-fold axes. Their occupancies are 0.2, 0.33 and 0.5."""
    s = load("1a34")
    whole = s.assembly("1")
    single = np.flatnonzero(whole.residues.seq_id == 0)
    original = np.char.partition(whole.chains.id[whole.residues.chain[single]], "-")[:, 0]
    numbers = whole.residues.auth_seq_id[single]
    _, count = np.unique(np.char.add(original, numbers.astype(str)), return_counts=True)
    assert sorted(count[count < 60].tolist()) == [12, 12, 12, 20, 30]


def test_unknown_assembly_lists_the_known_ones():
    with pytest.raises(cc.StructureError, match=r"it has: 1"):
        load("1ejg").assembly("9")


# --------------------------------------------------------------------------- conformers


def test_mixture_keeps_one_residue_and_the_shared_atoms():
    """1EJG has Pro/Ser at 22 and lists the backbone N, common to both, only as Pro's."""
    s = load("1ejg")
    a = s.conformer("A")
    b = s.conformer("B")
    assert not a.has_altlocs and len(a.residues) == len(b.residues) == 46
    assert (a.residues.name[21], b.residues.name[21]) == ("PRO", "SER")
    assert "N" in names(b, 21)
    assert "CG" not in names(b, 21)
    assert len(b.topology().breaks) == 0


def test_disordered_neighbours_get_the_same_label():
    """Residue 2 alone would prefer B; with its neighbour the run prefers A."""
    rows = []
    for seq, occupancies in ((1, (0.9, 0.1)), (2, (0.45, 0.55))):
        for label, occupancy, shift in zip("AB", occupancies, (0, 50), strict=True):
            for n, atom in enumerate(("N", "CA", "C")):
                x = 4 * seq + n + shift
                rows.append((atom, label, "GLY", "A", 1, seq, seq, x, occupancy, 1))
    c = make(*rows).conformer()
    assert c.xyz[0, :, 0].max() < 50
    assert c.atoms.occupancy.tolist() == [0.9] * 3 + [0.45] * 3
    assert make(*rows).conformer("B").xyz[0, :, 0].min() > 50


def test_atom_without_the_chosen_label_is_kept_and_reported():
    c = make(
        ("N", "A", "GLY", "A", 1, 1, 1, 0, 0.7, 1),
        ("N", "B", "GLY", "A", 1, 1, 1, 9, 0.3, 1),
        ("CA", "B", "GLY", "A", 1, 1, 1, 1, 0.3, 1),
    ).conformer()
    assert names(c) == ["N", "CA"]
    assert c.xyz[0, 0, 0] == 0
    assert c.issues[-1].code == "conformer-mixed"


# ----------------------------------------------------------------------------- topology


def test_topology_refuses_altlocs_and_names_the_remedy():
    with pytest.raises(cc.StructureError, match="conformer"):
        load("1ejg").topology()


def test_crambin_graph():
    s = load("1ejg").conformer("A")
    t = s.topology()
    kinds = dict(zip(*np.unique(t.bonds.kind, return_counts=True), strict=True))
    assert kinds["backbone"] == 45 and kinds["disulfide"] == 3
    assert kinds["hydrogen"] == 2  # H1 and H3 of the charged N-terminus
    assert t.molecules.max() == 0 and t.segments.max() == 0
    assert len(t.missing) == 0
    # bonded atoms are at bonding distance
    length = np.linalg.norm(s.xyz[0, t.bonds.a] - s.xyz[0, t.bonds.b], axis=1)
    assert length.max() < 2.2


def test_chromophore_is_part_of_its_chain():
    """The residue CRO of 6XU4 joins its neighbours through atoms named N1 and C3."""
    s = load("6xu4").conformer()
    t = s.topology()
    (first, *_) = np.flatnonzero(s.residues.name == "CRO")
    assert t.segments[first - 1] == t.segments[first] == t.segments[first + 1]
    assert first - 1 not in t.breaks.before and first not in t.breaks.before


def test_residues_listed_between_bonded_ones_are_not_a_gap():
    rows = []
    for x, seq in ((0.0, 1), (3.8, 4), (12.0, 7)):  # 1 and 4 are bonded; 4 and 7 are not
        for atom, dx in (("N", 0.0), ("CA", 1.45), ("C", 2.47)):
            rows.append((atom, ".", "ALA", "A", 1, seq, seq, x + dx, 1.0, 1))
    top = make(*rows).topology()
    assert top.breaks.unobserved.tolist() == [2]
    assert (top.bonds.kind == "backbone").sum() == 1
    assert ("sequence-skipped", 2) in [(i.code, i.count) for i in top.issues]


def test_breaks_split_segments():
    s = load("6xu4").conformer()
    t = s.topology()
    assert t.breaks.unobserved.tolist() == [20, 21, 6]
    assert t.segments.max() + 1 == 3 + 3  # three chains, three breaks


def test_modified_and_d_residues_have_bonds():
    """In 1PNV chain C is vancomycin, seven mostly non-standard residues closed by ring
    links, and chain D the disaccharide it carries: together one molecule."""
    s = load("1pnv").conformer()
    t = s.topology()
    assert len(t.undefined) == 0
    assert len(np.unique(t.molecules[s.mask(chain=("C", "D"))])) == 1
    assert len(np.unique(t.molecules[s.mask(chain=("A", "C"))])) > 1


def test_five_prime_hydroxyl_is_not_missing_phosphate():
    assert len(load("100d").topology().missing) == 0


def test_unstated_disulfide_is_found():
    s = load("1ejg").conformer("A")
    bare = dataclasses.replace(s, links=s.links[:0])
    t = bare.topology()
    assert np.sum(t.bonds.kind == "disulfide") == 3
    assert "disulfide-inferred" in [i.code for i in t.issues]


def test_links_that_break_valence_lose_to_the_chemistry():
    """A carbonyl oxygen stated to be bonded to two more atoms keeps only its carbon."""
    links = "loop_\n" + "\n".join(
        f"_struct_conn.{c}"
        for c in (
            "conn_type_id",
            "ptnr1_label_asym_id",
            "ptnr1_label_comp_id",
            "ptnr1_label_atom_id",
            "ptnr1_auth_seq_id",
            "ptnr2_label_asym_id",
            "ptnr2_label_comp_id",
            "ptnr2_label_atom_id",
            "ptnr2_auth_seq_id",
        )
    )
    rows = "".join(f"\ncovale A GLY O 1 B MOH C {n}" for n in (1, 2))
    s = make(
        ("C", ".", "GLY", "A", 1, 1, 1, 0, 1, 1),
        ("O", ".", "GLY", "A", 1, 1, 1, 1, 1, 1),
        ("C", ".", "MOH", "B", 2, ".", 1, 2, 1, 1),
        ("C", ".", "MOH", "B", 2, ".", 2, 2, 1, 1),
        extra=links + rows + "\n",
    )
    assert len(s.links) == 2
    t = s.topology()
    assert t.bonds.kind.tolist() == ["component"]
    assert {i.code: i.count for i in t.issues} == {"link-impossible": 2}


def test_the_file_defines_a_component_whose_atoms_the_ccd_renamed():
    """In the CCD, MOH (methanol) has the atoms C and O; this file calls them CX and OX."""
    definition = (
        "_chem_comp.id MOH\n_chem_comp.type non-polymer\n"
        "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "MOH CX C\nMOH OX O\n"
        "_chem_comp_bond.comp_id MOH\n_chem_comp_bond.atom_id_1 CX\n"
        "_chem_comp_bond.atom_id_2 OX\n_chem_comp_bond.value_order SING\n"
    )
    rows = [(a, ".", "MOH", "A", 1, ".", 1, x, 1, 1) for a, x in (("CX", 0), ("OX", 1.4))]
    assert len(make(*rows).topology().unexpected) == 2
    t = make(*rows, extra=definition).topology()
    assert len(t.bonds) == 1 and len(t.unexpected) == 0


def test_sulfurs_of_overlapping_chains_are_not_a_disulfide():
    def pair(x):
        rows = [("SG", ".", "CYS", c, 1, 1, 1, at, 1, 1) for c, at in (("A", 0), ("B", x))]
        return len(make(*rows).topology().bonds)

    assert [pair(0.4), pair(2.05), pair(3.0)] == [0, 1, 0]


def test_custom_component_definition():
    block = b"""data_X
_chem_comp.id ZZZ
_chem_comp.type non-polymer
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
ZZZ C1 C
ZZZ C2 C
_chem_comp_bond.comp_id ZZZ
_chem_comp_bond.atom_id_1 C1
_chem_comp_bond.atom_id_2 C2
_chem_comp_bond.value_order DOUB
"""
    library = cc.ComponentLibrary.from_blocks(cif.parse(block).blocks)
    s = make(*((f"C{n}", ".", "ZZZ", "A", 1, ".", 1, 1.3 * n, 1, 1) for n in (1, 2)))
    t = s.topology(library)
    assert t.bonds.order.tolist() == [2]


def test_paths_against_brute_force():
    s = load("100d").topology()
    neighbours = [set() for _ in range(len(s.structure))]
    for a, b in s.bond_index.tolist():
        neighbours[a].add(b)
        neighbours[b].add(a)
    angles = {(i, j, k) for j, near in enumerate(neighbours) for i in near for k in near if i < k}
    dihedrals = {
        (i, j, k, m)
        for i, near in enumerate(neighbours)
        for j in near
        for k in neighbours[j] - {i}
        for m in neighbours[k] - {i, j}
        if j < k
    }
    assert set(map(tuple, s.angles.tolist())) == angles and len(s.angles) == len(angles)
    assert set(map(tuple, s.dihedrals.tolist())) == dihedrals
    assert len(s.dihedrals) == len(dihedrals)


# -------------------------------------------------------------------------- concatenate


def test_concatenate():
    s = load("1ejg").conformer()
    other = dataclasses.replace(s, chains=s.chains.replace(id=np.array(["Z"])))
    both = cc.concatenate([s, other])
    assert len(both) == 2 * len(s) and both.chains.id.tolist() == ["A", "Z"]
    assert len(both.topology().bonds) == 2 * len(s.topology().bonds)
    with pytest.raises(cc.StructureError, match="repeat"):
        cc.concatenate([s, s])


@pytest.mark.parametrize("name", sorted(p.name.split(".")[0] for p in DATA.glob("*.cif.gz")))
def test_atoms_match_gemmi(name):
    gemmi = pytest.importorskip("gemmi")
    block = gemmi.cif.read(str(DATA / f"{name}.cif.gz")).sole_block()
    rows = block.find(
        "_atom_site.",
        ["id", "label_asym_id", "label_comp_id", "label_atom_id", "label_alt_id", "Cartn_x"],
    )
    s = load(name)
    r = s.atoms.residue
    got = {
        int(serial): (str(c), str(n), str(a), str(alt) or ".", float(x))
        for serial, c, n, a, alt, x in zip(
            s.atoms.serial,
            s.chains.id[s.residues.chain[r]],
            s.residues.name[r],
            s.atoms.name,
            s.atoms.altloc,
            s.xyz[0, :, 0],
            strict=True,
        )
    }
    want = {int(w[0]): (w.str(1), w.str(2), w.str(3), w[4], float(w[5])) for w in rows}
    assert got == want
