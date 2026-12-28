"""The bridge to crimm. `study/compare_readers.py` compares it with crimm's parser at large."""

import dataclasses

import crimm_core as cc
import numpy as np
import pytest
from crimm_core.adaptors.crimm import chain_names, to_crimm
from crimm_core.structure import Links

pytest.importorskip("crimm")


def coordinates(model):
    return np.array([atom.coord for atom in model.get_atoms()])


@pytest.mark.parametrize("entry", ["1crn", "1bna", "1ejg", "6xu4"])
def test_every_atom_is_passed_on_in_order(topology, entry):
    s = topology(entry).structure
    model = to_crimm(topology(entry)).models[0]
    assert [a.name for a in model.get_atoms()] == s.atoms.name.tolist()
    assert (coordinates(model) == s.xyz[0]).all()
    assert [c.id for c in model] == s.chains.id.tolist()


def test_missing_residues_and_modified_ones(topology):
    top = topology("6xu4")
    chain = to_crimm(top).models[0]["A"]
    s = top.structure
    unobserved = s.unobserved[s.unobserved.chain == 0]
    assert [n for n, _ in chain.missing_res] == unobserved.seq_id.tolist()
    assert len(chain.can_seq) == len(chain.reported_res)
    chromophore = next(r for r in chain if r.resname == "CRO")
    assert chromophore.id[0] == "H_CRO"
    assert str(chain.can_seq)[chromophore.id[1] - 1] == "X"


def test_chains_of_one_entity_keep_their_own_author_id(topology):
    s = topology("6xu4").structure
    model = to_crimm(topology("6xu4")).models[0]
    proteins = np.flatnonzero(s.entities.kind[s.chains.entity] == "protein")
    ids = [model[str(s.chains.id[c])].author_chain_id for c in proteins]
    assert ids == s.chains.auth_id[proteins].tolist()
    assert len(set(ids)) == 3


def test_links_hold_the_atoms_of_the_model(topology):
    model = to_crimm(topology("1crn")).models[0]
    pairs = model.connect_atoms["disulf"]
    assert {tuple(sorted(a.parent.id[1] for a in p)) for p in pairs} == {(3, 40), (4, 32), (16, 26)}
    held = {id(a) for a in model.get_atoms()}
    assert all(id(a) in held for pair in pairs for a in pair)
    first = model.connect_dict["disulf"][0][0]
    assert model[first["chain"]][first["resseq"]][first["atom_id"]] is pairs[0][0]


def test_a_link_to_a_symmetry_copy_is_not_a_bond_here(topology):
    s = topology("1crn").structure
    sulfur = np.flatnonzero(s.atoms.name == "SG")[:2]
    links = Links(sulfur[:1], sulfur[1:], np.array(["disulf"]), np.array([False]))
    far = s.with_xyz(s.xyz[0] + 50 * (s.atoms.name == "SG")[:, None] * np.arange(len(s))[:, None])
    top = dataclasses.replace(far, links=links).topology()
    assert "disulf" not in to_crimm(top).models[0].connect_atoms


def test_copies_of_an_assembly_get_letters(topology):
    s = topology("1crn").structure
    copy = dataclasses.replace(s, chains=s.chains.replace(id=np.array(["A-2"])))
    both = cc.concatenate([s, copy])
    assert chain_names(both) == {"A": "A", "A-2": "B"}
    assert [c.id for c in to_crimm(both.topology()).models[0]] == ["A", "B"]


def test_models_of_an_ensemble(topology):
    s = topology("1crn").structure
    xyz = np.concatenate([s.xyz, s.xyz + 1])
    xyz[1, 5] = np.nan
    models = to_crimm(s.with_xyz(xyz).topology()).models
    assert [len(list(m.get_atoms())) for m in models] == [len(s), len(s) - 1]


def test_crimm_generates_topology_from_it(topology):
    from crimm.Modeller import TopologyGenerator
    from crimm.StructEntities.OrganizedModel import OrganizedModel

    model = OrganizedModel(to_crimm(topology("1crn")).models[0])
    TopologyGenerator().generate_model(model)
    assert sum({a.name for a in b} == {"SG"} for b in model.topology.bonds) == 3
