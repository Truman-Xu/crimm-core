"""Loops from templates and arcs, against coordinates that were taken out."""

import crimm_core as cc
import numpy as np
import pytest
from conftest import DATA
from crimm_core.loops import Stretch, build_loops, protein_gaps


def heavy(name):
    s = cc.read(DATA / f"{name}.cif.gz").conformer()
    return s[s.atoms.element != "H"]


def rmsd(s, truth, place):
    a, b = (
        x.select(chain=place.chain, seq_id=range(place.start, place.end + 1)) for x in (s, truth)
    )
    a, b = (x[x.mask(atom=("N", "CA", "C", "O"))] for x in (a, b))
    assert a.atoms.name.tolist() == b.atoms.name.tolist()
    return np.sqrt(((a.xyz[0] - b.xyz[0]) ** 2).sum(axis=1).mean())


def test_a_hidden_loop_is_copied_from_another_structure():
    truth, place = heavy("1crn"), Stretch("A", 18, 21)
    s = truth[~place.mask(truth)]
    assert protein_gaps(s) == [place]
    built, (loop,) = build_loops(s, [heavy("1ejg")], longest_guess=0)
    assert loop.source == "1EJG chain A" and loop.trust == "good"
    assert rmsd(built, truth, place) < 0.5
    assert protein_gaps(built) == []
    assert (built.atoms.serial[place.mask(built)] == 0).all()  # built atoms can be told


def test_another_copy_in_the_structure_comes_first():
    s = heavy("6xu4")
    gaps = protein_gaps(s)
    short = [g for g in gaps if len(g) < 10]
    assert len(short) == 1
    _, (loop,) = build_loops(s, longest_guess=0, wanted=lambda g: g == short[0])
    assert loop.source.startswith("chain ")


def test_without_a_template_a_short_gap_gets_an_arc_and_a_long_one_stays():
    truth = heavy("1ubq")
    for place, built in ((Stretch("A", 8, 9), True), (Stretch("A", 6, 12), False)):
        _, (loop,) = build_loops(truth[~place.mask(truth)])
        assert (loop.built, loop.trust) == ((True, "guess") if built else (False, "not built"))


def test_an_unrelated_protein_is_no_template():
    truth, place = heavy("1ubq"), Stretch("A", 6, 12)
    _, (loop,) = build_loops(truth[~place.mask(truth)], [heavy("1crn")], longest_guess=0)
    assert not loop.built and loop.refused == ()


def test_several_locations_are_refused():
    with pytest.raises(cc.StructureError, match="conformer"):
        build_loops(cc.read(DATA / "1ejg.cif.gz"))
