"""The rules that stop a workflow: see study/review.py."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "study"))

from review import DECISION, RULES, STOP, NeedsDecision, Review, parse_allow


def test_a_missing_loop_stops_md_and_docking_near_the_site_only():
    stopped = {}
    for task, near in (("md", True), ("docking", True), ("docking", False), ("dataset", True)):
        review = Review(task)
        review.add("missing-loop", "A 52-66", "15 residues", near)
        stopped[task, near] = bool(review.open)
    assert stopped == {
        ("md", True): True,
        ("docking", True): True,
        ("docking", False): False,
        ("dataset", True): False,
    }


def test_a_procedure_chosen_beforehand_lets_it_pass_and_stays_on_record(tmp_path):
    review = Review("md", {"missing-loop": "cap"})
    review.add("missing-loop", "A 52-66", "15 residues")
    review.require_clear()
    review.save(tmp_path / "review.json")
    data = json.loads((tmp_path / "review.json").read_text())
    assert data["state"] == "clear"
    assert data["findings"][0]["chosen"] == "cap"


def test_a_procedure_can_be_chosen_for_one_place():
    review = Review("md", parse_allow(["missing-loop@A 52-66=cap"]))
    review.add("missing-loop", "A 52-66", "")
    review.add("missing-loop", "B 52-66", "")
    assert [f.where for f in review.open] == ["B 52-66"]


def test_nothing_lets_a_stop_pass():
    with pytest.raises(ValueError, match="no procedure"):
        Review("md", {"hand-changed": "accept"})
    review = Review("md")
    review.add("hand-changed", "A/ALA9", "")
    with pytest.raises(NeedsDecision, match="hand-changed"):
        review.require_clear()


def test_an_unknown_issue_needs_a_decision():
    review = Review("dataset")
    assert review.add("never-seen", "", "").level == DECISION
    assert review.open


def test_every_decision_offers_a_procedure():
    for kind, (levels, procedures) in RULES.items():
        assert DECISION not in levels or procedures, kind
        assert set(levels) != {STOP} or not procedures, kind
