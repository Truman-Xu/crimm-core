"""What is wrong with a prepared structure, how much it matters for a task, and who accepted it.

    review = Review("md", allow={"missing-loop": "cap"})
    review.add("missing-loop", "A 52-66", "15 residues, no template")
    review.require_clear()          # raises NeedsDecision if anything is open

Each finding has a level, which depends on the task and, for docking, on how close it is to the
binding site:

- `note`: recorded;
- `warning`: recorded and shown, does not stop;
- `decision`: stops, unless one of its procedures was chosen, beforehand or after reading;
- `stop`: always stops; no procedure makes it right.

A chosen procedure does not hide a finding: it stays in the review with the procedure beside it.
An issue without a rule needs a decision, so that a new one cannot pass unseen.
"""

import dataclasses
import json
from pathlib import Path

from .errors import CrimmError

NOTE, WARNING, DECISION, STOP = LEVELS = ("note", "warning", "decision", "stop")
TASKS = ("md", "docking", "dataset")

# finding: (md, docking near the site, docking elsewhere, dataset), procedures to choose from
RULES = {
    # the chain
    "missing-loop": ((DECISION, DECISION, NOTE, NOTE), ("cap", "arc")),
    "missing-end": ((WARNING, WARNING, NOTE, NOTE), ()),
    "doubtful-loop": ((DECISION, DECISION, NOTE, STOP), ("accept", "cap")),
    "guessed-loop": ((DECISION, DECISION, NOTE, STOP), ("accept", "cap")),
    "short-guess": ((WARNING, DECISION, NOTE, STOP), ("accept", "cap")),
    "built-loop": ((NOTE, WARNING, NOTE, STOP), ()),
    "rebuilt-side-chain": ((NOTE, DECISION, NOTE, STOP), ("accept",)),
    "residue-dropped": ((DECISION, DECISION, NOTE, STOP), ("leave-out",)),
    "residue-incomplete": ((DECISION, DECISION, NOTE, STOP), ("accept",)),
    "sequence-missing": ((DECISION, WARNING, WARNING, WARNING), ("accept",)),
    "sequence-skipped": ((WARNING, WARNING, NOTE, NOTE), ()),
    # its partners
    "partner-left-out": ((DECISION, DECISION, NOTE, NOTE), ("leave-out",)),
    "metal-in-site": ((NOTE, WARNING, NOTE, NOTE), ()),  # kept
    "partner-in-site": ((NOTE, DECISION, NOTE, NOTE), ("keep", "leave-out")),
    "polymer-left-out": ((STOP, STOP, STOP, STOP), ()),
    "link-to-symmetry-copy": ((DECISION, WARNING, WARNING, NOTE), ("accept",)),
    "link-impossible": ((DECISION, WARNING, WARNING, WARNING), ("accept",)),
    "link-without-atom": ((WARNING, WARNING, NOTE, NOTE), ()),
    "disulfide-inferred": ((WARNING, NOTE, NOTE, WARNING), ()),
    "component-undefined": ((DECISION, WARNING, WARNING, WARNING), ("accept",)),
    "atom-unexpected": ((DECISION, WARNING, WARNING, WARNING), ("accept",)),
    # parameters
    "poor-parameters": ((DECISION, NOTE, NOTE, NOTE), ("accept",)),
    "fair-parameters": ((WARNING, NOTE, NOTE, NOTE), ()),
    "no-parameters": ((STOP, NOTE, NOTE, NOTE), ()),
    "stereo-mismatch": ((DECISION, NOTE, NOTE, NOTE), ("accept",)),
    "charge-fractional": ((STOP, NOTE, NOTE, NOTE), ()),
    # coordinates
    "clash": ((STOP, DECISION, NOTE, WARNING), ("accept",)),
    "strained": ((DECISION, NOTE, NOTE, NOTE), ("accept",)),
    "hand-changed": ((STOP, STOP, STOP, STOP), ()),
    "peptide-flipped": ((STOP, STOP, STOP, STOP), ()),
    "not-converged": ((DECISION, NOTE, NOTE, NOTE), ("accept",)),
    # how the file was read
    "water-in-loop": ((NOTE, WARNING, NOTE, STOP), ()),
    "on-axis": ((NOTE, NOTE, NOTE, NOTE), ()),
    "residue-alternative": ((NOTE, NOTE, NOTE, NOTE), ()),
    "conformer-mixed": ((WARNING, WARNING, WARNING, WARNING), ()),
    "repeated-atom": ((WARNING, WARNING, WARNING, WARNING), ()),
    "models-differ": ((NOTE, NOTE, NOTE, NOTE), ()),
}
UNKNOWN = ((DECISION,) * 4, ("accept",))

# Sets of procedures for runs over many structures. `loops` never trusts a doubtful loop.
PROFILES = {
    "loops": {"missing-loop": "cap", "doubtful-loop": "cap", "guessed-loop": "cap"},
}


class NeedsDecision(CrimmError):
    """Nothing was written. The message lists what to decide."""


@dataclasses.dataclass(frozen=True)
class Finding:
    kind: str
    where: str
    detail: str
    level: str
    procedures: tuple[str, ...] = ()
    chosen: str = ""

    @property
    def open(self) -> bool:
        return self.level == STOP or (self.level == DECISION and not self.chosen)

    def __str__(self) -> str:
        text = f"{self.level:8} {self.kind} {self.where}: {self.detail}"
        if self.chosen:
            return f"{text} [chosen: {self.chosen}]"
        if self.level == DECISION:
            return f"{text} [choose: {' or '.join(self.procedures)}]"
        return text


class Review:
    """The findings of one structure for one task.

    `allow` maps a kind of finding, or one of them as "missing-loop@A 52-66", to a procedure.
    """

    def __init__(self, task: str, allow: dict[str, str] | None = None):
        if task not in TASKS:
            raise ValueError(f"task must be one of {', '.join(TASKS)}, not {task!r}")
        self.task, self.allow, self.findings = task, dict(allow or {}), []
        for key, procedure in self.allow.items():
            kind = key.split("@")[0]
            _, known = RULES.get(kind, UNKNOWN)
            if procedure not in known:
                there = " and ".join(known) or "none"
                raise ValueError(f"{procedure!r} is no procedure for {kind}; there is {there}")

    def choice(self, kind: str, where: str = "") -> str:
        return self.allow.get(f"{kind}@{where}", self.allow.get(kind, ""))

    def add(self, kind: str, where: str, detail: str, near: bool = True) -> Finding:
        """Record a finding. `near` is for docking: at the binding site, or not known to be
        elsewhere."""
        levels, procedures = RULES.get(kind, UNKNOWN)
        column = {"md": 0, "docking": 1 if near else 2, "dataset": 3}[self.task]
        level = levels[column]
        chosen = self.choice(kind, where) if level == DECISION else ""
        finding = Finding(kind, where, detail, level, procedures, chosen)
        self.findings.append(finding)
        return finding

    def copy(self) -> "Review":
        other = Review(self.task, self.allow)
        other.findings = list(self.findings)
        return other

    __repr__ = __str__ = lambda self: self.table()

    @property
    def open(self) -> list[Finding]:
        return [f for f in self.findings if f.open]

    def require_clear(self) -> None:
        if self.open:
            raise NeedsDecision("\n".join(str(f) for f in self.open))

    def table(self) -> str:
        """Everything above a note, the most severe first."""
        order = sorted(self.findings, key=lambda f: -LEVELS.index(f.level))
        return "\n".join(str(f) for f in order if f.level != NOTE) or "nothing to decide"

    def save(self, path: Path, **facts) -> None:
        rows = [dataclasses.asdict(f) | {"open": f.open} for f in self.findings]
        state = "stopped" if self.open else "clear"
        data = {"task": self.task, "state": state, "allow": self.allow, "findings": rows}
        path.write_text(json.dumps(data | facts, indent=1, default=lambda x: x.item()))


def parse_allow(words: list[str], profile: str = "") -> dict[str, str]:
    """`kind=procedure` or `kind@place=procedure`, on top of a profile."""
    out = dict(PROFILES[profile]) if profile else {}
    for word in words:
        key, _, procedure = word.partition("=")
        out[key] = procedure
    return out
