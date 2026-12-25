"""The record of what preparation decides, and the user's say in it."""

import dataclasses

import numpy as np

from .columns import Columns
from .errors import StructureError


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Decisions(Columns):
    """One row for every choice made while preparing a structure."""

    residue: np.ndarray  # row in the structure given to `prepare`
    label: np.ndarray  # the residue as people name it
    kind: np.ndarray  # replace, rebuild, terminus, break, valence or protonation
    atom: np.ndarray  # where in the residue; "" for the residue as a whole
    choice: np.ndarray
    options: np.ndarray  # what else could be chosen, separated by "|"
    reason: np.ndarray

    def __str__(self) -> str:
        rows = [tuple(self.to_dict())[1:]]
        rows += zip(*(c.tolist() for c in list(self.to_dict().values())[1:]), strict=True)
        width = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        return "\n".join(
            "  ".join(cell.ljust(w) for cell, w in zip(row, width, strict=True)).rstrip()
            for row in rows
        )


class Recorder:
    """Settles each choice, by the user's wish or else by the default, and records it."""

    def __init__(self, structure, wishes: dict[tuple[int, str, str], str]):
        self._structure = structure
        self._wishes = wishes
        self._used: set = set()
        self._rows: list[tuple] = []

    def settle(self, residue, kind, atom, default, options, reason) -> str:
        key = (int(residue), kind, atom)
        choice = default
        if key in self._wishes:
            self._used.add(key)
            choice, reason = self._wishes[key], "chosen by the user"
            if choice not in options and "*" not in options:
                raise StructureError(
                    f"{choice!r} is not possible for {kind} {atom} of "
                    f"{self._structure.label(key[0])}; choose one of: {', '.join(options)}"
                )
        self._rows.append((*key, choice, "|".join(options), reason))
        return choice

    def finish(self) -> Decisions:
        unused = self._wishes.keys() - self._used
        if unused:
            residue, kind, atom = min(unused)
            raise StructureError(
                f"there is nothing to decide about {kind} {atom} of "
                f"{self._structure.label(residue)} any more; another choice made it obsolete"
            )
        rows = sorted(self._rows, key=lambda row: row[0])
        residue, kind, atom, choice, options, reason = zip(*rows, strict=True) if rows else [()] * 6
        residue = np.array(residue, np.int64)
        label = [self._structure.label(r) for r in residue.tolist()]
        text = (np.array(c, str) for c in (label, kind, atom, choice, options, reason))
        return Decisions(residue, *text)
