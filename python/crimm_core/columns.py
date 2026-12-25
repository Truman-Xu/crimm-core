"""Tables of equally long, read-only NumPy columns."""

import dataclasses
import html
from typing import Self

import numpy as np


@dataclasses.dataclass(frozen=True, eq=False)
class Columns:
    """Base class: a subclass declares its columns as dataclass fields.

    Columns are read-only so that structures can share them. Derive a changed table with
    `replace`, and a selection of rows by indexing with a slice, mask or index array.
    """

    def __post_init__(self):
        lengths = {}
        for field in dataclasses.fields(self):
            column = np.asarray(getattr(self, field.name))
            if column.flags.writeable:
                column = column.view()
                column.flags.writeable = False
            object.__setattr__(self, field.name, column)
            lengths[field.name] = len(column)
        if len(set(lengths.values())) > 1:
            raise ValueError(f"columns of {type(self).__name__} differ in length: {lengths}")

    def _columns(self) -> dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def __len__(self) -> int:
        return len(getattr(self, dataclasses.fields(self)[0].name))

    def __getitem__(self, rows) -> Self:
        return type(self)(**{name: column[rows] for name, column in self._columns().items()})

    def __repr__(self) -> str:
        names = ", ".join(self._columns())
        return f"<{type(self).__name__}: {len(self)} rows of {names}>"

    def to_dict(self) -> dict[str, np.ndarray]:
        """The columns by name, e.g. for `pandas.DataFrame(table.to_dict())`."""
        return self._columns()

    def _repr_html_(self, most: int = 20) -> str:
        """The first rows as a table, for notebooks."""
        columns = {n: c for n, c in self._columns().items()}
        head = "".join(f"<th>{name}</th>" for name in ["", *columns])
        body = "".join(
            f"<tr><th>{i}</th>"
            + "".join(f"<td>{html.escape(_shown(c[i]))}</td>" for c in columns.values())
            + "</tr>"
            for i in range(min(len(self), most))
        )
        more = f"<p>{len(self)} rows</p>" if len(self) > most else ""
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{more}"

    def replace(self, **columns) -> Self:
        return dataclasses.replace(self, **columns)

    @classmethod
    def concatenate(cls, tables) -> Self:
        tables = list(tables)
        names = [f.name for f in dataclasses.fields(cls)]
        return cls(**{n: np.concatenate([getattr(t, n) for t in tables]) for n in names})


def _shown(value) -> str:
    return f"{value:.3f}" if isinstance(value, np.floating) else str(value)


def dense(*keys) -> tuple[np.ndarray, np.ndarray]:
    """Number the distinct rows of parallel integer arrays.

    Returns (label of every row, first row of every label); labels follow the order of
    first appearance.
    """
    combined = np.zeros(len(keys[0]), np.int64)
    size = 1
    for key in keys:
        key = np.asarray(key, np.int64)
        low, high = (int(key.min()), int(key.max())) if len(key) else (0, 0)
        span = high - low + 1
        if size * span >= 2**62:
            distinct, combined = np.unique(combined, return_inverse=True)
            size = len(distinct)
        combined = combined * span + (key - low)
        size *= span
    _, first, inverse = np.unique(combined, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[inverse], first[order]


def ranges(starts, counts) -> np.ndarray:
    """The concatenation of arange(start, start + count) over all pairs."""
    starts, counts = np.asarray(starts, np.int64), np.asarray(counts, np.int64)
    before = np.cumsum(counts) - counts
    return np.repeat(starts - before, counts) + np.arange(counts.sum())


def offsets(sorted_index, n: int) -> np.ndarray:
    """Where each of the values 0..n starts in a sorted index column (n + 1 entries)."""
    return np.searchsorted(sorted_index, np.arange(n + 1))
