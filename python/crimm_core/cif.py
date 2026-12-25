"""Read CIF files as tables, with no interpretation of their content."""

import os
from pathlib import Path

import numpy as np

from ._native import Block, CifError, Document, Table, parse

__all__ = ["Block", "CifError", "Document", "Table", "parse", "read", "strings"]


def read(source) -> Document:
    """Parse a path or an open file (text or binary); gzip is detected by content."""
    if isinstance(source, (str, os.PathLike)):
        data = Path(source).read_bytes()
    else:
        data = source.read()
        if isinstance(data, str):
            data = data.encode()
    return parse(data)


def strings(table: Table, column: str, missing: str | None = None) -> np.ndarray:
    """A column as a NumPy string array."""
    codes, categories = table.codes(column, missing)
    return np.array(categories, dtype=str)[codes] if categories else np.empty(0, "U1")
