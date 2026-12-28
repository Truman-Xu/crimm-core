"""Rust core: CIF tables and bond-graph kernels."""

import numpy as np
from numpy.typing import NDArray

class CifError(ValueError):
    """The text is not valid CIF. The message starts with the line number."""

class Document:
    @property
    def blocks(self) -> list[Block]: ...

class Block:
    """A data block. Indexing by category gives its table, without rows if absent."""

    @property
    def name(self) -> str: ...
    @property
    def categories(self) -> list[str]: ...
    def __contains__(self, category: str) -> bool: ...
    def __getitem__(self, category: str) -> Table: ...

class Table:
    """One category. `missing` replaces `?` and `.`, and stands in for an absent column;
    without it an absent column raises KeyError and a missing number ValueError."""

    @property
    def name(self) -> str: ...
    @property
    def columns(self) -> list[str]: ...
    def __len__(self) -> int: ...
    def __contains__(self, column: str) -> bool: ...
    def codes(self, column: str, missing: str | None = None) -> tuple[NDArray[np.int32], list[str]]:
        """Dictionary-encoded text: a code per row, and the distinct values."""
    def floats(self, column: str, missing: float | None = None) -> NDArray[np.float64]: ...
    def ints(self, column: str, missing: int | None = None) -> NDArray[np.int64]: ...
    def rows(self, *columns: str) -> list[list[str | None]]: ...

def parse(data: bytes) -> Document: ...
def enumerate_paths(
    n_atoms: int, bonds: NDArray[np.int32]
) -> tuple[NDArray[np.int32], NDArray[np.int32]]: ...
def connected_components(n_atoms: int, bonds: NDArray[np.int32]) -> NDArray[np.int32]: ...
def neighbors(
    queries: NDArray[np.float64], xyz: NDArray[np.float64], cutoff: float
) -> NDArray[np.int32]:
    """Pairs (row of `queries`, row of `xyz`) at most `cutoff` apart, sorted. Points that
    are not finite have no neighbours."""

class Energy:
    """An energy function of `n_atoms` atoms, filled term by term. Energies are in kcal/mol,
    distances in Angstrom, angles in radians; atoms are arrays of shape (terms, atoms)."""

    def __init__(self, n_atoms: int) -> None: ...
    def bonds(self, kind: str, atoms: NDArray, k: NDArray, r0: NDArray) -> None:
        """k (r - r0)^2; kind is "bond", "urey-bradley" or "restraint"."""
    def angles(self, kind: str, atoms: NDArray, k: NDArray, theta0: NDArray) -> None:
        """k (theta - theta0)^2; kind is "angle" or "restraint"."""
    def dihedrals(self, kind: str, atoms: NDArray, k: NDArray, n: NDArray, delta: NDArray) -> None:
        """k (1 + cos(n phi - delta)), or k (phi - delta)^2 where n is 0; kind is "dihedral",
        "improper", "restraint" or "guard"."""
    def hands(self, atoms: NDArray, k: NDArray, sign: NDArray, floor: NDArray) -> None:
        """Keep `sign` * the volume of three neighbours seen from the first atom above `floor`."""
    def cmaps(self, atoms: NDArray, map: NDArray, maps: NDArray) -> None:
        """Maps of shape (maps, n, n), from -180 degrees, over the dihedrals of eight atoms."""
    def anchors(self, atoms: NDArray, k: NDArray, at: NDArray) -> None:
        """k |x - at|^2."""
    def fourth(self, atoms: NDArray, charge: NDArray, depth: NDArray, reach: NDArray) -> None:
        """Pairs with values of their own: product of charges, well depth, its distance."""
    def nonbonded(
        self,
        charge: NDArray,
        kind: NDArray,
        depth: NDArray,
        reach: NDArray,
        excluded: NDArray,
        cutoff: float,
        switch: float,
    ) -> None: ...
    def restrict(self, free: NDArray[np.bool_]) -> None:
        """Leave out terms that cannot change when only `free` atoms move."""
    def compute(
        self,
        xyz: NDArray[np.float64],
        free: NDArray[np.bool_],
        soft: float = 0.0,
        guards: bool = False,
    ) -> tuple[dict[str, float], NDArray[np.float64]]:
        """The energy of each term, and the gradient."""
    def minimize(
        self,
        xyz: NDArray[np.float64],
        free: NDArray[np.bool_],
        soft: float,
        guards: bool,
        steps: int,
        tolerance: float,
        reach: float,
    ) -> tuple[NDArray[np.float64], dict[str, float], int, float]:
        """Coordinates, energy of each term, steps taken, and root mean square gradient."""
