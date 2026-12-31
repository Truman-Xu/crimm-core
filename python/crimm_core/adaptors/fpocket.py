"""Optional fpocket 4.x CLI adaptor. No executable is downloaded on import or use.

    models = fpocket.predict(receptor)
    if models:
        selected = prep.select_pocket(model=models[0], radius=6)

Use the same coordinate frame for prediction and selection. Scores and volumes are
fpocket's own (including Monte Carlo variation), not binding probabilities.
"""

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .._native import neighbors
from ..errors import StructureError
from ..structure import Structure
from ..write import write_cif


@dataclass(frozen=True, eq=False)
class Pocket:
    """One ranked pocket. Alpha sphere centers and radii in Å, reported volume in Å³."""

    rank: int
    score: float
    druggability: float
    volume: float
    points: np.ndarray
    radii: np.ndarray


def read(directory) -> tuple[Pocket, ...]:
    """Read an existing fpocket *_out directory with info and pocket*_vert.pqr files."""
    folder = Path(directory)
    files = list(folder.glob("*_info.txt"))
    if len(files) != 1:
        raise StructureError(f"expected one fpocket *_info.txt in {folder}")
    parts = re.split(r"(?m)^Pocket\s+(\d+)\s*:\s*", files[0].read_text())
    results = []
    for number, text in zip(parts[1::2], parts[2::2], strict=True):
        path = folder / "pockets" / f"pocket{number}_vert.pqr"
        try:
            fields = {
                k.strip(): v.strip()
                for k, v in (line.split(":", 1) for line in text.splitlines() if ":" in line)
            }
            rows = [
                # Adjacent 8-column coordinates can touch, e.g. 209.510-123.701.
                [line[30:38], line[38:46], line[46:54], *line[54:].split()]
                for line in path.read_text().splitlines()
                if line.startswith(("ATOM  ", "HETATM"))
            ]
            values = np.array(rows, float)
            n = int(fields["Number of Alpha Spheres"])
            stats = [float(fields[k]) for k in ("Score", "Druggability Score", "Volume")]
            if (
                n < 1
                or values.shape != (n, 5)
                or not np.isfinite(values).all()
                or not np.isfinite(stats).all()
                or (values[:, 4] <= 0).any()
            ):
                raise ValueError("invalid alpha spheres or scores")
            values.flags.writeable = False
            results.append(Pocket(int(number), *stats, values[:, :3], values[:, 4]))
        except (OSError, ValueError, KeyError) as error:
            raise StructureError(f"invalid fpocket result {path}: {error}") from error
    if not results or [p.rank for p in results] != list(range(1, len(results) + 1)):
        raise StructureError("missing or inconsistent fpocket ranks")
    return tuple(results)


def predict(
    receptor: Structure, *, program="fpocket", directory=None, timeout: float = 120
) -> tuple[Pocket, ...]:
    """Run fpocket on the first protein conformer without hydrogen, ligands or water.

    Output is temporary unless `directory` is given. The latter must be empty. Use
    `program` for an explicit executable path. Timeout in seconds. No pockets returns ().
    """
    exe = shutil.which(str(program))
    if not exe:
        raise StructureError("install fpocket 4.x or set program to its executable path")
    if directory is None:
        with TemporaryDirectory() as folder:
            return predict(receptor, program=exe, directory=folder, timeout=timeout)
    s = receptor.model(0).conformer()
    kept = s.mask(kind="protein") & ~np.isin(s.atoms.element, ("H", "D"))
    if not kept.any():
        raise StructureError("fpocket needs protein atoms")
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise StructureError("use an empty directory for fpocket")
    write_cif(s[kept], folder / "receptor.cif")
    try:
        result = subprocess.run(
            [str(Path(exe).resolve()), "-f", "receptor.cif", "-w", "p"],
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise StructureError(
            f"fpocket failed: {error}: {str(getattr(error, 'stderr', ''))[-300:]}"
        ) from error
    if "no pockets found" in result.stdout.lower():
        return ()
    return read(folder / "receptor_out")


def nearest(models, seeds, *, cutoff: float = 4.0) -> Pocket | None:
    """Closest alpha sphere to any seed within cutoff Å; ties favor the higher rank."""
    points = np.atleast_2d(np.asarray(seeds, float))
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
        or not np.isfinite(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("expected finite xyz points and a positive cutoff")
    best, distance = None, (np.inf, np.inf)
    for pocket in models:
        pairs = neighbors(points, pocket.points, cutoff)
        if len(pairs):
            delta = points[pairs[:, 0]] - pocket.points[pairs[:, 1]]
            key = (np.linalg.norm(delta, axis=1).min(), pocket.rank)
            if key < distance:
                best, distance = pocket, key
    return best
