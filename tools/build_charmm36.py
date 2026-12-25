"""Bundle CHARMM36 topology and parameter files as python/crimm_core/forcefield/charmm36.zip.

    python tools/build_charmm36.py <crimm>/crimm/Data/toppar <charmm>/toppar

The files are those of the CHARMM36 distribution (https://mackerell.umaryland.edu), as split
into topology and parameters by crimm. `water_ions.str` is the original stream file: the
split one lost the pair corrections between ions and carboxylates. `prot_na_combined.str`,
with the phosphorylated amino acids, comes from the distribution itself.
"""

import sys
import zipfile
from pathlib import Path

from crimm_core.forcefield.system import CHARMM36

if __name__ == "__main__":
    source, distribution = map(Path, sys.argv[1:3])
    paths = {name: source / name for name in CHARMM36}
    combined = "stream/prot/toppar_all36_prot_na_combined.str"
    paths["prot_na_combined.str"] = distribution / combined
    target = Path(__file__).parents[1] / "python/crimm_core/forcefield/charmm36.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in paths.items():
            entry = zipfile.ZipInfo(name)  # without a date, so that the bundle is reproducible
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")
