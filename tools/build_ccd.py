"""Build python/crimm_core/ccd.npz from the wwPDB Chemical Component Dictionary.

    python tools/build_ccd.py components.cif.gz

The dictionary: https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
"""

import sys
from pathlib import Path

from crimm_core import cif
from crimm_core.components import ComponentLibrary

if __name__ == "__main__":
    library = ComponentLibrary.from_blocks(cif.read(sys.argv[1]).blocks)
    target = Path(__file__).parents[1] / "python" / "crimm_core" / "ccd.npz"
    library.save(target)
    print(f"{library} -> {target} ({target.stat().st_size / 1e6:.1f} MB)")
