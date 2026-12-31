"""The layers of docs/DESIGN.md: a module imports only from its own layer or those above."""

import ast
import subprocess
import sys
from pathlib import Path

import crimm_core
import pytest

PACKAGE = Path(crimm_core.__file__).parent
LAYERS = (
    ("errors", "review", "columns", "elements", "_native", "cif", "components"),
    ("structure", "conformers", "mmcif"),
    ("layout", "topology", "cavity"),
    (
        "geometry",
        "decisions",
        "protonation",
        "hydrogens",
        "completion",
        "rebuild",
        "editing",
        "prepare",
    ),
    ("forcefield", "minimize"),
    ("loops",),
    ("adaptors", "write", "viewer"),
    ("procedures",),
)
LAYER = {name: number for number, names in enumerate(LAYERS, start=1) for name in names}


def imported(path: Path) -> set[str]:
    """Modules of the package that a file imports when it is loaded. Imports inside functions
    are shortcuts such as `Structure.topology()`, and do not count."""
    package = path.relative_to(PACKAGE).parts[:-1]
    found = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) - node.level + 1]
            names = [node.module] if node.module else [a.name for a in node.names]
            found |= {(*base, *name.split("."))[0] for name in names}
    return found


@pytest.mark.parametrize("path", sorted(PACKAGE.rglob("*.py")), ids=lambda p: p.stem)
def test_imports_go_to_the_same_layer_or_above(path):
    own = path.relative_to(PACKAGE).with_suffix("").parts[0]
    if own == "__init__":
        return
    assert {m for m in imported(path) if LAYER[m] > LAYER[own]} == set()


def test_optional_packages_are_not_imported():
    code = "import sys, crimm_core, crimm_core.adaptors.charmm, crimm_core.adaptors.crimm;"
    code += "print(*{'crimm', 'openmm', 'torch', 'py3Dmol', 'scipy', 'rdkit'} & set(sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == []
