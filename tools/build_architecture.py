"""Build docs/architecture.html, the interactive chart of modules and data structures.

    python tools/build_architecture.py

Imports, fields, signatures and line numbers are read from the source. The flow diagrams
are drawn by hand in tools/architecture.html; every function or class they name must exist.
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "python/crimm_core"
TEMPLATE = ROOT / "tools/architecture.html"
TARGET = ROOT / "docs/architecture.html"


def module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE).with_suffix("").parts
    return ".".join(p for p in parts if p != "__init__") or "crimm_core"


def first_paragraph(node) -> str:
    return " ".join((ast.get_docstring(node) or "").split("\n\n")[0].split())


def signature(node: ast.FunctionDef) -> str:
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"({ast.unparse(node.args)}){returns}"


def fields(node: ast.ClassDef, lines: list[str]) -> list[dict]:
    """Annotated fields with the comment on their line."""
    found = []
    for item in node.body:
        if isinstance(item, ast.AnnAssign):
            comment = lines[item.end_lineno - 1][item.end_col_offset :].partition("#")[2].strip()
            names = {"name": ast.unparse(item.target), "type": ast.unparse(item.annotation)}
            found.append(names | {"note": comment})
    return found


def imports(tree: ast.Module, package: tuple[str, ...], modules: set[str]) -> list[dict]:
    """Imports of other modules of the package; lazy ones are inside a function."""
    at_top = {id(n) for n in tree.body}
    found: dict[str, dict] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        base = package[: len(package) - node.level + 1]
        for alias in node.names:
            target = ".".join((*base, *filter(None, [node.module])))
            if (inner := ".".join(filter(None, [target, alias.name]))) in modules:
                target = inner
            entry = found.setdefault(target, {"to": target, "names": [], "lazy": True})
            entry["names"].append(alias.name)
            entry["lazy"] &= id(node) not in at_top
    return list(found.values())


def describe() -> dict:
    paths = {module_name(p): p for p in sorted(PACKAGE.rglob("*.py"))}
    modules, items = {}, {}
    for name, path in paths.items():
        text = path.read_text()
        tree, lines = ast.parse(text), text.splitlines()
        file = str(path.relative_to(ROOT))
        package = path.relative_to(PACKAGE).parent.parts
        modules[name] = {
            "doc": first_paragraph(tree),
            "file": file,
            "lines": len(lines),
            "imports": imports(tree, package, {*paths, "_native"}),
            "public": [
                n.name
                for n in tree.body
                if isinstance(n, ast.ClassDef | ast.FunctionDef) and n.name[0] != "_"
            ],
        }

        def add(node, qualified, module=name, file=file, lines=lines):
            item = {"file": file, "line": node.lineno, "doc": first_paragraph(node)}
            if isinstance(node, ast.ClassDef):
                item |= {"fields": fields(node, lines), "methods": []}
                for inner in node.body:
                    if isinstance(inner, ast.FunctionDef):
                        add(inner, f"{qualified}.{inner.name}")
                        if inner.name[0] != "_":
                            item["methods"].append(inner.name)
            else:
                item["signature"] = signature(node)
            items[f"{module}:{qualified}"] = item

        for node in tree.body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef):
                add(node, node.name)
    rust = sorted((ROOT / "src").glob("*.rs"))
    modules["_native"] = {
        "doc": "Rust core: the CIF parser, paths and components of the bond graph, and the "
        "search for close atoms.",
        "file": "src/lib.rs",
        "lines": sum(len(p.read_text().splitlines()) for p in rust),
        "imports": [],
        "public": ["parse", "enumerate_paths", "connected_components", "neighbors"],
    }
    return {"modules": modules, "items": items}


def main() -> None:
    code, template = describe(), TEMPLATE.read_text()
    named = set(re.findall(r'"([\w.]+:[\w.]+)"', template))
    unknown = sorted(named - code["items"].keys())
    listed = set(
        re.findall(r'"([\w.]+)"', template.partition("const PLACES")[2].partition("];")[0])
    )
    forgotten = sorted(code["modules"].keys() - listed - {"crimm_core", "adaptors", "forcefield"})
    if unknown or forgotten:
        sys.exit(f"not in the source: {unknown}; modules not in the chart: {forgotten}")
    run = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "python", "src"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )  # fmt: skip
    code["commit"] = run.stdout.strip()
    data = json.dumps(code, separators=(",", ":")).replace("</", "<\\/")
    TARGET.write_text(template.replace("/*CODE*/null", data))
    print(f"{TARGET} ({TARGET.stat().st_size / 1000:.0f} kB, {len(named)} references checked)")


if __name__ == "__main__":
    main()
