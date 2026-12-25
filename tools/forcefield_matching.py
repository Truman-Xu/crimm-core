"""Feasibility study for the proposed force-field layer (docs/DESIGN.md, layer 5).

    python tools/forcefield_matching.py <crimm>/crimm/Data/toppar

Counts the polymer components of the CCD that have a CHARMM template with the same graph.
Templates are the residues of the RTF files, and each amino acid or nucleotide with each
patch that fits it. Heavy atoms are labelled by element and number of hydrogens. Needs
networkx. This is a study, not part of the package.
"""

import collections
import sys
from pathlib import Path

import networkx as nx
from crimm_core.components import ComponentLibrary
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash
from networkx.algorithms.isomorphism import categorical_node_match

RESIDUE_FILES = ("prot", "na", "prot_modify_res", "na_rna_modified")
MASS_FILES = ("prot", "na", "cgenff")
MASSES = {
    1.008: "H", 12.011: "C", 14.007: "N", 15.9994: "O", 18.998: "F", 30.974: "P", 32.06: "S",
    35.453: "Cl", 55.847: "Fe", 65.37: "Zn", 78.96: "Se", 79.904: "Br", 126.9045: "I",
}  # fmt: skip
STANDARD = (
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
    "A C G U DA DC DG DT"
)
PROBES = "MSE SEP TPO PTR M3L ALY HYP CSO KCX PCA PSU 5MU 5MC OMG 1MA H2U 2MG OMC 4SU DAL CRO LLP"


class Definition:
    """A RESI or PRES entry of an RTF file."""

    def __init__(self, is_patch: bool):
        self.is_patch = is_patch
        self.atoms: dict[str, str] = {}  # name -> atom type
        self.bonds: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def patched_with(self, patch: "Definition") -> "Definition | None":
        """This residue with a patch applied; None if the patch does not fit it."""
        if not self.atoms.keys() >= set(patch.deleted):
            return None
        result = Definition(is_patch=False)
        result.atoms = {n: t for n, t in self.atoms.items() if n not in patch.deleted}
        result.atoms |= patch.atoms
        ends = {n for bond in patch.bonds for n in bond if n[0] not in "+-"}
        if not result.atoms.keys() >= ends:
            return None
        result.bonds = self.bonds + patch.bonds
        return result


def read_rtf(path: Path, masses: dict[str, float]) -> dict[str, Definition]:
    """The definitions of an RTF file; its MASS lines are added to `masses`."""
    definitions: dict[str, Definition] = {}
    current = None
    for line in path.read_text(errors="replace").upper().splitlines():
        words = line.split("!")[0].split()
        if not words:
            continue
        keyword = words[0][:4]
        if keyword == "MASS":
            masses[words[2]] = float(words[3])
        elif keyword in ("RESI", "PRES"):
            current = definitions[words[1]] = Definition(keyword == "PRES")
        elif current is None:
            continue
        elif keyword == "ATOM":
            current.atoms[words[1]] = words[2]
        elif keyword in ("BOND", "DOUB", "TRIP", "AROM"):
            current.bonds += zip(words[1::2], words[2::2], strict=False)
        elif keyword == "DELE" and words[1].startswith("ATOM"):
            current.deleted.append(words[2])
    return definitions


def element_of(mass: float) -> str:
    if mass < 0.5:
        return "LP"
    return MASSES[min(MASSES, key=lambda known: abs(known - mass))]


def labelled_graph(elements: dict, bonds) -> nx.Graph:
    """Heavy atoms labelled with element and hydrogen count. "LP" atoms are ignored."""
    full = nx.Graph()
    full.add_nodes_from(elements)
    full.add_edges_from((a, b) for a, b in bonds if a in elements and b in elements)
    heavy = [a for a, e in elements.items() if e not in ("H", "LP")]
    graph = nx.Graph(full.subgraph(heavy))
    for atom in heavy:
        hydrogens = sum(elements[n] == "H" for n in full[atom])
        graph.nodes[atom]["label"] = f"{elements[atom]}{hydrogens}"
    return graph


def graph_key(graph: nx.Graph) -> str:
    return weisfeiler_lehman_graph_hash(graph, node_attr="label")


def load_templates(toppar: Path) -> dict[str, list[tuple[str, nx.Graph]]]:
    masses: dict[str, float] = {}
    for name in MASS_FILES:
        read_rtf(toppar / f"{name}.rtf", masses)
    files = {name: read_rtf(toppar / f"{name}.rtf", masses) for name in RESIDUE_FILES}
    variants = []  # names may repeat across files
    for name, definitions in files.items():
        base = files["prot" if name.startswith("prot") else "na"]
        for title, definition in definitions.items():
            if not definition.is_patch:
                variants.append((title, definition))
                continue
            for residue, plain in base.items():
                if not plain.is_patch and (made := plain.patched_with(definition)):
                    variants.append((f"{residue}+{title}", made))
    templates = collections.defaultdict(list)
    for title, definition in variants:
        if not all(kind in masses for kind in definition.atoms.values()):
            continue
        elements = {n: element_of(masses[kind]) for n, kind in definition.atoms.items()}
        graph = labelled_graph(elements, definition.bonds)
        if len(graph) > 1:
            templates[graph_key(graph)].append((title, graph))
    return templates


def component_graph(library: ComponentLibrary, name: str) -> nx.Graph:
    """A CCD component as a link of a chain, with its phosphates and carboxylates ionised."""
    one = library.take(library.find([name]))
    atoms, bonds = one.atoms, one.bonds
    elements = {
        i: element
        for i, (element, leaves) in enumerate(
            zip(atoms.element.tolist(), atoms.leaving.tolist(), strict=True)
        )
        if not leaves
    }
    full = nx.Graph()
    for a, b, order in zip(bonds.a.tolist(), bonds.b.tolist(), bonds.order.tolist(), strict=True):
        full.add_edge(a, b, order=order)

    def is_acidic(hydrogen) -> bool:
        for oxygen in full[hydrogen]:
            for center in set(full[oxygen]) - {hydrogen}:
                double = any(
                    elements.get(o) == "O" and full.edges[center, o]["order"] == 2
                    for o in set(full[center]) - {oxygen}
                )
                if elements.get(oxygen) == "O" and elements.get(center) in "CPS" and double:
                    return True
        return False

    acidic = [i for i, e in elements.items() if e == "H" and i in full and is_acidic(i)]
    elements |= dict.fromkeys(acidic, "LP")
    return labelled_graph(elements, full.edges)


def main(toppar: Path) -> None:
    templates = load_templates(toppar)
    library = ComponentLibrary.ccd()
    same_label = categorical_node_match("label", None)

    def find(name: str) -> list[str]:
        graph = component_graph(library, name)
        if len(graph) < 2:
            return []
        candidates = templates.get(graph_key(graph), [])
        return [t for t, g in candidates if nx.is_isomorphic(graph, g, node_match=same_label)]

    print(f"{sum(map(len, templates.values()))} templates")
    for title, names in (("standard", STANDARD), ("modified", PROBES)):
        found = {name: "/".join(find(name)[:3]) or "-" for name in names.split()}
        print(f"{title}:", ", ".join(f"{k}={v}" for k, v in found.items()))
    entries = library.entries
    polymer = [
        name
        for name, kind in zip(entries.name.tolist(), entries.type.tolist(), strict=True)
        if kind.endswith(("linking", "terminus")) and "saccharide" not in kind
    ]
    print(f"{sum(bool(find(name)) for name in polymer)} of {len(polymer)} polymer components")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
