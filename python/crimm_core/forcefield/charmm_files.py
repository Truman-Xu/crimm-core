"""Read CHARMM topology (RTF), parameter (PRM) and stream (STR) files.

Only the syntax is dealt with here. What a patch means is worked out in `templates`.
"""

import dataclasses
import re

SECTIONS = {
    "BOND": "bonds", "ANGL": "angles", "THET": "angles", "DIHE": "dihedrals", "PHI": "dihedrals",
    "IMPR": "impropers", "IMPH": "impropers", "CMAP": "cmaps", "NONB": "nonbonded",
    "NBON": "nonbonded", "NBFI": "pairs", "HBON": None, "ATOM": "atoms", "END": None,
}  # fmt: skip


@dataclasses.dataclass
class Definition:
    """A RESI or PRES entry. Atom names are kept as written, in upper case."""

    name: str
    is_patch: bool
    charge: float
    source: str  # the file it is from
    comment: str = ""
    atoms: dict[str, tuple[str, float]] = dataclasses.field(default_factory=dict)  # type, charge
    groups: list[list[str]] = dataclasses.field(default_factory=list)
    bonds: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    impropers: list[tuple[str, ...]] = dataclasses.field(default_factory=list)
    cmaps: list[tuple[str, ...]] = dataclasses.field(default_factory=list)
    deleted: list[str] = dataclasses.field(default_factory=list)
    centers: list[tuple[str, str, str, str, float]] = dataclasses.field(default_factory=list)
    # ^ (i, j, center, l, dihedral) of the internal coordinates that define a chirality
    has_lone_pairs: bool = False


@dataclasses.dataclass
class Parameters:
    """Force constants by atom type, in the units of the files (kcal/mol, Angstrom, degree)."""

    bonds: dict[tuple, tuple[float, float]] = dataclasses.field(default_factory=dict)
    angles: dict[tuple, tuple[float, float, float, float]] = dataclasses.field(default_factory=dict)
    dihedrals: dict[tuple, dict[int, tuple[float, float]]] = dataclasses.field(default_factory=dict)
    impropers: dict[tuple, tuple[float, int, float]] = dataclasses.field(default_factory=dict)
    cmaps: dict[tuple, list[float]] = dataclasses.field(default_factory=dict)
    nonbonded: dict[str, tuple[float, float, float, float]] = dataclasses.field(
        default_factory=dict
    )
    pairs: dict[tuple, tuple[float, float]] = dataclasses.field(default_factory=dict)  # NBFIX


@dataclasses.dataclass
class CharmmFiles:
    """The content of any number of files; later ones replace earlier ones, as in CHARMM."""

    masses: dict[str, float] = dataclasses.field(default_factory=dict)
    definitions: list[Definition] = dataclasses.field(default_factory=list)
    parameters: Parameters = dataclasses.field(default_factory=Parameters)
    unread: list[str] = dataclasses.field(default_factory=list)

    def read(self, text: str, source: str) -> None:
        """Read a file. A stream file may hold a topology part and a parameter part."""
        lines = [line.split("!")[0].strip() for line in text.splitlines()]
        comments = [line.partition("!")[2].strip() for line in text.splitlines()]
        parts, start = [], 0
        for i, line in enumerate(lines):
            if re.match(r"(?i)read\s+(rtf|para)", line):
                parts.append((start, i))
                start = i + 1
        parts.append((start, len(lines)))
        for a, b in parts:
            opening = lines[a - 1].lower() if a else ""
            is_parameters = "para" in opening or (not opening and source.lower().endswith("prm"))
            reader = self._read_parameters if is_parameters else self._read_topology
            reader(lines[a:b], comments[a:b], source)

    # ----------------------------------------------------------------------- topology

    def _read_topology(self, lines, comments, source) -> None:
        current = None
        for line, comment in zip(lines, comments, strict=True):
            words = line.upper().split()
            if not words or words[0].startswith("*"):
                continue
            key, rest = words[0][:4], words[1:]
            if key == "MASS":
                self.masses[rest[1]] = float(rest[2])
            elif key in ("RESI", "PRES"):
                charge = float(rest[1]) if len(rest) > 1 else 0.0
                current = Definition(rest[0], key == "PRES", charge, source, comment)
                self.definitions.append(current)
            elif key == "END":
                break
            elif current is None:
                continue
            elif key == "ATOM":
                if not current.groups:
                    current.groups.append([])
                current.atoms[rest[0]] = (rest[1], float(rest[2]))
                current.groups[-1].append(rest[0])
            elif key == "GROU":
                current.groups.append([])
            elif key in ("BOND", "DOUB", "TRIP", "AROM"):
                current.bonds += zip(rest[::2], rest[1::2], strict=False)
            elif key in ("IMPR", "IMPH"):
                current.impropers += zip(*(rest[k::4] for k in range(4)), strict=False)
            elif key == "CMAP":
                current.cmaps.append(tuple(rest[:8]))
            elif key == "DELE":
                if rest[0].startswith("ATOM"):
                    current.deleted.append(rest[1])
            elif key in ("IC", "BILD"):
                if rest[2].startswith("*"):
                    current.centers.append((*rest[:2], rest[2][1:], rest[3], float(rest[6])))
            elif key == "LONE":
                current.has_lone_pairs = True

    # --------------------------------------------------------------------- parameters

    def _read_parameters(self, lines, _comments, source) -> None:
        section, continued, grid = None, False, None
        for line in lines:
            words = line.upper().split()
            if not words or words[0].startswith("*"):
                continue
            if continued:  # the options of NONBONDED go on
                continued = line.endswith("-")
                continue
            key = words[0][:4]
            if key in SECTIONS and not (section and _is_row(section, words)):
                section = SECTIONS[key]
                continued = line.endswith("-")
                continue
            if section is None:
                continue
            try:
                grid = self._read_row(section, words, grid)
            except (ValueError, IndexError):
                self.unread.append(f"{source}: {line}")

    def _read_row(self, section, words, grid):
        table = self.parameters
        if section == "atoms":
            if words[0] == "MASS":
                self.masses[words[2]] = float(words[3])
        elif section == "bonds":
            table.bonds[_either_way(words[:2])] = (float(words[2]), float(words[3]))
        elif section == "angles":
            urey_bradley = tuple(map(float, words[5:7])) if len(words) > 6 else (0.0, 0.0)
            table.angles[_either_way(words[:3])] = (float(words[3]), float(words[4]), *urey_bradley)
        elif section == "dihedrals":
            terms = table.dihedrals.setdefault(_either_way(words[:4]), {})
            terms[int(words[5])] = (float(words[4]), float(words[6]))
        elif section == "impropers":
            force = (float(words[4]), int(words[5]), float(words[6]))
            table.impropers[_either_way(words[:4])] = force
        elif section == "cmaps":
            if len(words) == 9 and not _is_number(words[0]):
                grid = table.cmaps[tuple(words[:8])] = []
            else:
                grid.extend(map(float, words))
        elif section == "nonbonded":
            epsilon, radius = float(words[2]), float(words[3])
            special = (float(words[5]), float(words[6])) if len(words) > 6 else (epsilon, radius)
            table.nonbonded[words[0]] = (epsilon, radius, *special)
        elif section == "pairs":
            table.pairs[_either_way(words[:2])] = (float(words[2]), float(words[3]))
        return grid


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


COLUMNS = {"bonds": 2, "angles": 3, "dihedrals": 4, "impropers": 4, "nonbonded": 1, "pairs": 2}


def _is_row(section, words) -> bool:
    """Whether a line is data although it starts like a keyword (an atom type "PHI1")."""
    n = COLUMNS.get(section)
    return (
        n is not None and len(words) > n + 1 and _is_number(words[n]) and _is_number(words[n + 1])
    )


def _either_way(types) -> tuple:
    """The same key for a term read from either end."""
    types = tuple(types)
    return min(types, types[::-1])
