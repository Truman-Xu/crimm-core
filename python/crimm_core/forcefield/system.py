"""A force field, and a topology with a force field applied to it."""

import collections
import dataclasses
import functools
import importlib.resources
import zipfile
from pathlib import Path
from typing import Self

import numpy as np

from ..columns import Columns
from ..errors import Issue, StructureError
from ..topology import Topology
from .assign import Assignment, assign_templates
from .charmm_files import CharmmFiles, Parameters
from .templates import TemplateLibrary

# In the order in which CHARMM should read them: later definitions replace earlier ones.
CHARMM36 = (
    *("prot.rtf", "prot.prm", "na.rtf", "na.prm", "carb.rtf", "carb.prm", "lipid.rtf"),
    *("lipid.prm", "cgenff.rtf", "cgenff.prm", "water_ions.str", "moreions.rtf", "moreions.prm"),
    *("prot_modify_res.rtf", "prot_modify_res.prm", "na_rna_modified.rtf"),
    *("na_rna_modified.prm", "prot_heme.rtf", "prot_heme.prm", "carb_glycopeptide.rtf"),
    *("carb_glycopeptide.prm", "lipid_cholesterol.rtf", "lipid_cholesterol.prm"),
    *("lipid_sphingo.rtf", "lipid_sphingo.prm", "prot_na_combined.str"),
)

ALPHA = 2  # the place of CA among the atoms of a CMAP term
STRAIGHT = 0.57  # degrees from 0 or 180, as in CHARMM
SIDES = ("+", "-", "~")  # first letters of the names of atoms in other residues


class ForceField:
    """Templates and parameters read from CHARMM files."""

    def __init__(self, sources: dict[str, str]):
        """`sources` maps file names to their text, in reading order."""
        self.sources = dict(sources)
        self.files = CharmmFiles()
        for name, text in self.sources.items():
            self.files.read(text, name)
        self.templates = TemplateLibrary(self.files)

    def __repr__(self) -> str:
        n = sum(not d.is_patch for d in self.files.definitions)
        return f"<ForceField: {n} residues from {len(self.sources)} files>"

    @classmethod
    @functools.lru_cache(maxsize=1)
    def charmm36(cls) -> Self:
        """The bundled CHARMM36 files: proteins, nucleic acids, carbohydrates, lipids,
        modified residues, water, ions, and the model compounds of CGenFF."""
        path = importlib.resources.files(__package__) / "charmm36.zip"
        with importlib.resources.as_file(path) as p, zipfile.ZipFile(p) as archive:
            return cls({n: archive.read(n).decode("utf-8", "replace") for n in CHARMM36})

    def read(self, *paths) -> Self:
        """This force field with more files, such as the stream file CGenFF made for a
        ligand."""
        texts = {Path(p).name: Path(p).read_text(errors="replace") for p in paths}
        return type(self)(self.sources | texts)

    def assign(self, topology: Topology) -> "System":
        """Atom types, charges and force-field terms for a complete topology.

        Residues are recognized by their graph, whatever they are called. Those that the
        force field does not know are listed in `System.undefined`; the rest is unaffected.
        """
        return _build(self, topology, assign_templates(topology, self.templates))


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Particles(Columns):
    """Force-field properties, one row for each atom of the structure."""

    type: np.ndarray  # "" if the residue is not defined
    charge: np.ndarray
    mass: np.ndarray
    epsilon: np.ndarray  # well depth in kcal/mol, positive
    radius: np.ndarray  # Rmin/2 in Angstrom
    epsilon_14: np.ndarray  # the same between atoms three bonds apart
    radius_14: np.ndarray
    name: np.ndarray  # the name of the atom in the template
    group: np.ndarray  # charge group


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class BondTerms(Columns):
    atoms: np.ndarray  # (n, 2)
    k: np.ndarray  # kcal/mol/A^2; E = k (r - r0)^2
    r0: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class AngleTerms(Columns):
    atoms: np.ndarray  # (n, 3)
    k: np.ndarray  # kcal/mol/rad^2; E = k (theta - theta0)^2
    theta0: np.ndarray  # degrees
    k_ub: np.ndarray  # Urey-Bradley term between the outer atoms
    r_ub: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class DihedralTerms(Columns):
    atoms: np.ndarray  # (n, 4); a dihedral with several terms has several rows
    k: np.ndarray  # kcal/mol; E = k (1 + cos(n phi - delta))
    n: np.ndarray
    delta: np.ndarray  # degrees


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ImproperTerms(Columns):
    atoms: np.ndarray  # (n, 4)
    k: np.ndarray  # E = k (psi - psi0)^2, or as for a dihedral where n > 0
    n: np.ndarray
    psi0: np.ndarray  # degrees


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class CmapTerms(Columns):
    atoms: np.ndarray  # (n, 8): the two dihedrals
    map: np.ndarray  # index into System.maps
    mirrored: np.ndarray  # for a D-residue: E(phi, psi) = map(-phi, -psi)


@dataclasses.dataclass(frozen=True, eq=False)
class System:
    """A topology with a force field applied to it. Independent of any simulation program;
    see `crimm_core.adaptors`."""

    forcefield: ForceField
    topology: Topology
    particles: Particles
    template: np.ndarray  # name for each residue, e.g. "CYS+DISU"; "" if not defined
    undefined: np.ndarray  # residue rows
    bonds: BondTerms
    angles: AngleTerms
    dihedrals: DihedralTerms
    impropers: ImproperTerms
    cmaps: CmapTerms
    maps: np.ndarray  # (n, 24, 24) in kcal/mol; from -180 degrees in steps of 15
    pairs: dict[tuple[str, str], tuple[float, float]]  # NBFIX: well depth and Rmin
    missing: tuple[tuple[str, tuple[str, ...]], ...]  # terms without parameters
    issues: tuple[Issue, ...]

    def __repr__(self) -> str:
        s = self.topology.structure
        charge = round(float(self.particles.charge.sum()), 2) + 0.0  # no "-0.00"
        return (
            f"<System {s.info.id or 'unnamed'}: {len(s)} atoms, charge {charge:+.2f}, "
            f"{len(self.undefined)} undefined residues>"
        )

    @property
    def structure(self):
        return self.topology.structure

    @functools.cached_property
    def close_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Pairs that do not interact (one or two bonds apart), and those three bonds apart."""
        top, n = self.topology, len(self.particles)

        def keys(rows):
            low, high = rows.min(axis=1).astype(np.int64), rows.max(axis=1).astype(np.int64)
            return np.unique(low * n + high)

        near = np.union1d(keys(self.bonds.atoms), keys(top.angles[:, [0, 2]]))
        far = np.setdiff1d(keys(top.dihedrals[:, [0, 3]]), near)
        return tuple(np.stack([k // n, k % n], axis=1) for k in (near, far))

    @functools.cached_property
    def lennard_jones(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A type number for each atom, and the well depth and distance of the minimum for each
        two types, with the pair corrections (NBFIX)."""
        p = self.particles
        types, first, code = np.unique(p.type, return_index=True, return_inverse=True)
        depth = np.sqrt(np.outer(p.epsilon[first], p.epsilon[first]))
        reach = np.add.outer(p.radius[first], p.radius[first])
        index = {t: i for i, t in enumerate(types.tolist())}
        for (a, b), (e, r) in self.pairs.items():
            i, j = index[a], index[b]
            depth[i, j] = depth[j, i] = e
            reach[i, j] = reach[j, i] = r
        return code, depth, reach

    @functools.cached_property
    def lennard_jones_14(self) -> tuple[np.ndarray, np.ndarray]:
        """Well depth and distance of the minimum for each pair three bonds apart."""
        p, (a, b) = self.particles, self.close_pairs[1].T
        depth = np.sqrt(p.epsilon_14[a] * p.epsilon_14[b])
        reach = p.radius_14[a] + p.radius_14[b]
        if self.pairs:
            for k, (i, j) in enumerate(zip(p.type[a].tolist(), p.type[b].tolist(), strict=True)):
                if (min(i, j), max(i, j)) in self.pairs:
                    depth[k], reach[k] = self.pairs[min(i, j), max(i, j)]
        return depth, reach

    def without_undefined(self) -> Self:
        """The system without the residues that the force field does not know.

        Residues with a covalent bond to the rest cannot be left out like this, because the
        atom at the other end would have an open valence. Leave them out before the
        structure is prepared: `cc.prepare(topology.without(rows))`.
        """
        if len(self.undefined) == 0:
            return self
        s, bonds = self.structure, self.topology.bonds
        gone = np.isin(s.atoms.residue, self.undefined)
        cut = np.flatnonzero(gone[bonds.a] != gone[bonds.b])
        if len(cut):
            ends = np.where(gone[bonds.a[cut]], bonds.a[cut], bonds.b[cut])
            rows = np.unique(s.atoms.residue[ends]).tolist()
            raise StructureError(
                f"residues bonded to the rest are not in the force field: "
                f"{', '.join(s.label(r) for r in rows[:5])}; read parameters for them with "
                "ForceField.read, or prepare again without them: "
                "prepare(system.topology.without(system.undefined))"
            )
        return self.forcefield.assign(self.topology.without(self.undefined))

    def require_complete(self) -> None:
        """Raise an error if an atom or a term has no parameters."""
        if len(self.undefined):
            s = self.structure
            shown = ", ".join(s.label(r) for r in self.undefined[:5].tolist())
            raise StructureError(
                f"the force field does not know {len(self.undefined)} residues: {shown}; read "
                "parameters for them with ForceField.read or leave them out with "
                "System.without_undefined"
            )
        if self.missing:
            shown = "; ".join(f"{kind} {'-'.join(types)}" for kind, types in self.missing[:5])
            raise StructureError(
                f"{len(self.missing)} terms have no parameters: {shown}; read a file that has them"
            )


# --------------------------------------------------------------------------------- building


def _build(ff: ForceField, top: Topology, assigned: Assignment) -> System:
    s, matches = top.structure, assigned.matches
    residue = s.atoms.residue
    undefined = np.array([r for r, m in enumerate(matches) if m is None], np.int64)
    parameters, masses = ff.files.parameters, ff.files.masses
    types, charges, names, groups = [], [], [], []
    n_groups = 0
    offsets = s.atom_offsets.tolist()
    for r, match in enumerate(matches):
        size = offsets[r + 1] - offsets[r]
        if match is None:
            types += [""] * size
            charges += [0.0] * size
            names += [""] * size
            groups += [n_groups] * size
            n_groups += 1
            continue
        t = match.template
        group_of = {n: g for g, members in enumerate(t.groups) for n in members}
        types += [t.types[i] for i in match.atoms]
        charges += [t.charges[i] for i in match.atoms]
        names += [t.atoms[i] for i in match.atoms]
        groups += [n_groups + group_of.get(t.atoms[i], 0) for i in match.atoms]
        n_groups += max(len(t.groups), 1)
    distinct, code = np.unique(np.array(types, str), return_inverse=True)
    blank = (0.0, 0.0, 0.0, 0.0)
    nonbonded = np.array([parameters.nonbonded.get(t, blank) for t in distinct.tolist()])
    lost = [t for t in distinct.tolist() if t and t not in parameters.nonbonded]
    mass = np.array([masses.get(t, 0.0) for t in distinct.tolist()])
    particles = Particles(
        type=np.array(types, str),
        charge=np.array(charges, float),
        mass=mass[code],
        epsilon=np.abs(nonbonded[code, 0]),
        radius=nonbonded[code, 1],
        epsilon_14=np.abs(nonbonded[code, 2]),
        radius_14=nonbonded[code, 3],
        name=np.array(names, str),
        group=np.array(groups, np.int64),
    )
    known = np.ones(len(s), bool)
    known[np.isin(residue, undefined)] = False
    links = _Links(top, assigned, names)
    missing = {("nonbonded", (t,)): 1 for t in lost}
    look = _Lookup(parameters, distinct.tolist(), code, missing)
    pairs = _with_template_bonds(top, matches, offsets)
    bonds = look.bonds(_among(pairs, known))
    angles = look.angles(_among(top.angles, known))
    dihedrals = look.dihedrals(_not_linear(_among(top.dihedrals, known), angles))
    impropers = look.impropers(_among(links.terms("impropers")[0], known))
    rows, mirrored = links.terms("cmaps")
    inside = known[rows].all(axis=1)
    cmaps, maps = look.cmaps(rows[inside], mirrored[inside])
    used = {t for t in distinct.tolist() if t}
    return System(
        forcefield=ff,
        topology=top,
        particles=particles,
        template=np.array([m.template.name if m else "" for m in matches], str),
        undefined=undefined,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        impropers=impropers,
        cmaps=cmaps,
        maps=maps,
        pairs={k: (abs(e), r) for k, (e, r) in parameters.pairs.items() if set(k) <= used},
        missing=tuple(missing),
        issues=_issues(top, matches, undefined, particles, missing),
    )


def _issues(top, matches, undefined, particles, missing) -> tuple[Issue, ...]:
    issues = []
    s = top.structure
    if len(undefined):
        names = ", ".join(np.unique(s.residues.name[undefined]).tolist()[:10])
        issues.append(Issue("residue-untyped", f"not in the force field: {names}", len(undefined)))
        phosphate = (s.atoms.name == "OP3") & (s.atoms.charge < 0)
        n = len(np.intersect1d(s.atoms.residue[phosphate], undefined))
        if n:
            issues.append(
                Issue(
                    "phosphate-untyped",
                    "terminal phosphates with charge -2; if the force field has only the singly "
                    'charged form, choose "protonated" for their OP3 in the plan',
                    n,
                )
            )
    mirrored = [r for r, m in enumerate(matches) if m is not None and m.mirrored]
    if mirrored:
        names = ", ".join(np.unique(s.residues.name[mirrored]).tolist()[:10])
        issues.append(
            Issue("stereo-mismatch", f"typed as a mirror image or epimer: {names}", len(mirrored))
        )
    if missing:
        issues.append(Issue("parameter-missing", "terms without parameters", len(missing)))
    charge = np.bincount(top.molecules, particles.charge)
    complete = np.ones(len(charge), bool)
    complete[top.molecules[np.isin(s.atoms.residue, undefined)]] = False
    odd = int(np.sum(complete & (np.abs(charge - np.round(charge)) > 0.005)))
    if odd:
        issues.append(Issue("charge-fractional", "molecules with a fractional charge", odd))
    return tuple(issues)


def _among(rows: np.ndarray, known: np.ndarray) -> np.ndarray:
    return rows[known[rows].all(axis=1)] if len(rows) else rows


def _not_linear(dihedrals: np.ndarray, angles: AngleTerms) -> np.ndarray:
    """The dihedrals that are defined: not those over an angle that is straight at rest, as in
    nitriles and alkynes. Force fields have no parameters for them, and CHARMM makes none."""
    straight = np.minimum(np.abs(angles.theta0 - 180), np.abs(angles.theta0)) < STRAIGHT
    ends = {tuple(t) for t in angles.atoms[straight].tolist()}
    if not ends:
        return dihedrals
    ends |= {t[::-1] for t in ends}
    keep = [tuple(d[:3]) not in ends and tuple(d[1:]) not in ends for d in dihedrals.tolist()]
    return dihedrals[np.array(keep, bool)]


def _with_template_bonds(top, matches, offsets) -> np.ndarray:
    """The bonds of the graph and those that only the force field has: the H-H bond that
    keeps a water rigid."""
    pairs = [top.bond_index]
    rigid: dict[int, list[tuple[int, int]]] = {}
    starts = collections.defaultdict(list)
    for r, match in enumerate(matches):
        if match is None or len(match.atoms) != 3:
            continue
        key = id(match)
        if key not in rigid:
            t = match.template
            row = {t.atoms[i]: k for k, i in enumerate(match.atoms)}
            light = [n for names in t.hydrogens.values() for n in names]
            rigid[key] = [(row[a], row[b]) for a, b in t.bonds if a in light and b in light]
        if rigid[key]:
            starts[key].append(offsets[r])
    for key, first in starts.items():
        for a, b in rigid[key]:
            first_atoms = np.array(first)
            pairs.append(np.stack([first_atoms + min(a, b), first_atoms + max(a, b)], axis=1))
    return np.concatenate(pairs)


class _Links:
    """Resolves the atom names in impropers and CMAPs, some of which are in neighbours."""

    def __init__(self, top: Topology, assigned: Assignment, names: list[str]):
        self.matches, self.names = assigned.matches, names
        s, bonds = top.structure, top.bonds
        self.offsets = s.atom_offsets.tolist()
        residue = s.atoms.residue
        between = residue[bonds.a] != residue[bonds.b]
        self.partners: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
        for a, b in zip(bonds.a[between].tolist(), bonds.b[between].tolist(), strict=True):
            self.partners[int(residue[a])].append((a, b))
            self.partners[int(residue[b])].append((b, a))
        self.residue = residue

    def terms(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """The atoms of each term, and whether its residue is a mirror image."""
        width = {"impropers": 4, "cmaps": 8}[kind]
        rows, mirrored, inside = [], [], {}
        for r, match in enumerate(self.matches):
            if match is None:
                continue
            listed = getattr(match.template, kind)
            if not listed:
                continue
            start = self.offsets[r]
            key = id(match)
            if key not in inside:
                own = {match.template.atoms[i]: k for k, i in enumerate(match.atoms)}
                inside[key] = own, [n for n in listed if not any(x[0] in SIDES for x in n)]
            own, simple = inside[key]
            found = [tuple(start + own[n] for n in names) for names in simple]
            centers = [names[ALPHA] for names in simple]
            if len(simple) < len(listed):
                for names in listed:
                    if any(x[0] in SIDES for x in names):
                        atoms = [self._find(r, match, own, start, n) for n in names]
                        if None not in atoms:
                            found.append(tuple(atoms))
                            centers.append(names[ALPHA])
            mirrored += [center in match.mirrored for center in centers]
            rows += found
        if not rows:
            return np.empty((0, width), np.int64), np.empty(0, bool)
        rows = np.array(rows)
        # A neighbour's patch may state the same term. Terms with the same atoms in another
        # order are different ones: amides have two on purpose.
        _, first = np.unique(rows, axis=0, return_index=True)
        first = np.arange(len(rows)) if kind == "cmaps" else np.sort(first)
        return rows[first], np.array(mirrored)[first]

    def _find(self, r, match, own, start, name) -> int | None:
        if name[0] not in SIDES:
            return start + own[name]
        side, wanted = name[0], name[1:]
        for here, there in self.partners.get(r, ()):
            for partner in match.template.links.get(self.names[here], ()):
                if partner.side != side:
                    continue
                if partner.name == wanted:  # whatever it is called in its own template
                    return there
                other = int(self.residue[there])
                for atom in range(self.offsets[other], self.offsets[other + 1]):
                    if self.names[atom] == wanted:
                        return atom
        return None


class _Lookup:
    """Parameters for index arrays. Each combination of types is looked up once."""

    def __init__(self, parameters: Parameters, types: list[str], code, missing: dict):
        self.parameters, self.types, self.code, self.missing = parameters, types, code, missing

    def _each(self, atoms: np.ndarray, kind: str, find):
        """(value for each distinct combination, index of the combination for each row)"""
        if len(atoms) == 0:
            return [], np.empty(0, np.int64)
        distinct, index = np.unique(self.code[atoms], axis=0, return_inverse=True)
        values = []
        for row in distinct.tolist():
            names = tuple(self.types[i] for i in row)
            value = find(names)
            if value is None:
                self.missing[kind, names] = 1
            values.append(value)
        return values, index.reshape(-1)

    def _table(self, atoms, kind, find, n_columns):
        values, index = self._each(atoms, kind, find)
        filled = np.array([v or (0.0,) * n_columns for v in values], float).reshape(-1, n_columns)
        return filled[index].T

    def bonds(self, atoms) -> BondTerms:
        table = self.parameters.bonds
        return BondTerms(atoms, *self._table(atoms, "bond", lambda t: table.get(_key(t)), 2))

    def angles(self, atoms) -> AngleTerms:
        table = self.parameters.angles
        return AngleTerms(atoms, *self._table(atoms, "angle", lambda t: table.get(_key(t)), 4))

    def dihedrals(self, atoms) -> DihedralTerms:
        table = self.parameters.dihedrals

        def find(t):
            return table.get(_key(t)) or table.get(_key(("X", t[1], t[2], "X")))

        values, index = self._each(atoms, "dihedral", find)
        rows = [[(k, n, delta) for n, (k, delta) in sorted((v or {}).items())] for v in values]
        counts = np.array([len(r) for r in rows], np.int64)
        starts = np.cumsum(counts) - counts
        flat = np.array([term for r in rows for term in r], float).reshape(-1, 3)
        repeat = counts[index] if len(index) else np.empty(0, np.int64)
        which = np.repeat(np.arange(len(atoms)), repeat)
        within = np.arange(len(which)) - np.repeat(np.cumsum(repeat) - repeat, repeat)
        k, n, delta = flat[starts[index[which]] + within].T
        return DihedralTerms(atoms[which], k, n.astype(np.int64), delta)

    def impropers(self, atoms) -> ImproperTerms:
        table = self.parameters.impropers

        def find(t):
            a, b, c, d = t
            for wild in (t, (a, "X", "X", d), ("X", b, c, d), (a, b, c, "X"), ("X", b, c, "X"),
                         ("X", "X", c, d), (a, b, "X", "X")):  # fmt: skip
                if (found := table.get(_key(wild))) is not None:
                    return found
            return None

        k, n, psi0 = self._table(atoms, "improper", find, 3)
        return ImproperTerms(atoms, k, n.astype(np.int64), psi0)

    def cmaps(self, atoms, mirrored) -> tuple[CmapTerms, np.ndarray]:
        table = self.parameters.cmaps
        values, index = self._each(atoms, "cmap", table.get)
        maps = np.array([v if v else np.zeros(576) for v in values], float).reshape(-1, 24, 24)
        terms = CmapTerms(atoms, index, np.asarray(mirrored, bool).reshape(len(atoms)))
        return terms, maps


def _key(types) -> tuple:
    return min(types, types[::-1])
