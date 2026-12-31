"""Prepare structures in steps that read like a protocol. One call is one scientific decision.

    from crimm_core.procedures import *

    prep = create_system("6iff.cif", purpose="md", decisions={"missing-loop": "cap"})
    prep = remove_molecules(prep, ["GOL", "SO4"])
    prep = build_missing_loops(prep, templates=["homolog.cif"])
    prep = add_missing_atoms(prep, ph=7.4)
    prep = apply_force_field(prep, "CHARMM36")
    prep = relax_structure(prep)
    show_issues(prep)
    export_for_charmm(prep, "6iff/")

Every step takes a `Preparation` and returns a new one; the old one stays as it was. What a step
finds or guesses goes into `prep.review`. How much that matters depends on the purpose; the
exports, and the slow steps before them, refuse to go on while something needs a decision
(`crimm_core.review` has the rules). `prep.steps` records the calls.

The names are provisional until the owner of the project has approved them.
"""

import dataclasses
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ._native import neighbors
from .adaptors import Adaptor, charmm, docking, fpocket
from .cavity import detect_cavity
from .elements import METALS
from .errors import Issue, StructureError
from .forcefield import ForceField, System
from .loops import LONGEST_GUESS, Loop, Stretch, build_loops
from .minimize import Minimized, minimize
from .mmcif import fetch, read
from .prepare import Plan, prepare
from .review import PROFILES, NeedsDecision, Review
from .structure import KINDS_OF_POLYMER, Structure
from .topology import Topology

__all__ = [
    "NeedsDecision",
    "Preparation",
    "add_missing_atoms",
    "apply_force_field",
    "build_missing_loops",
    "choose_ligand",
    "create_system",
    "decide",
    "detect_cavity",
    "export_dataset",
    "export_for_charmm",
    "export_for_docking",
    "fetch",
    "relax_structure",
    "remove_molecules",
    "select_receptor",
    "show_issues",
]

LOOP_NEAR = 12.0  # Angstrom from the ligand to the residues beside a gap
CONTACT = 6.0  # Angstrom from the ligand to another molecule or a side chain
STEP = 3.8  # Angstrom that one residue can span
OVERLAP = 1.6  # Angstrom between heavy atoms that are not bonded
SURE_GUESS = 2  # residues; 3 of 23 hidden arcs this short were over 2 A off, of 3 or 4: 17 of 22
POOR, FAIR = 50.0, 10.0  # CGenFF penalties
HOLD = 5.0  # kcal/mol/A^2 on observed heavy atoms


@dataclasses.dataclass(frozen=True, eq=False)
class Preparation:
    """A structure on its way to being ready, with what was found and done so far."""

    structure: Structure
    review: Review
    steps: tuple[str, ...] = ()
    loops: tuple[Loop, ...] = ()  # those in the structure
    capped: tuple[Stretch, ...] = ()  # built, and taken out again by a decision
    pose: Structure | None = None  # the ligand to dock, as observed
    center: tuple[float, float, float] | None = None
    radius: float = CONTACT
    cavity: np.ndarray | None = None
    cavity_method: str | None = None
    pocket_model: fpocket.Pocket | None = None
    site_locked: bool = False  # earlier findings depend on this site
    plan: Plan | None = None
    topology: Topology | None = None  # with all atoms
    system: System | None = None
    relaxed: Minimized | None = None

    def __repr__(self) -> str:
        name = self.structure.info.id or "structure"
        n = len(self.review.open)
        state = f"{n} to decide" if n else "nothing to decide"
        last = self.steps[-1].split("(")[0] if self.steps else "new"
        return f"<{name} for {self.review.task}: {len(self.structure)} atoms, {last}, {state}>"

    @property
    def site(self) -> np.ndarray | None:
        if self.cavity is not None and len(self.cavity):
            return self.cavity
        if self.center is not None:
            return np.array([self.center])
        return None if self.pose is None else self.pose.xyz[0]

    @property
    def receptor(self) -> Structure:
        """Current coordinates, including added atoms once prepared."""
        return self.structure if self.topology is None else self.topology.structure

    @property
    def pocket_atoms(self) -> np.ndarray | None:
        """Boolean mask on `receptor`, recomputed after edits; None for blind docking."""
        if self.site is None:
            return None
        mask = np.zeros(len(self.receptor), bool)
        if self.cavity is not None and not len(self.cavity):
            return mask
        mask[neighbors(self.site, self.receptor.xyz[0], self.radius)[:, 1]] = True
        return mask

    @property
    def cavity_coverage(self) -> float | None:
        """Fraction of pose heavy atoms within 2 Å of a cavity sample or alpha center."""
        if self.pose is None or self.cavity is None:
            return None
        if not len(self.cavity):
            return 0.0
        pairs = neighbors(self.pose.xyz[0], self.cavity, 2.0)
        return len(np.unique(pairs[:, 0])) / len(self.pose)

    def select_pocket(
        self,
        *,
        ligand: str | None = None,
        center=None,
        radius: float = CONTACT,
        define_cavity: bool = True,
        method: str | None = None,
        model: fpocket.Pocket | None = None,
    ) -> "Preparation":
        """Select atoms within radius (Å) of the cavity found around a ligand or xyz point.

        `define_cavity=False` measures from the original point or nearest ligand heavy atom.
        Cavity samples stay fixed as the receptor is edited; no detected void gives an empty
        selection. See `detect_cavity` for the geometric limits.

        `method` defaults to adaptive for a ligand and probe for a center. Both also
        accept multi. Alternatively pass a ranked fpocket
        `model` alone to select around its alpha sphere centers in the same coordinate frame.
        `ligand` is a label chain ID. Its pose is separated from the receptor. Select before
        receptor filtering or repair so all distance-dependent findings use the same site.
        """
        if self.review.task != "docking":
            raise StructureError("pocket selection is for docking")
        if self.site_locked:
            raise StructureError("select the pocket before selecting or repairing the receptor")
        if sum(x is not None for x in (ligand, center, model)) != 1:
            raise ValueError("give exactly one of ligand, center or model")
        if (model is not None and not define_cavity) or (
            method is not None and (model is not None or not define_cavity)
        ):
            raise ValueError("do not combine model or direct distances with a grid method")
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be positive and finite")
        if model is not None:
            return self._next(
                _call("select_pocket", fpocket_rank=model.rank, radius=radius),
                cavity=model.points,
                center=None,
                radius=radius,
                cavity_method="fpocket",
                pocket_model=model,
            )
        if ligand is not None:
            return choose_ligand(
                self, ligand, radius=radius, define_cavity=define_cavity, method=method
            )
        if method is None and define_cavity:
            method = "probe"
        point = np.asarray(center, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("center must contain three finite coordinates in Angstrom")
        xyz = tuple(point.tolist())
        return self._next(
            _call(
                "select_pocket",
                center=xyz,
                radius=radius,
                define_cavity=define_cavity,
                method=method,
            ),
            pocket_model=None,
            cavity_method=method if define_cavity else None,
            center=xyz,
            radius=radius,
            cavity=detect_cavity(self.structure, point, method=method) if define_cavity else None,
        )

    def _next(self, step: str, **changes) -> "Preparation":
        return dataclasses.replace(self, steps=(*self.steps, step), **changes)


# ------------------------------------------------------------------------------ the start


def create_system(
    source,
    purpose: str,
    *,
    assembly: str | None = "1",
    decisions: dict[str, str] | None = None,
    profile: str = "",
) -> Preparation:
    """Read a structure: first model, one biological assembly, one location for each atom.

    Hydrogens in the file are left out; `add_missing_atoms` places them for the pH chosen.

    Parameters
    ----------
    source
        An mmCIF file, or a `Structure`.
    purpose
        "md", "docking" or "dataset". It decides how severe an issue is.
    assembly
        None for the coordinates as deposited. A file without assemblies is taken as it is.
    decisions
        Procedures chosen beforehand, such as {"missing-loop": "cap"}, or for one finding
        {"missing-loop@A 52-66": "cap"}. They stay on record.
    profile
        A set of them by name; "loops" caps every gap that has no reliable loop.
    """
    allow = (dict(PROFILES[profile]) if profile else {}) | dict(decisions or {})
    review = Review(purpose, allow)
    s = source if isinstance(source, Structure) else read(source)
    s = s.model(0)
    if assembly is not None and s.assemblies:
        s = s.assembly(assembly)
    s = s.conformer()
    s = s[~np.isin(s.atoms.element, ("H", "D"))]
    _told(review, s.issues)
    if isinstance(source, (str, os.PathLike)):
        name = Path(source).name
    elif isinstance(getattr(source, "name", None), str):  # an open file
        name = Path(source.name).name
    else:  # a Structure, or a file object without a name such as BytesIO
        name = s.info.id
    return Preparation(s, review)._next(_call("create_system", name, purpose, assembly=assembly))


def decide(prep: Preparation, decisions: dict[str, str]) -> Preparation:
    """Choose procedures after reading the issues. Steps already taken are not taken again, so
    this is for "accept", "leave-out" and "cap" of a gap; others belong in `create_system`."""
    late = {"keep", "arc"} & set(decisions.values())
    if late:
        raise ValueError(f"{', '.join(late)} changes earlier steps; give it to create_system")
    review = Review(prep.review.task, prep.review.allow | decisions)
    built = ("doubtful-loop", "guessed-loop", "short-guess")
    for f in prep.review.findings:
        if f.kind in built and review.choice(f.kind, f.where) == "cap":
            raise ValueError("capping a loop that was built belongs in create_system")
        chosen = f.chosen or (review.choice(f.kind, f.where) if f.level == "decision" else "")
        review.findings.append(dataclasses.replace(f, chosen=chosen))
    return prep._next(_call("decide", decisions), review=review)


# ------------------------------------------------------------------------------ molecules


def remove_molecules(prep: Preparation, names: Sequence[str]) -> Preparation:
    """Take out molecules by component name, such as buffer and cryoprotectant."""
    s = prep.structure
    names = [names] if isinstance(names, str) else list(names)
    gone = s.mask(residue=names)
    if (gone & s.mask(kind=KINDS_OF_POLYMER)).any():
        raise StructureError(f"some of {names} are residues of a chain, not molecules")
    absent = sorted(set(names) - set(s.residues.name.tolist()))
    if absent:
        raise StructureError(f"there is no {', '.join(absent)}; the structure has {_molecules(s)}")
    return prep._next(_call("remove_molecules", names), structure=s[~gone])


def choose_ligand(
    prep: Preparation,
    chain: str,
    *,
    radius: float = CONTACT,
    define_cavity: bool = True,
    method: str | None = None,
) -> Preparation:
    """Separate the pose by label chain ID, such as "E", and define its cavity.

    The default is adaptive. `radius` is in Å from the cavity or, with
    `define_cavity=False`, the ligand heavy atoms.
    """
    s = prep.structure
    if prep.review.task != "docking" or prep.pose is not None:
        raise StructureError("choose one ligand for docking only")
    if prep.site_locked:
        raise StructureError("choose the ligand before selecting or repairing the receptor")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    if method is not None and not define_cavity:
        raise ValueError("direct distances cannot use a grid method")
    if method is None and define_cavity:
        method = "adaptive"
    mine = s.mask(kind="ligand", chain=chain)
    if len(np.unique(s.atoms.residue[mine])) != 1:
        raise StructureError(f"chain {chain!r} is not one ligand; there are {_molecules(s)}")
    bonds = s.topology().bond_index
    if (mine[bonds[:, 0]] != mine[bonds[:, 1]]).any():
        raise StructureError("the ligand is bonded to the protein; that needs covalent docking")
    receptor, pose = s[~mine], s[mine]
    return prep._next(
        _call("choose_ligand", chain, radius=radius, define_cavity=define_cavity, method=method),
        pocket_model=None,
        cavity_method=method if define_cavity else None,
        structure=receptor,
        pose=pose,
        cavity=detect_cavity(receptor, pose.xyz[0], method=method) if define_cavity else None,
        center=None,
        radius=float(radius),
    )


def select_receptor(prep: Preparation) -> Preparation:
    """Keep the protein and the metals in the binding site. Any other molecule there needs a
    decision, "keep" or "leave-out"; what is further away is left out, water always."""
    if prep.review.task != "docking" or prep.topology is not None:
        raise StructureError("select_receptor is for docking before add_missing_atoms")
    s, review = prep.structure, prep.review.copy()
    keep = s.residue_kind == "protein"
    for r in np.flatnonzero(~keep & (s.residue_kind != "water")).tolist():
        away = None if prep.site is None else _distance(s, r, prep.site)
        element = s.atoms.element[s.atom_offsets[r] : s.atom_offsets[r + 1]]
        metal = np.isin(element, list(METALS)).all()
        kind = "metal-in-site" if metal else "partner-in-site"
        near = away is None or away <= prep.radius
        source = "cavity" if prep.cavity is not None and len(prep.cavity) else "reference"
        detail = "whole receptor" if away is None else f"{away:.1f} A from the {source}"
        found = review.add(kind, s.label(r), detail, near)
        keep[r] = found.chosen == "keep" or (metal and near)
    s = s[keep[s.atoms.residue]]
    return prep._next(_call("select_receptor"), structure=s, review=review, site_locked=True)


# ----------------------------------------------------------------------- what is missing


def _standalone(prep: Preparation, result: Structure) -> Structure:
    # Keep findings visible even without a task review. Never mark a decision approved.
    return result.with_issues(
        *(
            Issue(f.kind, f"{f.where}: {f.detail}")
            for f in prep.review.findings
            if f.kind not in {issue.code for issue in result.issues}
        )
    )


def build_missing_loops(
    prep: Preparation | Structure,
    templates: Sequence = (),
    *,
    longest_guess: int = LONGEST_GUESS,
) -> Preparation | Structure:
    """Fill gaps in protein chains from other copies in the structure and from templates.

    Parameters
    ----------
    templates
        Structures or mmCIF files of homologs or predicted models, in the order of preference.
    longest_guess
        Without a template, gaps up to this many residues are closed with an arc, which
        predicts nothing. The decision {"missing-loop": "arc"} lifts the limit.

    A Structure returns a Structure (first model and conformer, no assembly expansion).
    For docking only gaps that are near the ligand, or could reach it, are filled.
    """
    if isinstance(prep, Structure):
        work = create_system(prep, "md", assembly=None)
        built = build_missing_loops(work, templates, longest_guess=longest_guess)
        return _standalone(built, built.structure)
    if prep.review.task == "dataset":
        raise StructureError("a dataset holds observed atoms only; it lists what is missing")
    s, review = prep.structure, prep.review.copy()
    given = [_template(x) for x in templates]

    def longest(place):
        if review.choice("missing-loop", str(place)) == "arc":
            return len(place)
        return longest_guess

    def wanted(place):
        near, reach, _ = _to_gap(s, place, prep.site, prep.radius)
        return near or reach

    s, report = build_loops(s, given, longest_guess=longest, wanted=wanted)
    kept, capped = [], []
    for loop in report:
        if not loop.built:
            continue
        n, kind = len(loop.place), "built-loop"
        if loop.guess:
            kind = "short-guess" if n <= SURE_GUESS else "guessed-loop"
            asked = review.choice("missing-loop", str(loop.place)) == "arc"
            if n > LONGEST_GUESS and asked:  # a longer longest_guess alone accepts nothing
                review.allow.setdefault(f"{kind}@{loop.place}", "accept")
        elif loop.trust == "doubtful":
            kind = "doubtful-loop"
        detail = f"{n} residue{'s' * (n > 1)} from {loop.source}"
        if loop.fit is not None:
            detail += f", within {loop.fit:.2f} A around the gap"
        found = review.add(
            kind, str(loop.place), detail, _to_gap(s, loop.place, prep.site, prep.radius)[0]
        )
        # a cap chosen beforehand applies at any level, also where the finding is a warning
        if review.choice(kind, str(loop.place)) == "cap" and "cap" in found.procedures:
            review.findings[-1] = dataclasses.replace(found, chosen="cap")
            capped.append(loop.place)
            s = s[~loop.place.mask(s)]
        else:
            kept.append(loop)
    s, n = _without_water_in(s, kept)
    if n:
        review.add("water-in-loop", "structure", f"waters where a loop was built left out ({n})")
    names = [x.info.id or "template" for x in given]
    return prep._next(
        _call("build_missing_loops", names, longest_guess=longest_guess),
        structure=s,
        review=review,
        site_locked=True,
        loops=tuple(kept),
        capped=tuple(capped),
    )


def add_missing_atoms(
    prep: Preparation | Structure, *, ph: float = 7.4, ends: str = "cap"
) -> Preparation | Structure:
    """Complete side chains, end the chains and add hydrogens for a pH.

    A Structure returns a Structure (first model and conformer, no assembly expansion).
    Deposited hydrogens are replaced. The bond graph and typical group pKa values set one
    state at the given pH, with metal and hydrogen-bond rules. See `prep.plan.decisions`
    on a Preparation for reasons, or `prepare(..., pka=...)` for per-residue overrides.

    `ends` is "cap" (acetyl and N-methyl amide), "charged" or "neutral". Ends at gaps are always
    capped. Gaps that are left, and what is missing at the ends of chains, are reported here.
    """
    if isinstance(prep, Structure):
        work = create_system(prep, "md", assembly=None)
        full = add_missing_atoms(work, ph=ph, ends=ends)
        return _standalone(full, full.topology.structure)
    if prep.review.task == "dataset":
        raise StructureError("a dataset holds observed atoms only")
    s, review = prep.structure, prep.review.copy()
    _missing(review, s, prep.capped, prep.site, prep.radius)
    top = s.topology()
    _told(review, top.issues)
    plan = prepare(top, ph=ph, termini=ends)
    _completed(review, plan, prep.site, prep.radius)
    ready = plan.apply()
    own = [i for i in ready.issues if i not in top.issues]
    _told(review, own, skip=("clash", "residue-dropped"))  # reported with their place
    if review.task == "docking":  # for md they are judged after relaxing
        t = ready.structure
        for r, other, apart in _clashes(ready):
            near = prep.site is None or any(
                _distance(t, row, prep.site) <= prep.radius for row in (r, other)
            )
            review.add("clash", t.label(r), f"{apart:.2f} A from {t.label(other)}", near)
    return prep._next(
        _call("add_missing_atoms", ph=ph, ends=ends),
        structure=s,
        review=review,
        site_locked=True,
        plan=plan,
        topology=ready,
    )


# --------------------------------------------------------------------- force field and shape


def apply_force_field(
    prep: Preparation, name: str = "CHARMM36", *, ligand_parameters: Callable | None = None
) -> Preparation:
    """Give every atom a type and a charge. Molecules without parameters are left out, which
    needs the decision {"partner-left-out": "leave-out"}.

    `ligand_parameters` is a source for molecules that the force field lacks, such as
    `crimm_core.adaptors.cgenff.CGenFF("path/to/cgenff")`.
    """
    if not isinstance(prep, Preparation):
        raise TypeError("expected a Preparation; call create_system first")
    if name.upper() != "CHARMM36":
        raise ValueError(f"only CHARMM36 is bundled, not {name!r}")
    if prep.topology is None:
        raise StructureError("add_missing_atoms comes first: a force field needs every atom")
    ff, review, s = ForceField.charmm36(), prep.review.copy(), prep.structure
    kinds = dict(zip(map(s.label, range(len(s.residues))), s.residue_kind.tolist(), strict=True))
    ready, notes, left_out = prep.topology, {}, []
    for _ in range(4):  # leaving a residue out can leave its neighbour in an unknown state
        system = ff.assign(ready)
        if len(system.undefined) and ligand_parameters is not None:
            ff, new = ligand_parameters(ff, ready, system.undefined)
            notes |= new
            system = ff.assign(ready)
        if len(system.undefined) == 0:
            break
        t, gone = system.structure, np.zeros(len(s), bool)
        for r in system.undefined.tolist():
            left_out.append(t.label(r))
            same = {"chain": t.chains.id[t.residues.chain[r]], "residue": t.residues.name[r]}
            gone |= s.mask(auth_seq_id=t.residues.auth_seq_id[r], **same)
        if not gone.any():
            break
        s = s[~gone]
        ready = prepare(s.topology(), ph=prep.plan.ph, termini=prep.plan.termini).apply()
    _parameters(review, left_out, notes, kinds, ligand_parameters is not None)
    if len(system.undefined) or system.missing:
        try:
            system.require_complete()
        except StructureError as error:
            review.add("no-parameters", "structure", str(error)[:300])
    # clashes are judged after relaxing; the others are reported by name
    known = [i.code for i in system.topology.issues]
    _told(review, system.issues, skip=("residue-untyped", "parameter-missing", *known))
    return prep._next(
        _call("apply_force_field", name, ligand_parameters=type(ligand_parameters).__name__)
        if ligand_parameters
        else _call("apply_force_field", name),
        structure=s,
        review=review,
        topology=ready,
        system=system,
    )


def relax_structure(prep: Preparation, *, hold: float = HOLD, steps: int = 1000) -> Preparation:
    """Minimize in vacuum: built atoms and hydrogens move, observed heavy atoms are held.

    `hold` is the strength of the restraint in kcal/mol/A^2. Residues keep their hand and
    peptides stay cis or trans; if that takes force, the finding is "strained".
    """
    if not isinstance(prep, Preparation):
        raise TypeError("expected a Preparation; call create_system first")
    if prep.review.task != "md":
        raise StructureError("relax_structure requires an MD review")
    if prep.system is None:
        raise StructureError("apply_force_field comes first: minimization needs an energy")
    prep.review.require_clear()  # before the slow part
    review, s = prep.review.copy(), prep.system.structure
    built = np.zeros(len(s), bool)
    for loop in prep.loops:
        built |= loop.place.mask(s)
    observed = (s.atoms.element != "H") & (s.atoms.serial != 0) & ~built
    done = minimize(prep.system, hold=observed, strength=hold, built=built, steps=steps)
    _told(review, done.issues)
    if not done.converged:
        review.add("not-converged", "structure", f"gradient {done.gradient:.2f} kcal/mol/A")
    for r, other, apart in _clashes(done.system.topology):
        t = done.structure
        review.add("clash", t.label(r), f"{apart:.2f} A from {t.label(other)}")
    return prep._next(
        _call("relax_structure", hold=hold, steps=steps),
        review=review,
        system=done.system,
        topology=done.system.topology,
        relaxed=done,
    )


# ---------------------------------------------------------------------------- the results


def show_issues(prep: Preparation, notes: bool = False, *, adaptor: Adaptor | None = None) -> None:
    """Print what was found, the most severe first; `notes` adds what does not matter here."""
    review = prep.review if adaptor is None else adaptor.review(prep)
    print(review)
    if notes:
        print(*(f for f in review.findings if f.level == "note"), sep="\n")


def export_for_charmm(prep: Preparation, directory) -> Path:
    """Write PSF, coordinates, topology, parameters and a script that loads them, without
    solvent, and `review.json`."""
    review = charmm.inputs.review(prep)
    folder = _checked(
        dataclasses.replace(prep, review=review), directory, adaptor=charmm.inputs.name
    )
    charmm.export(prep.system, folder)
    return folder


def export_for_docking(prep: Preparation, directory, *, adaptor: Adaptor = docking.blind) -> Path:
    """Write receptor coordinates, optional pose and pocket mask, and the combined review.

    `docking.local` requires a nonempty pocket; the default permits blind docking.
    Charges and atom types are left to the docking program. Use a fresh directory.
    """
    if adaptor.task != "docking" or prep.review.task != "docking":
        raise StructureError("expected a docking preparation and docking adaptor")
    review = adaptor.review(prep)
    for finding in docking.blind.issues(prep):
        if finding not in review.findings:
            review.findings.append(finding)
    pocket = (
        None
        if prep.site is None
        else {
            "center": prep.center,
            "radius": prep.radius,
            "define_cavity": prep.cavity is not None,
            "method": prep.cavity_method,
            "coverage": prep.cavity_coverage,
            "fpocket": None
            if prep.pocket_model is None
            else {
                "rank": prep.pocket_model.rank,
                "score": prep.pocket_model.score,
                "druggability": prep.pocket_model.druggability,
                "volume": prep.pocket_model.volume,
            },
            "ligand": None if prep.pose is None else prep.pose.chains.id.tolist(),
        }
    )
    folder = _checked(
        dataclasses.replace(prep, review=review), directory, adaptor=adaptor.name, pocket=pocket
    )
    docking.write_inputs(prep, folder)
    return folder


def export_dataset(prep: Preparation, directory) -> Path:
    """Write `observed.npz`, with observed heavy atoms, bonds and the list of what is missing,
    and `review.json`."""
    if prep.review.task != "dataset":
        raise StructureError(f"this was prepared for {prep.review.task} and may hold built atoms")
    s, review = prep.structure, prep.review.copy()
    top = s.topology()
    _told(review, top.issues)
    _missing(review, s)
    for r, other, apart in _clashes(top):
        review.add("clash", s.label(r), f"{apart:.2f} A from {s.label(other)}")
    folder = _checked(dataclasses.replace(prep, review=review), directory)
    absent = [x[0] for x in _gaps(s)] + [x for x, _ in _ends(s)]
    np.savez_compressed(
        folder / "observed.npz",
        xyz=s.xyz[0],
        element=s.atoms.element,
        atom=s.atoms.name,
        residue=s.atoms.residue,
        component=s.residues.name,
        chain=s.chains.id[s.residues.chain],
        seq_id=s.residues.seq_id,
        bonds=top.bond_index,
        serial=s.atoms.serial,
        occupancy=s.atoms.occupancy,
        # first and last number of residues without coordinates, by chain
        missing_chain=np.array([x.chain for x in absent], dtype=str),
        missing_range=np.array([(x.start, x.end) for x in absent], np.int64).reshape(-1, 2),
    )
    return folder


def _checked(prep: Preparation, directory, **facts) -> Path:
    """The folder with its `review.json`; an error if something is open."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    prep.review.save(folder / "review.json", id=prep.structure.info.id, steps=prep.steps, **facts)
    prep.review.require_clear()
    return folder


# --------------------------------------------------------------------------- the findings


def _told(review: Review, issues, skip=()) -> None:
    """Issues of the library, which do not say where; for docking they count as near."""
    for issue in dict.fromkeys(issues):
        text = f"{issue.message} ({issue.count})"
        said = any(f.kind == issue.code and f.detail == text for f in review.findings)
        if issue.code not in skip and not said:
            review.add(issue.code, "structure", text)


def _missing(review: Review, s: Structure, capped=(), site=None, radius=CONTACT) -> None:
    """Residues of the sequence without coordinates, inside chains and at their ends."""
    for place, near, reach, away in _gaps(s, site, radius):
        if place in capped:
            continue  # decided as the loop that was there
        n = len(place)
        detail = f"{n} residue{'s' * (n > 1)} not observed"
        if site is not None:
            detail += f", {away:.0f} A from the reference" + (", could reach it" if reach else "")
        if review.choice("missing-loop", str(place)) == "arc":
            finding = review.add("missing-loop", str(place), detail + "; no arc fits")
            review.findings[-1] = dataclasses.replace(finding, chosen="", procedures=("cap",))
        else:
            review.add("missing-loop", str(place), detail, near)
    for place, beside in _ends(s):
        near = site is None or _distance(s, beside, site) <= max(LOOP_NEAR, radius)
        review.add("missing-end", str(place), f"{len(place)} residues not observed", near)


def _completed(review: Review, plan: Plan, site=None, radius=CONTACT) -> None:
    """Residues that preparation completes or drops."""
    s, table = plan.topology.structure, plan.decisions
    for i in np.flatnonzero(table.kind == "rebuild").tolist():
        near = site is None or _distance(s, int(table.residue[i]), site) <= radius
        kind = "residue-dropped" if table.choice[i] == "drop" else "rebuilt-side-chain"
        review.add(kind, str(table.label[i]), str(table.reason[i]), near)


def _parameters(review: Review, left_out, notes, kinds, asked: bool) -> None:
    for label in left_out:
        if kinds.get(label) in KINDS_OF_POLYMER:
            review.add("polymer-left-out", label, "a residue of a chain without parameters")
            continue
        name = label.split("/")[-1].split()[0]
        why = [v for k, v in notes.items() if name.startswith(k) and isinstance(v, str)]
        default = "no parameters" if asked else "no parameters, and no source for them was given"
        review.add("partner-left-out", label, why[0] if why else default)
    for name, penalty in notes.items():
        if isinstance(penalty, dict) and max(penalty.values()) >= FAIR:
            kind = "poor-parameters" if max(penalty.values()) >= POOR else "fair-parameters"
            text = f"CGenFF penalties {penalty['parameters']:.0f} and {penalty['charges']:.0f}"
            review.add(kind, name, text)


# ------------------------------------------------------------------------------ measuring


def _call(name: str, *values, **options) -> str:
    said = [repr(v) for v in values] + [f"{k}={v!r}" for k, v in options.items()]
    return f"{name}({', '.join(said)})"


def _template(x) -> Structure:
    s = (x if isinstance(x, Structure) else read(x)).model(0).conformer()
    return s[~np.isin(s.atoms.element, ("H", "D"))]


def _molecules(s: Structure) -> str:
    rows = np.flatnonzero(np.isin(s.residue_kind, ("ligand", "ion", "glycan")))
    chain = s.chains.id[s.residues.chain[rows]].tolist()
    listed = [f"{n} ({c})" for n, c in zip(s.residues.name[rows].tolist(), chain, strict=True)]
    return ", ".join(dict.fromkeys(listed)) or "no other molecules"


def _distance(s: Structure, residue: int, site: np.ndarray) -> float:
    x = s.xyz[0][s.atom_offsets[residue] : s.atom_offsets[residue + 1]]
    return float(np.sqrt(((x[:, None] - site[None]) ** 2).sum(-1)).min())


def _to_gap(s: Structure, place: Stretch, site, radius=CONTACT) -> tuple[bool, bool, float]:
    """Whether a gap is near the site, whether it could reach it if stretched, and how far the
    residues beside it are."""
    if site is None:
        return True, True, 0.0
    beside = [
        s.xyz[0][s.mask(chain=place.chain, seq_id=n, atom="CA")]
        for n in (place.start - 1, place.end + 1)
    ]
    if not all(len(x) for x in beside):
        return True, True, 0.0  # not known, so counted as near
    a, b = (np.linalg.norm(site - x[0], axis=1) for x in beside)
    away = float(min(a.min(), b.min()))
    return away <= max(LOOP_NEAR, radius), float((a + b).min()) <= STEP * (len(place) + 1), away


def _gaps(s: Structure, site=None, radius=CONTACT):
    """A stretch and `_to_gap` for gaps in any polymer."""
    breaks = s.topology().breaks
    for before, n in zip(breaks.before.tolist(), breaks.unobserved.tolist(), strict=True):
        if n > 0:
            start = int(s.residues.seq_id[before]) + 1
            place = Stretch(str(s.chains.id[s.residues.chain[before]]), start, start + n - 1)
            yield place, *_to_gap(s, place, site, radius)


def _ends(s: Structure):
    """What is missing at the ends of chains, and the row of the residue beside it."""
    last: dict[int, int] = {}
    listed = s.sequences
    for entity, number in zip(listed.entity.tolist(), listed.seq_id.tolist(), strict=True):
        last[entity] = max(number, last.get(entity, 0))
    for c, chain in enumerate(s.chains.id.tolist()):
        rows = np.flatnonzero((s.residues.chain == c) & (s.residues.seq_id > 0))
        entity = int(s.chains.entity[c])
        if len(rows) == 0 or entity not in last:
            continue
        numbers = s.residues.seq_id[rows]
        low, high = int(numbers.argmin()), int(numbers.argmax())
        if numbers[low] > 1:
            yield Stretch(chain, 1, int(numbers[low]) - 1), int(rows[low])
        if numbers[high] < last[entity]:
            yield Stretch(chain, int(numbers[high]) + 1, last[entity]), int(rows[high])


def _clashes(top: Topology):
    """Residue, other residue and distance of heavy atoms that overlap without a bond."""
    s = top.structure
    heavy = np.flatnonzero(s.atoms.element != "H")
    pairs = neighbors(s.xyz[0][heavy], s.xyz[0][heavy], OVERLAP)
    pairs = np.sort(heavy[pairs[pairs[:, 0] < pairs[:, 1]]], axis=1)
    joined = np.sort(np.concatenate([top.bond_index, top.contacts.reshape(-1, 2)]), axis=1)
    known = set(map(tuple, joined.tolist()))
    for i, j in pairs.tolist():
        if (i, j) not in known:
            apart = float(np.linalg.norm(s.xyz[0][i] - s.xyz[0][j]))
            yield int(s.atoms.residue[i]), int(s.atoms.residue[j]), apart


def _without_water_in(s: Structure, loops) -> tuple[Structure, int]:
    new = np.zeros(len(s), bool)
    for loop in loops:
        new |= loop.place.mask(s)
    water = np.flatnonzero(s.mask(kind="water"))
    if not new.any() or len(water) == 0:
        return s, 0
    pairs = neighbors(s.xyz[0][water], s.xyz[0][new], 2.5)
    inside = np.unique(s.atoms.residue[water[pairs[:, 0]]])
    return s[~np.isin(s.atoms.residue, inside)], len(inside)
