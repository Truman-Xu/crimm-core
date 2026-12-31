"""Build residues that were not observed, from templates.

    s, loops = build_loops(s, templates=[homolog, alphafold_model])
    for loop in loops:
        print(loop)

A template is any structure that has the missing stretch: another copy of the protein in the same
file (always tried first), a homolog or a predicted model. The sequence around the gap is slid
along each chain of the template, without insertions; what surrounds the gap is superposed and the
stretch copied. Side chains are copied where the residue is the same. The loop is then relaxed with
the residues beside it, and used only if it is closed, free of clashes and plausible.

Without a template, an arc of C-alphas joins the ends. It closes the chain and predicts nothing.
The limits below were measured on 180 hidden loops; see study/README.md.
"""

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np

from ._native import neighbors
from .elements import METALS
from .errors import StructureError
from .forcefield import ForceField, System
from .geometry import superpose
from .minimize import _torsion, minimize
from .prepare import prepare
from .structure import Atoms, Links, Residues, Structure

BACKBONE = ("N", "CA", "C", "O")
AROUND = 10  # residues on either side that are compared and superposed
LEAST_IDENTITY = 0.3  # of the sequence around and inside the gap
LEAST_ATOMS = 12  # backbone atoms to superpose
MOST_TRIED = 4  # stretches of each template that are relaxed before the next template
FAR = 6.0  # Angstrom between C and N; a template that misses by more is refused
APART = 3.0  # above this most copied loops are over 2 A off, though closer than an arc
DOUBTFUL = 1.0  # Angstrom; the template differs this much around the gap
LONGEST_GUESS = 4  # residues; longer arcs are nearly always over 2 A off
NEAR = 12.0  # Angstrom; chains with no atom this close to a loop are left out when it is relaxed
FREE = 2  # residues on either side of a loop that move with it
HOLD = 12.0  # kcal/mol/A^2 on other heavy atoms
CLASH, CLASH_POLAR = 2.5, 2.2  # Angstrom between heavy atoms, and between two of N and O
CA_CA = 3.8  # Angstrom, across a trans peptide
C_TO_CA, CA_TO_N = 2.43, 2.43  # Angstrom, from C to the next CA, and from CA to the next N
SAME = {"MSE": "MET", "HYP": "PRO", "SEP": "SER", "TPO": "THR", "PTR": "TYR", "CSO": "CYS"}


@dataclasses.dataclass(frozen=True)
class Stretch:
    """Consecutive residues of one chain, by their number in the sequence."""

    chain: str
    start: int
    end: int

    def __len__(self) -> int:
        return self.end - self.start + 1

    def __str__(self) -> str:
        return f"{self.chain} {self.start}-{self.end}"

    def mask(self, s: Structure, margin: int = 0) -> np.ndarray:
        return s.mask(chain=self.chain, seq_id=range(self.start - margin, self.end + margin + 1))


@dataclasses.dataclass(frozen=True)
class Loop:
    """What became of a gap."""

    place: Stretch
    source: str = ""  # the template; empty if it is still a gap
    identity: float = 0.0  # of the sequence around and inside the gap
    fit: float | None = None  # RMSD of the template around the gap, Angstrom
    apart: float = 0.0  # the longer C-N distance at its ends before it was closed, Angstrom
    guess: bool = False
    refused: tuple[str, ...] = ()

    @property
    def built(self) -> bool:
        return bool(self.source)

    @property
    def trust(self) -> str:
        if not self.built:
            return "not built"
        if self.guess:
            return "guess"
        return "doubtful" if self.fit > DOUBTFUL or self.apart > APART else "good"

    def __str__(self) -> str:
        if not self.built:
            text = f"{self.place}: not built"
        elif self.guess:
            text = f"{self.place}: {self.source}, a guess that predicts nothing"
        else:
            text = f"{self.place}: from {self.source}, within {self.fit:.2f} A around the gap"
            text += f" ({self.trust})"
        return text + "".join(f"\n    refused {why}" for why in self.refused)


@dataclasses.dataclass(frozen=True)
class _Offer:
    source: str
    identity: float
    fit: float | None
    apart: float
    guess: bool
    residues: list  # (number, component, {atom: xyz}) for each


def build_loops(
    s: Structure,
    templates: Sequence[Structure] = (),
    *,
    longest_guess: int | Callable[[Stretch], int] = LONGEST_GUESS,
    wanted: Callable[[Stretch], bool] | None = None,
) -> tuple[Structure, list[Loop]]:
    """Fill the gaps of the protein chains.

    Parameters
    ----------
    templates
        In the order of preference. A template that hardly reaches the chain is used only if no
        other will do.
    longest_guess
        Without a template, gaps up to this many residues are closed with an arc; 0 for none.
        A callable can give a different limit for each gap.
    wanted
        Which gaps to fill, all by default.
    """
    if s.n_models > 1 or s.has_altlocs:
        raise StructureError("choose a model and one conformer first: s.model(0).conformer()")
    report: list[Loop] = []
    for place in protein_gaps(s):
        if wanted and not wanted(place):
            continue
        try:
            offers = _offers(s, place, templates, report)
        except LookupError as error:  # the residues next to the gap are incomplete
            report.append(Loop(place, refused=(str(error),)))
            continue
        limit = longest_guess(place) if callable(longest_guess) else longest_guess
        if len(place) <= limit:
            offers += _arc(s, place)
        refused, done = [], None
        for offer in offers:
            if offer.apart > FAR:
                refused.append(f"{offer.source}: an end is {offer.apart:.1f} A from the chain")
                continue
            better, why = _put_in(s, place, offer)
            if better is not None:
                s, done = better, offer
                break
            refused.append(f"{offer.source}: {why}")
        if done is None:
            report.append(Loop(place, refused=tuple(refused)))
        else:
            facts = (done.source, done.identity, done.fit, round(done.apart, 2), done.guess)
            report.append(Loop(place, *facts, tuple(refused)))
    return s, report


def protein_gaps(s: Structure) -> list[Stretch]:
    """Stretches inside protein chains that were not observed."""
    breaks, out = s.topology().breaks, []
    for before, n in zip(breaks.before.tolist(), breaks.unobserved.tolist(), strict=True):
        if n > 0 and s.residue_kind[before] == "protein":
            start = int(s.residues.seq_id[before]) + 1
            chain = str(s.chains.id[s.residues.chain[before]])
            out.append(Stretch(chain, start, start + n - 1))
    return out


# ----------------------------------------------------------------------------- templates


def _offers(s, place, templates, report) -> list[_Offer]:
    """Every stretch that could fill a gap: from the structure itself, then from the templates;
    those that hardly reach the chain come last."""
    entity = _entity(s, place.chain)
    target = _sequence(s, entity)
    window = range(place.start - AROUND, place.end + AROUND + 1)
    here = _backbone(s, place.chain, [i for i in window if not place.start <= i <= place.end])
    ends = (
        s.xyz[0][_atom(s, place, place.start - 1, "C")],
        s.xyz[0][_atom(s, place, place.end + 1, "N")],
    )
    offers = []
    for template in (s, *templates):
        own, found = template is s, []
        name = template.info.id or "template"
        for c in np.flatnonzero(template.entities.kind[template.chains.entity] == "protein"):
            chain = str(template.chains.id[c])
            if own and chain == place.chain:
                continue
            found += _matches(template, chain, place, target, here, ends, "" if own else name)
        found.sort(key=lambda x: (-round(x.identity, 1), x.fit))
        if own:  # a loop that was built has the trust of its original
            found = [_inherit(x, report, place) for x in found]
            found = sorted((x for x in found if x), key=lambda x: " (as in" in x.source)
        offers += found[:MOST_TRIED]
    return sorted(offers, key=lambda x: x.apart > APART)


def _matches(t: Structure, chain, place, target, here, ends, name) -> list[_Offer]:
    """Where the sequence around a gap fits a chain, each superposed on the structure."""
    sequence = _sequence(t, _entity(t, chain)) or _observed(t, chain)
    rows = np.flatnonzero(t.chains.id[t.residues.chain] == chain)
    present = dict(zip(t.residues.seq_id[rows].tolist(), rows.tolist(), strict=True))
    compared = [i for i in range(place.start - AROUND, place.end + AROUND + 1) if i in target]
    out = []
    for shift in range(min(sequence) - place.start, max(sequence) - place.end + 1):
        if any(i + shift not in present for i in range(place.start, place.end + 1)):
            continue
        same = sum(target[i] == sequence.get(i + shift) for i in compared) / len(compared)
        if same < LEAST_IDENTITY:
            continue
        there = _backbone(t, chain, [i + shift for i in {k[0] for k in here}])
        common = sorted(k for k in here if (k[0] + shift, k[1]) in there)
        both_sides = {k[0] < place.start for k in common}
        if len(common) < LEAST_ATOMS or len(both_sides) < 2:
            continue
        a = np.array([there[i + shift, atom] for i, atom in common])
        b = np.array([here[k] for k in common])
        rotation, move = superpose(a, b, np.ones(len(a)))
        fit = float(np.sqrt(((a @ rotation.T + move - b) ** 2).sum(axis=1).mean()))
        residues = []
        for i in range(place.start, place.end + 1):
            atoms = _atoms(t, present[i + shift])
            if target[i] != sequence.get(i + shift):
                atoms = {k: v for k, v in atoms.items() if k in BACKBONE}
            residues.append((i, target[i], {k: rotation @ v + move for k, v in atoms.items()}))
        if any(not {"N", "CA", "C"} <= r[2].keys() for r in residues):
            continue
        apart = _apart(residues, ends)
        out.append(_Offer(f"{name} chain {chain}".strip(), same, fit, apart, False, residues))
    return out


def _inherit(offer: _Offer, report: list[Loop], place: Stretch) -> _Offer | None:
    chain = offer.source.removeprefix("chain ")
    origin = [
        x
        for x in report
        if x.built
        and x.place.chain == chain
        and x.place.start <= place.end
        and place.start <= x.place.end
    ]
    if not origin:
        return offer
    if any(x.guess for x in origin):
        return None  # a guess is made again rather than copied
    names = ", ".join(dict.fromkeys(x.source.split(" (as in")[0] for x in origin))
    return dataclasses.replace(
        offer,
        source=f"{names} (as in chain {chain})",
        fit=max(offer.fit, *(x.fit for x in origin)),
        apart=max(offer.apart, *(x.apart for x in origin)),
    )


def _entity(s: Structure, chain: str) -> int:
    return int(s.chains.entity[s.chains.id.tolist().index(chain)])


def _sequence(s: Structure, entity: int) -> dict[int, str]:
    rows = s.sequences.entity == entity
    names = [SAME.get(n, n) for n in s.sequences.name[rows].tolist()]
    return dict(zip(s.sequences.seq_id[rows].tolist(), names, strict=True))


def _observed(s: Structure, chain: str) -> dict[int, str]:
    rows = s.chains.id[s.residues.chain] == chain
    names = [SAME.get(n, n) for n in s.residues.name[rows].tolist()]
    return dict(zip(s.residues.seq_id[rows].tolist(), names, strict=True))


def _atoms(s: Structure, residue: int) -> dict[str, np.ndarray]:
    """Heavy atoms, the first location of each."""
    out: dict[str, np.ndarray] = {}
    for i in range(s.atom_offsets[residue], s.atom_offsets[residue + 1]):
        if s.atoms.element[i] not in ("H", "D"):
            out.setdefault(str(s.atoms.name[i]), s.xyz[0][i])
    return out


def _backbone(s: Structure, chain: str, numbers) -> dict[tuple[int, str], np.ndarray]:
    rows = np.flatnonzero(s.mask(chain=chain, seq_id=list(numbers), atom=BACKBONE))
    number = s.residues.seq_id[s.atoms.residue[rows]].tolist()
    keys = zip(number, s.atoms.name[rows].tolist(), strict=True)
    return dict(zip(keys, s.xyz[0][rows], strict=True))


def _atom(s: Structure, place: Stretch, number: int, name: str) -> int:
    found = np.flatnonzero(s.mask(chain=place.chain, seq_id=number, atom=name))
    if len(found) != 1:
        raise LookupError(f"residue {number}, next to the gap, has no {name}")
    return int(found[0])


def _apart(residues, ends) -> float:
    first, last = residues[0][2]["N"], residues[-1][2]["C"]
    return float(max(np.linalg.norm(ends[0] - first), np.linalg.norm(ends[1] - last)))


# ----------------------------------------------------------------------------------- arc


def _arc(s: Structure, place: Stretch) -> list[_Offer]:
    """Backbones that join the ends, the least strained first.

    The observed C before the gap and N after it say where the first and the last C-alpha can be:
    each on a circle. The others lie on an arc between them.
    """
    n = len(place)
    ca, c = (s.xyz[0][_atom(s, place, place.start - 1, a)] for a in ("CA", "C"))
    far_n, far_ca = (s.xyz[0][_atom(s, place, place.end + 1, a)] for a in ("N", "CA"))
    points = {1: 72, 2: 36}.get(n, 12)
    firsts = _circle(ca, CA_CA, c, C_TO_CA, points)
    lasts = _circle(far_ca, CA_CA, far_n, CA_TO_N, points) if n > 1 else [None]
    traces = []
    for first in firsts:
        for last in lasts:
            if last is None:
                off = abs(np.linalg.norm(far_ca - first) - CA_CA)
                off += abs(np.linalg.norm(far_n - first) - CA_TO_N)
                inner = [np.array([first])]
            else:
                span, room = np.linalg.norm(last - first), (n - 1) * CA_CA
                off = abs(span - CA_CA) if n == 2 else max(0.0, span - room)
                inner = _between_ends(first, last, n - 1)
            for middle in inner:
                cas = np.concatenate([[ca], middle, [far_ca]])
                u, v = cas[:-2] - cas[1:-1], cas[2:] - cas[1:-1]
                cosine = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
                turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
                # outside this range no peptide planes give a good N-CA-C angle
                bent = np.clip(90 - turn, 0, None) + np.clip(turn - 145, 0, None)
                traces.append((10 * off + bent.sum() / 10, len(traces), cas))
    traces.sort(key=lambda x: x[:2])
    target = _sequence(s, _entity(s, place.chain))
    names = [target[i] for i in range(place.start, place.end + 1)]
    others = s.xyz[0][~place.mask(s, margin=1) & ~s.mask(kind="water")]
    found = []
    for cost, order, cas in traces[:60]:
        atoms, bent = _backbone_on(cas, c, far_n)
        x = np.array([v for a in atoms for v in a.values()])
        cost += len(neighbors(x, others, CLASH)) + bent / 10
        residues = [(place.start + i, names[i], a) for i, a in enumerate(atoms)]
        found.append((cost, order, residues))
    found.sort(key=lambda x: x[:2])
    return [
        _Offer("arc", 0.0, None, _apart(r, (c, far_n)), True, r) for _, _, r in found[:MOST_TRIED]
    ]


def _circle(a, from_a: float, b, from_b: float, points: int) -> np.ndarray:
    """Points at given distances from two others."""
    span = np.linalg.norm(b - a)
    axis = (b - a) / span
    along = (span**2 + from_a**2 - from_b**2) / (2 * span)
    side = _across(np.eye(3)[np.argmin(np.abs(axis))], axis)
    turn = np.linspace(0, 2 * np.pi, points, endpoint=False)[:, None]
    ring = np.cos(turn) * side + np.sin(turn) * np.cross(axis, side)
    return a + along * axis + np.sqrt(max(from_a**2 - along**2, 0.0)) * ring


def _between_ends(first, last, n: int) -> list[np.ndarray]:
    """C-alphas on arcs of n steps from `first` to `last`, both included, turned about them."""
    span = np.linalg.norm(last - first)
    if n == 1:
        return [np.array([first, last])]
    axis = (last - first) / max(span, 1e-6)
    if span >= n * CA_CA * 0.999:
        return [first + np.linspace(0, span, n + 1)[:, None] * axis]
    low, high = 1e-6, 2 * np.pi / n
    for _ in range(50):  # n chords of a circle: 2 r sin(t/2) = CA_CA, 2 r sin(n t/2) = span
        t = (low + high) / 2
        if CA_CA * np.sin(n * t / 2) / np.sin(t / 2) > span:
            low = t
        else:
            high = t
    radius, angle = CA_CA / 2 / np.sin(t / 2), -n * t / 2 + t * np.arange(n + 1)
    along = radius * (np.sin(angle) + np.sin(n * t / 2))
    up = radius * (np.cos(angle) - np.cos(n * t / 2))
    side = _across(np.eye(3)[np.argmin(np.abs(axis))], axis)
    turns = np.radians(range(0, 360, 30))
    sides = [np.cos(a) * side + np.sin(a) * np.cross(axis, side) for a in turns]
    return [first + along[:, None] * axis + up[:, None] * x for x in sides]


def _backbone_on(cas: np.ndarray, c, far_n) -> tuple[list[dict], float]:
    """N, CA, C and O of the residues between the first and last C-alpha, and how far the
    N-CA-C angles are from 111 degrees on average."""
    n = len(cas) - 1
    atoms = [{"CA": x} for x in cas]
    directions = np.diff(cas, axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # the planes of the first and last peptide hold the observed C and N
    tilts = [_across(c - cas[0], directions[0])] + [None] * (n - 2)
    tilts.append(_across(cas[-1] - far_n, directions[-1]))
    circle = np.radians(np.arange(0, 360, 10))[:, None]
    for i in range(1, n - 1):  # the others are turned for a good angle at each C-alpha
        before, u = -1.40 * directions[i - 1] - 0.40 * tilts[i - 1], directions[i]
        v = _across(-tilts[i - 1], u)
        tried = np.cos(circle) * v + np.sin(circle) * np.cross(u, v)
        off = np.abs(_between(before, 1.42 * u + 0.55 * tried) - 111)
        if i == n - 2:
            after = 1.42 * directions[-1] + 0.55 * tilts[-1]
            off += np.abs(_between(after, -1.40 * u - 0.40 * tried) - 111)
        tilts[i] = tried[np.argmin(off)]
    for i, (u, w) in enumerate(zip(directions, tilts, strict=True)):
        atoms[i]["C"] = cas[i] + 1.42 * u + 0.55 * w
        atoms[i]["O"] = atoms[i]["C"] + 0.19 * u + 1.21 * w
        atoms[i + 1]["N"] = cas[i + 1] - 1.40 * u - 0.40 * w
    inner = [{k: a[k] for k in BACKBONE} for a in atoms[1:-1]]
    return inner, float(np.mean([abs(_angle(a["N"], a["CA"], a["C"]) - 111) for a in inner]))


def _across(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The direction of `v` at right angles to the unit vector `u`."""
    out = v - (v @ u) * u
    return out / max(np.linalg.norm(out), 1e-6)


def _between(v: np.ndarray, many: np.ndarray) -> np.ndarray:
    """Angles in degrees between a vector and each of many."""
    cosine = many @ v / np.linalg.norm(v) / np.linalg.norm(many, axis=1)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


# ------------------------------------------------------------------------------ building


def _put_in(s: Structure, place: Stretch, offer: _Offer) -> tuple[Structure | None, str]:
    """The structure with the relaxed loop, or None and what is wrong with it."""
    joined = _insert(s, place, offer.residues)
    joined = _nearby(joined[~joined.mask(kind="water")], place)
    known = set()
    if not offer.guess:  # inside a copied loop a cis peptide is the template's
        known = _cis(joined, joined.xyz[0], place) & set(range(place.start + 1, place.end + 1))
    system = _typed(joined, place)
    if len(system.undefined) or system.missing:
        return None, "a neighbour has no parameters"
    t = system.structure
    held = (t.atoms.element != "H") & ~place.mask(t, FREE)
    done = minimize(system, hold=held, strength=HOLD, built=place.mask(t), steps=3000)
    relaxed = done.structure
    wrong = _faults(done.system, place, known) + [str(i) for i in done.issues]
    if wrong:
        return None, "; ".join(wrong)
    rows = np.unique(relaxed.atoms.residue[place.mask(relaxed)]).tolist()
    residues = [
        (int(relaxed.residues.seq_id[r]), str(relaxed.residues.name[r]), _atoms(relaxed, r))
        for r in rows
    ]
    out = _insert(s, place, residues)
    # the residues beside the loop moved with it
    xyz, moved = out.xyz[0].copy(), {}
    for r in np.unique(relaxed.atoms.residue[place.mask(relaxed, FREE)]).tolist():
        number = int(relaxed.residues.seq_id[r])
        moved |= {(number, k): v for k, v in _atoms(relaxed, r).items()}
    for i in np.flatnonzero(place.mask(out, FREE)).tolist():
        key = (int(out.residues.seq_id[out.atoms.residue[i]]), str(out.atoms.name[i]))
        xyz[i] = moved.get(key, xyz[i])
    return out.with_xyz(xyz), ""


def _insert(s: Structure, place: Stretch, residues) -> Structure:
    """The structure with these residues, linked to those at both ends."""
    s = s[~place.mask(s)]
    chain, m = s.chains.id.tolist().index(place.chain), len(residues)
    names = [a for r in residues for a in r[2]]
    n = len(names)
    numbers = np.array([r[0] for r in residues])
    added = Residues(
        name=np.array([r[1] for r in residues]),
        chain=np.full(m, chain),
        seq_id=numbers,
        auth_seq_id=_author_numbers(s, place, numbers),
        ins_code=np.full(m, ""),
    )
    all_residues = Residues.concatenate([s.residues, added])
    # by chain, and within a chain by number
    keys = (np.arange(len(all_residues)), all_residues.seq_id, all_residues.chain)
    order = np.lexsort(keys)
    position = np.empty(len(order), np.int64)
    position[order] = np.arange(len(order))
    atoms = Atoms.concatenate(
        [
            s.atoms,
            Atoms(
                name=np.array(names),
                element=np.array([a[0] for a in names]),
                altloc=np.full(n, ""),
                residue=np.repeat(len(s.residues) + np.arange(m), [len(r[2]) for r in residues]),
                occupancy=np.ones(n),
                b_iso=np.zeros(n),
                charge=np.zeros(n, s.atoms.charge.dtype),
                serial=np.zeros(n, s.atoms.serial.dtype),
            ),
        ]
    )
    rows = np.argsort(position[atoms.residue], kind="stable")
    new_row = np.empty(len(rows), np.int64)
    new_row[rows] = np.arange(len(rows))
    xyz = np.concatenate([s.xyz[0], [x for r in residues for x in r[2].values()]])
    out = dataclasses.replace(
        s,
        atoms=atoms[rows].replace(residue=position[atoms.residue[rows]]),
        residues=all_residues[order],
        xyz=xyz[rows][None],
        links=s.links.replace(a=new_row[s.links.a], b=new_row[s.links.b]),
    )
    ends = ((place.start - 1, place.start), (place.end, place.end + 1))
    a = np.array([_atom(out, place, i, "C") for i, _ in ends])
    b = np.array([_atom(out, place, j, "N") for _, j in ends])
    seams = Links(a, b, np.full(2, "covale"), np.ones(2, bool))
    return dataclasses.replace(out, links=Links.concatenate([out.links, seams]))


def _author_numbers(s: Structure, place: Stretch, numbers: np.ndarray) -> np.ndarray:
    """The authors' numbers, counted on from the residue before the gap."""
    r = s.atoms.residue[_atom(s, place, place.start - 1, "C")]
    return numbers + int(s.residues.auth_seq_id[r]) - int(s.residues.seq_id[r])


def _nearby(s: Structure, place: Stretch) -> Structure:
    close = np.unique(neighbors(s.xyz[0][place.mask(s, 1)], s.xyz[0], NEAR)[:, 1])
    chains = np.unique(s.residues.chain[s.atoms.residue[close]])
    return s[np.isin(s.residues.chain[s.atoms.residue], chains)]


def _typed(s: Structure, place: Stretch) -> System:
    """With CHARMM36. Residues it does not know are left out, unless they are beside the loop."""
    ff = ForceField.charmm36()
    for _ in range(4):  # leaving one out can make its neighbour unknown
        system = ff.assign(prepare(s.topology()).apply())
        t, unknown = system.structure, system.undefined
        beside = np.unique(t.atoms.residue[place.mask(t, FREE + 1)])
        if len(unknown) == 0 or np.isin(unknown, beside).any():
            break
        for r in unknown.tolist():
            same = {"chain": t.chains.id[t.residues.chain[r]], "residue": t.residues.name[r]}
            s = s[~s.mask(auth_seq_id=t.residues.auth_seq_id[r], **same)]
    return system


# ------------------------------------------------------------------------------ checking


def _peptides(s: Structure, x: np.ndarray, place: Stretch) -> dict[int, float]:
    """The twist of each peptide of a loop and its ends, by the number of the second residue."""
    numbers = range(place.start, place.end + 2)
    names = ((-1, "CA"), (-1, "C"), (0, "N"), (0, "CA"))
    rows = [[_atom(s, place, i + k, a) for k, a in names] for i in numbers]
    return dict(zip(numbers, np.abs(_torsion(x[rows])).tolist(), strict=True))


def _cis(s: Structure, x: np.ndarray, place: Stretch) -> set[int]:
    return {i for i, w in _peptides(s, x, place).items() if w <= 30}


def _faults(system: System, place: Stretch, known_cis: set[int]) -> list[str]:
    s, x, out = system.structure, system.structure.xyz[0], []
    for i in (place.start - 1, place.end):
        a, b, c, d = (
            x[_atom(s, place, *k)] for k in ((i, "CA"), (i, "C"), (i + 1, "N"), (i + 1, "CA"))
        )
        off = max(abs(_angle(a, b, c) - 116.6), abs(_angle(b, c, d) - 121.7))
        if not 1.2 <= np.linalg.norm(b - c) <= 1.5 or off > 15:
            out.append("not closed")
            break
    twists = _peptides(s, x, place)
    if any(30 < w < 150 for w in twists.values()):
        out.append("a twisted peptide")
    # proline too: cis is right for it at times, but nothing says so here
    if {i for i, w in twists.items() if w <= 30} - known_cis:
        out.append("a cis peptide")
    n, bonded = (
        len(s),
        np.concatenate([system.topology.bond_index, system.topology.angles[:, [0, 2]]]),
    )
    known = np.unique(np.sort(bonded, axis=1).astype(np.int64) @ [n, 1])
    heavy = ~np.isin(s.atoms.element, ["H", *METALS])
    mine = np.flatnonzero(place.mask(s) & heavy)
    pairs = neighbors(x[mine], x, CLASH)
    i, j = mine[pairs[:, 0]], pairs[:, 1]
    apart = np.linalg.norm(x[i] - x[j], axis=1)
    polar = np.isin(s.atoms.element, ("N", "O"))
    close = heavy[j] & (i != j) & ((apart < CLASH_POLAR) | ~(polar[i] & polar[j]))
    close &= ~np.isin(np.sort(np.stack([i, j], axis=1), axis=1).astype(np.int64) @ [n, 1], known)
    if close.any():
        out.append("clashes")
    return out


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
