"""Fill the gaps of a protein with the first loop that holds up, and say where each came from.

    filled, report = fill(structure, candidates)
    for gap in report:
        print(gap)

For each gap the sources are tried in this order: another copy of the protein in the structure
itself, then the loops of `build_loops.py` by homology, from AlphaFold, from relatives without
side chains, and an arc. Templates whose ends reach the chain come before those that miss it by
some Angstrom, and an arc, which is a guess, is used for short gaps only. A loop is put in only if
it is closed, free of clashes, plausible and not strained after it was relaxed. Otherwise the next
one is tried, and a gap for which none will do stays a gap.
"""

import argparse
import dataclasses
import json
import multiprocessing
import time
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import BACKBONE, load, loop_mask, loops, residues_of
from crimm_core._native import neighbors
from crimm_core.geometry import superpose
from score_loops import CLASH, FREE, atom, insert, measure, nearby, relax, typed

ORDER = ("homology", "alphafold", "backbone", "arc")
FAR = 6.0  # Angstrom between C and N; a template that misses by more is refused
APART = 3.0  # above this most copied loops are over 2 A off, though closer than an arc
LONGEST_GUESS = 4  # residues; of longer hidden arcs 101 of 104 were over 2 A off
AROUND = 10  # residues on either side by which a loop is fitted
DOUBTFUL = 1.0  # Angstrom; the template differs this much around the gap


@dataclasses.dataclass
class Gap:
    """What became of a gap."""

    chain: str
    start: int
    end: int
    source: str = ""  # empty: still a gap
    fit: float | None = None  # RMSD of the template around the gap, Angstrom
    apart: float = 0.0  # the longer C-N distance at its ends before it was closed, Angstrom
    guess: bool = False
    refused: tuple[str, ...] = ()

    @property
    def trust(self) -> str:
        if not self.source:
            return "not built"
        if self.guess:
            return "a guess: it closes the chain and predicts nothing"
        poor = self.fit is None or self.fit > DOUBTFUL or self.apart > APART
        return "doubtful" if poor else "good"

    def __str__(self) -> str:
        fit = "" if self.fit is None else f", template within {self.fit:.2f} A around the gap"
        text = f"{self.chain} {self.start}-{self.end}: {self.source or 'gap'}{fit} ({self.trust})"
        return text + "".join(f"\n    refused {why}" for why in self.refused)


def candidates(directory: Path, entry: str) -> list[dict]:
    """The loops that `build_loops.py` made for the gaps of an entry."""
    return [
        r for p in sorted(directory.glob(f"{entry}_*_gap.json")) for r in json.loads(p.read_text())
    ]


def fill(
    s: cc.Structure, built: list[dict], longest_guess: int = LONGEST_GUESS, wanted=None
) -> tuple[cc.Structure, list[Gap]]:
    """Waters do not stand in the way of a loop; those inside one are left out, as an issue.
    A gap for which there is no template and that is longer than `longest_guess` stays. `wanted`
    tells which gaps to fill, all by default."""
    report = []
    for loop in gaps_of(s):
        if wanted and not wanted(loop):
            continue
        gap = Gap(loop["chain"], loop["start"], loop["end"])
        try:
            found = [(ends_apart(s, loop, x[-1]), *x) for x in offers(s, loop, built, report)]
        except LookupError as error:  # the residues next to the gap are incomplete
            found, gap.refused = [], (f"every loop: {error}",)
        # templates that reach the chain, those that hardly do, and guesses; else in their order
        found.sort(key=lambda x: (x[3], x[0] > APART))
        for apart, source, fit, guess, before, residues in found:
            if guess and len(residues) > longest_guess:
                better, why = None, f"{len(residues)} residues are too many for a guess"
            elif apart > FAR:
                better, why = None, f"an end is {apart:.1f} A from the chain"
            else:
                better, why = put_in(s, loop, residues, guess)
            if better is not None:
                s, gap.source, gap.fit, gap.guess = better, source, fit, guess
                gap.apart = round(max(apart, before), 2)
                break
            gap.refused += (f"{source}: {why}",)
        report.append(gap)
    new = built_mask(s, report) & (s.atoms.element != "H")
    water = np.flatnonzero(s.mask(kind="water"))
    pairs = neighbors(s.xyz[0][water], s.xyz[0][new], CLASH)
    inside = np.unique(s.atoms.residue[water[pairs[:, 0]]])
    if len(inside):
        issue = cc.Issue("water-in-loop", "waters where a loop was built left out", len(inside))
        s = s[~np.isin(s.atoms.residue, inside)].with_issues(issue)
    return s, report


def built_mask(s: cc.Structure, report: list[Gap]) -> np.ndarray:
    """The atoms of the loops that were put in."""
    out = np.zeros(len(s), bool)
    for gap in report:
        if gap.source:
            out |= s.mask(chain=gap.chain, seq_id=range(gap.start, gap.end + 1))
    return out


def gaps_of(s: cc.Structure) -> list[dict]:
    """The gaps inside protein chains."""
    breaks = s.topology().breaks
    out = []
    for before, missing in zip(breaks.before.tolist(), breaks.unobserved.tolist(), strict=True):
        if missing > 0 and s.residue_kind[before] == "protein":
            start = int(s.residues.seq_id[before]) + 1
            chain = str(s.chains.id[s.residues.chain[before]])
            out.append({"chain": chain, "start": start, "end": start + missing - 1})
    return out


def ends_apart(s: cc.Structure, loop: dict, residues: list[dict]) -> float:
    """The longer of the two C-N distances between a loop and the chain, in Angstrom."""
    before = s.xyz[0][atom(s, loop, loop["start"] - 1, "C")]
    after = s.xyz[0][atom(s, loop, loop["end"] + 1, "N")]
    first, last = residues[0]["atoms"], residues[-1]["atoms"]
    if "N" not in first or "C" not in last:
        return float("inf")  # nothing to join; the other loops may do
    return float(max(np.linalg.norm(before - first["N"]), np.linalg.norm(after - last["C"])))


def offers(s: cc.Structure, loop: dict, built: list[dict], report: list[Gap]):
    """Source, fit around the gap, whether it is a guess, how far apart its ends were when it was
    first built (if that was in another chain), and residues of each loop there is.

    A loop that was itself filled in is no better in a second chain: it keeps its source, and its
    fit is the worse of the two.
    """
    wanted = loop["end"] - loop["start"] + 1
    entity = dict(zip(s.chains.id.tolist(), s.chains.entity.tolist(), strict=True))
    twins = [c for c in entity if entity[c] == entity[loop["chain"]]]
    found = []
    for chain in twins:
        residues = residues_of(s, loop | {"chain": chain})
        if chain != loop["chain"] and len(residues) == wanted:
            placed = moved(s, loop, chain, residues)
            if placed is None:
                continue
            fit, residues = placed
            origin = [g for g in report if g.chain == chain and g.source and overlap(g, loop)]
            source, guess = f"chain {chain} of the same structure", False
            if origin:
                fits = [fit, *(g.fit for g in origin if g.fit is not None)]
                sources = ", ".join(dict.fromkeys(g.source.split(" (as in")[0] for g in origin))
                guess = any(g.guess for g in origin)
                source = f"{sources} (as in chain {chain})"
                fit = None if guess else max(fits)
            apart = max((g.apart for g in origin), default=0.0)
            found.append((bool(origin), fit, source, guess, apart, residues))
    # observed loops first, then the closest
    for _, fit, source, guess, apart, residues in sorted(found, key=lambda x: (x[0], x[1] or 0.0)):
        yield source, fit, guess, apart, residues
    for method in ORDER:
        for row in built:
            here = row["loop"]
            same = here["start"] == loop["start"] and here["end"] == loop["end"]
            if row["method"] != method or not same or here["chain"] not in twins:
                continue
            residues, source = row.get("residues") or [], row.get("source", {})
            if len(residues) != wanted:
                continue
            if here["chain"] != loop["chain"]:
                placed = moved(s, loop, here["chain"], residues)
                if placed is None:
                    continue
                residues = placed[1]
            template = f" from {source['template']}" if source.get("template") else ""
            yield method + template, source.get("local_rmsd"), method == "arc", 0.0, residues


def overlap(gap: Gap, loop: dict) -> bool:
    return gap.start <= loop["end"] and loop["start"] <= gap.end


def moved(s: cc.Structure, loop: dict, chain: str, residues: list[dict]):
    """(RMSD, residues) of a loop of another chain, brought to this one by what surrounds it."""
    around = (loop["start"] - AROUND, loop["end"] + AROUND)
    wide = {"start": around[0], "end": around[1]}
    here, there = (
        {
            (r["number"], a): r["atoms"][a]
            for r in residues_of(s, wide | {"chain": c})
            if not loop["start"] <= r["number"] <= loop["end"]
            for a in BACKBONE
            if a in r["atoms"]
        }
        for c in (loop["chain"], chain)
    )
    common = sorted(here.keys() & there.keys())
    if len(common) < 12:
        return None
    a, b = np.array([there[k] for k in common]), np.array([here[k] for k in common])
    rotation, shift = superpose(a, b, np.ones(len(a)))
    fit = float(np.sqrt(((a @ rotation.T + shift - b) ** 2).sum(axis=1).mean()))
    return fit, [
        r | {"atoms": {n: (rotation @ np.array(x) + shift).tolist() for n, x in r["atoms"].items()}}
        for r in residues
    ]


def put_in(s: cc.Structure, loop: dict, residues: list[dict], guess: bool):
    """The structure with the relaxed loop, or None and what is wrong with it."""
    joined = nearby(insert(s, loop, residues), loop)
    joined = joined[~joined.mask(kind="water")]
    first = measure(joined.topology(), joined.xyz[0], loop, None)
    inside = range(loop["start"] + 1, loop["end"] + 1)
    known = () if guess else [i for i in first["cis"] + first["cis_proline"] if i in inside]
    system, _ = typed(joined, loop)
    if len(system.undefined):
        return None, "a neighbour has no parameters"
    t = system.structure
    done = relax(system, loop, loop_mask(t, loop, margin=FREE))
    result = measure(system.topology, done.structure.xyz[0], loop, None, known)
    wrong = [c for c in ("closed", "free", "plausible") if not result[c]]
    if wrong or done.issues:
        said = [f"not {c}" for c in wrong] + [str(i) for i in done.issues]
        return None, "; ".join(said)
    relaxed = done.structure
    out = insert(s, loop, heavy(relaxed, loop))
    # the residues next to the loop were free to move with it
    beside = loop | {"start": loop["start"] - FREE, "end": loop["end"] + FREE}
    new = {(r["number"], a): x for r in residues_of(relaxed, beside) for a, x in r["atoms"].items()}
    xyz = out.xyz[0].copy()
    for i in np.flatnonzero(loop_mask(out, beside)).tolist():
        key = (int(out.residues.seq_id[out.atoms.residue[i]]), str(out.atoms.name[i]))
        xyz[i] = new.get(key, xyz[i])
    return out.with_xyz(xyz), ""


def heavy(s: cc.Structure, loop: dict) -> list[dict]:
    return residues_of(s[s.atoms.element != "H"], loop)


def attempt(task) -> dict:
    mirror, entry, loops_made = task
    start = time.time()
    try:
        s, report = fill(load(mirror, entry), candidates(loops_made, entry))
        left = len(gaps_of(s))
        row = {"gaps": [dataclasses.asdict(g) | {"trust": g.trust} for g in report], "left": left}
    except Exception as error:
        row = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
    return {"id": entry, "seconds": round(time.time() - start, 1)} | row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("loops", type=Path, help="output of build_loops.py")
    parser.add_argument("--only", nargs="*", help="print what becomes of these entries")
    parser.add_argument("--output", type=Path, help="all entries, one line of JSON each")
    parser.add_argument("--jobs", type=int, default=14)
    args = parser.parse_args()
    for entry in args.only or ():
        _, gaps = fill(load(args.mirror, entry), candidates(args.loops, entry))
        print(*gaps, sep="\n")
    if args.output:
        chosen = sorted({x["id"] for x in loops() if x["kind"] == "gap"})
        tasks = [(args.mirror, e, args.loops) for e in chosen]
        with multiprocessing.Pool(args.jobs) as pool, open(args.output, "w") as file:
            for row in pool.imap_unordered(attempt, tasks):
                file.write(json.dumps(row) + "\n")
                file.flush()


if __name__ == "__main__":
    main()
