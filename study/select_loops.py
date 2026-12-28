"""Choose the loops of step 3: hidden known ones, and the real gaps of the same entries.

    python study/select_loops.py MIRROR [--split work]

A hidden loop is an observed stretch, mostly outside helices and strands, whose residues are
taken away and built again. Each protein gets the length with the fewest loops so far that it
has room for, so every length comes from many proteins. Of a protein with several copies only
the first is used. Writes `study/loops.csv`.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from common import AMINO_ACIDS, entries, load

SEED = 3
LENGTHS = (2, 4, 6, 8, 10, 12, 16, 20)
FLANK = 5  # observed residues wanted on either side
MOST_REGULAR = 0.4  # share of a loop that may be helix or strand
# C-alpha distances (Angstrom) to the 2nd, 3rd and 4th next residue, as in P-SEA
HELIX = ((5.5, 0.5), (5.3, 0.5), (6.4, 0.6))
STRAND = ((6.7, 0.6), (9.9, 0.9), (12.4, 1.1))


def regular(ca: np.ndarray) -> np.ndarray:
    """Which residues of an unbroken stretch are in a helix or strand."""
    found = np.zeros(len(ca), bool)
    n = len(ca) - 4
    if n <= 0:
        return found
    for shape in (HELIX, STRAND):
        fits = np.ones(n, bool)
        for step, (mean, spread) in enumerate(shape, start=2):
            distance = np.linalg.norm(ca[step : step + n] - ca[:n], axis=1)
            fits &= np.abs(distance - mean) <= spread
        for i in np.flatnonzero(fits):
            found[i : i + 5] = True
    return found


def hidden(s, chain: int, length: int, rng) -> int | None:
    """The first residue number of a stretch that can be hidden, picked at random."""
    rows = np.arange(s.residue_offsets[chain], s.residue_offsets[chain + 1])
    ca = np.full((len(rows), 3), np.nan)
    usable = np.zeros(len(rows), bool)
    for k, r in enumerate(rows):
        atoms = slice(s.atom_offsets[r], s.atom_offsets[r + 1])
        names = s.atoms.name[atoms].tolist()
        if s.residues.name[r] in AMINO_ACIDS and {"N", "CA", "C", "O"} <= set(names):
            usable[k] = True
            ca[k] = s.xyz[0][atoms][names.index("CA")]
    number = s.residues.seq_id[rows]
    span = length + 2 * FLANK
    starts = []
    for i in range(len(rows) - span + 1):
        window = slice(i, i + span)
        joined = number[i + span - 1] - number[i] == span - 1
        steps = np.linalg.norm(np.diff(ca[window], axis=0), axis=1)
        if joined and usable[window].all() and (steps < 4.2).all():
            inside = regular(ca[window])[FLANK : FLANK + length]
            if inside.mean() <= MOST_REGULAR:
                starts.append(int(number[i + FLANK]))
    return rng.choice(starts) if starts else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("--split", default="work")
    args = parser.parse_args()
    rng = random.Random(SEED)
    out, used = [], dict.fromkeys(LENGTHS, 0)
    for entry in entries(args.split):
        s = load(args.mirror, entry)
        kinds = s.entities.kind[s.chains.entity]
        _, first = np.unique(s.chains.entity, return_index=True)
        proteins = [c for c in sorted(first.tolist()) if kinds[c] == "protein"]
        breaks = s.topology().breaks
        for before, lost in zip(breaks.before.tolist(), breaks.unobserved.tolist(), strict=True):
            chain = int(s.residues.chain[before])
            if lost and chain in proteins:
                start = int(s.residues.seq_id[before]) + 1
                out.append((entry, s.chains.id[chain], start, start + lost - 1, "gap"))
        if not proteins:
            continue
        chain = rng.choice(proteins)
        for length in sorted(LENGTHS, key=lambda n: (used[n], -n)):
            start = hidden(s, chain, length, rng)
            if start is not None:
                out.append((entry, s.chains.id[chain], start, start + length - 1, "hidden"))
                used[length] += 1
                break
    with open(Path(__file__).with_name("loops.csv"), "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "chain", "start", "end", "kind"])
        writer.writerows(out)
    for kind in ("hidden", "gap"):
        sizes = [end - start + 1 for _, _, start, end, k in out if k == kind]
        n = len({row[0] for row in out if row[4] == kind})
        print(f"{kind}: {len(sizes)} in {n} entries, median length {np.median(sizes):g}")
    print("hidden, by length:", used)


if __name__ == "__main__":
    main()
