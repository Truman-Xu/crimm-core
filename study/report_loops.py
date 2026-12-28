"""Tables from the output of `score_loops.py`.

python study/report_loops.py SCORED...
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
from common import loops

METHODS = ("deposited", "homology", "alphafold", "relatives", "backbone", "arc")
BINS = ((1, 4), (5, 8), (9, 12), (13, 20), (21, 10_000))
STAGES = ("built", "minimized", "guarded", "own")  # own: crimm-core's minimizer


def share(rows, stage: str, *criteria: str) -> str:
    """How many of the rows meet all criteria at a stage; what failed on the way does not."""
    met = sum(all(r.get(stage, {}).get(c) for c in criteria) for r in rows)
    return f"{met}/{len(rows)}"


def size(row) -> int:
    return row["loop"]["end"] - row["loop"]["start"] + 1


def table(title: str, head: list[str], lines: list[list]) -> None:
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |")
    print("| --- |" + " ---: |" * (len(head) - 1))
    for line in lines:
        print("| " + " | ".join(str(x) for x in line) + " |")


def quartiles(values) -> str:
    if not len(values):
        return "-"
    low, middle, high = np.percentile(values, (25, 50, 75))
    return f"{middle:.2f} ({low:.2f}-{high:.2f})"


def main() -> None:
    rows = [json.loads(x) for name in sys.argv[1:] for x in Path(name).read_text().splitlines()]
    listed = {(x["id"], x["chain"], x["start"], x["kind"]) for x in loops()}
    rows = [
        r for r in rows if tuple(r["loop"][k] for k in ("id", "chain", "start", "kind")) in listed
    ]
    stages = [s for s in STAGES if any(s in r for r in rows)]
    for kind in ("hidden", "gap"):
        mine = [r for r in rows if r["loop"]["kind"] == kind]
        by_method = {m: [r for r in mine if r["method"] == m] for m in METHODS}
        by_method = {m: found for m, found in by_method.items() if found}
        good = ("closed", "free", "plausible")
        for stage in stages:
            lines = [
                [method, f"{sum('built' in r for r in found)}/{len(found)}"]
                + [share([r for r in found if stage in r], stage, c) for c in (*good,)]
                + [share(found, stage, *good)]
                for method, found in by_method.items()
            ]
            table(f"{kind}, {stage}", ["Method", "Built", *good, "all three, of all"], lines)

        lines = []
        for method, found in by_method.items():
            seams = [max(r["built"]["seams"]) for r in found if "built" in r]
            off = [x for x in seams if x > 2.0]
            lines.append([method, quartiles(seams), f"{len(off)}/{len(seams)}"])
        table(f"{kind}: the longer C-N of the two ends", ["Method", "Angstrom", "over 2"], lines)

        for stage in stages[1:]:
            lines = []
            for low, high in BINS:
                line = [f"{low}-{high}" if high < 10_000 else f"over {low - 1}"]
                for found in by_method.values():
                    here = [r for r in found if low <= size(r) <= high]
                    line.append(share(here, stage, *good))
                lines.append(line)
            table(f"{kind}, {stage}: all three, by length", ["Residues", *by_method], lines)

        if kind == "hidden":
            for stage in stages:
                lines = []
                for low, high in BINS[:-1]:
                    line = [f"{low}-{high}"]
                    for found in by_method.values():
                        here = [r[stage]["rmsd"] for r in found if stage in r
                                and low <= size(r) <= high]  # fmt: skip
                        line.append(f"{quartiles(here)}, {len(here)}")
                    lines.append(line)
                table(f"backbone RMSD, {stage}: median (quartiles), n", ["Residues", *by_method],
                      lines)  # fmt: skip

        for stage in stages[1:]:
            lines = []
            for method, found in by_method.items():
                last = [r[stage] for r in found if stage in r]
                phi = sum(m["positive_phi"] for m in last), sum(m["phi"] for m in last)
                wrong = [sum(bool(m[c]) for m in last) for c in ("twisted", "cis", "mirrored")]
                lines.append([method, len(last), *wrong, f"{phi[0] / max(phi[1], 1):.0%}"])
            head = ["Method", "Loops", "twisted peptide", "cis", "D residue", "phi > 0, not Gly"]
            table(f"{kind}, {stage}: what is wrong", head, lines)

        reasons = collections.Counter(
            (r["method"], r["failed"].split("\n")[0][:90]) for r in mine if "failed" in r
        )
        print(f"\n{kind}: failures")
        for (method, why), n in reasons.most_common(25):
            print(f"{n:5}  {method}: {why}")

    lines = []
    for low, high in ((0, 0.3), (0.3, 0.6), (0.6, 1), (1, 2), (2, 99)):
        near = [r for r in rows if low <= r.get("source", {}).get("local_rmsd", -1) < high]
        near = [r for r in near if r["method"] in ("homology", "alphafold") and "built" in r]
        lines.append(
            [
                f"{low}-{high}",
                len(near),
                share(near, "built", "closed"),
                share(near, "minimized", "closed"),
                share(near, "minimized", *good),
                share(near, "guarded", *good),
            ]
        )
    head = ["Local RMSD", "Loops", "closed", "min: closed", "min: all three", "guarded: all three"]
    table("copied loops, by how well the template fits around the gap", head, lines)

    crashed = collections.Counter(
        (r["method"], "saved" if "built" in r else "lost") for r in rows if "crash" in r
    )
    print("\nloops for which crimm crashed, and whether another template would do:", dict(crashed))

    gaps = collections.defaultdict(dict)
    for r in rows:
        if r["loop"]["kind"] == "gap":
            key = tuple(r["loop"][k] for k in ("id", "chain", "start"))
            gaps[key][r["method"]] = r
    order = ("homology", "alphafold", "backbone", "arc")
    for stage in stages[1:]:

        def passes(gap, method, stage=stage):
            return all(gap.get(method, {}).get(stage, {}).get(c) for c in good)

        first = collections.Counter(
            next((m for m in order if passes(g, m)), "none") for g in gaps.values()
        )
        print(f"\nreal gaps, {stage}: first method that meets all three:", dict(first))


if __name__ == "__main__":
    main()
