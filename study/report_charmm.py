"""Tables from the output of `to_charmm.py`.

python study/report_charmm.py OUTPUT
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

from common import HERE
from to_charmm import ROUTES, STAGES


def why(row: dict) -> str:
    """The error of an entry without its numbers and names."""
    text = row.get("error", "")
    if "overlap" in text:
        pair = re.findall(r"/([\w'*]+)", text)
        caps = {"NT", "CAT", "CAY", "CY", "OY"}
        if set(pair) == {"O", "NT"}:
            return "cap on the O of its residue"
        return "cap on another atom" if caps & set(pair) else "other atoms overlap"
    text = re.sub(r"[A-Za-z0-9]+/[^,;]*|\d[\d.]*", "#", text)
    return text[:90]


def main() -> None:
    output = Path(sys.argv[1])
    with open(HERE / "entries.csv") as file:
        features = {r["id"]: r["features"].split("; ") for r in csv.DictReader(file)}
    rows = collections.defaultdict(dict)
    for path in sorted(output.glob("*/result.json")):
        row = json.loads(path.read_text())
        rows[row["route"]][row["id"]] = row
    print("| Got as far as | " + " | ".join(ROUTES) + " |\n| --- |" + " ---: |" * len(ROUTES))
    for n, stage in enumerate(STAGES):
        reached = [sum(r["stage"] in STAGES[n:] for r in rows[route].values()) for route in ROUTES]
        print(f"| {stage} | " + " | ".join(map(str, reached)) + " |")

    count = collections.Counter(f for e in rows["core"] for f in features[e])
    print("\n| Feature | Entries | " + " | ".join(ROUTES) + " |")
    print("| --- | ---: |" + " ---: |" * len(ROUTES))
    for feature, n in count.most_common():
        passed = [
            sum(r["stage"] == "intact" for e, r in rows[route].items() if feature in features[e])
            for route in ROUTES
        ]
        print(f"| {feature} | {n} | " + " | ".join(map(str, passed)) + " |")

    for route in ROUTES:
        print(f"\n{route}: why not")
        reasons = collections.defaultdict(list)
        for e, r in rows[route].items():
            if r["stage"] != "intact":
                reasons[r["stage"], why(r)].append(e)
        for (stage, text), found in sorted(reasons.items(), key=lambda x: -len(x[1])):
            print(f"{len(found):4}  after {stage}: {text}  {' '.join(found[:5])}")

    kinds = [v for r in rows["core"].values() for v in r["notes"].get("ligands", {}).values()]
    typed = [v for v in kinds if isinstance(v, dict)]
    high = sum(max(v.values()) > 50 for v in typed)
    print(f"\nligands of core: {len(typed)} of {len(kinds)} typed, {high} with a penalty over 50")
    print(collections.Counter(v.split(":")[0] for v in kinds if isinstance(v, str)))
    best = sum("intact" in {rows[route][e]["stage"] for route in ROUTES} for e in rows["core"])
    print(f"entries that some route brings through: {best}")


if __name__ == "__main__":
    main()
