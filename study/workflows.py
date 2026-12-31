"""Step 5: the three workflows, written with `crimm_core.procedures`.

    python study/workflows.py MIRROR 6k3a OUTPUT md --cgenff PROGRAM --templates LOOPS --models DIR
    python study/workflows.py MIRROR 6k3a OUTPUT md ... --allow missing-loop=cap
    python study/workflows.py MIRROR 6k3a OUTPUT md ... --profile loops

LOOPS is the output of `build_loops.py`; only the names of the homologs and AlphaFold models it
found are used. DIR has those models. If something needs a decision, only `review.json` is
written and the exit code is 3.
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from common import entries
from crimm_core.adaptors.cgenff import CGenFF
from crimm_core.procedures import (
    NeedsDecision,
    add_missing_atoms,
    apply_force_field,
    build_missing_loops,
    choose_ligand,
    create_system,
    export_dataset,
    export_for_charmm,
    export_for_docking,
    relax_structure,
    select_receptor,
)
from crimm_core.review import PROFILES, TASKS, parse_allow


def md(source, output, allow, templates=(), cgenff=None):
    prep = create_system(source, "md", decisions=allow)
    prep = build_missing_loops(prep, templates)
    prep = add_missing_atoms(prep)
    prep = apply_force_field(prep, ligand_parameters=CGenFF(cgenff) if cgenff else None)
    if not prep.review.open:
        prep = relax_structure(prep)
    if prep.review.open:
        prep.review.save(output / "review.json", id=prep.structure.info.id, steps=prep.steps)
    else:
        export_for_charmm(prep, output)
    return prep


def docking(source, output, allow, templates=(), ligand_chain=None):
    prep = create_system(source, "docking", decisions=allow)
    # Reproduce the direct-distance baseline in the step 5 table.
    prep = choose_ligand(prep, ligand_chain, define_cavity=False)
    prep = build_missing_loops(prep, templates)
    prep = select_receptor(prep)
    prep = add_missing_atoms(prep)
    with contextlib.suppress(NeedsDecision):  # review.json says what
        export_for_docking(prep, output)
    return prep


def dataset(source, output, allow):
    prep = create_system(source, "dataset", decisions=allow)
    export_dataset(prep, output)
    return prep


def templates_for(mirror: Path, loops: Path | None, models: Path | None, entry: str) -> list[Path]:
    """Files of the homologs and then the models that crimm found for the gaps of an entry."""
    if loops is None:
        return []
    names = {"homology": {}, "alphafold": {}}
    for path in sorted(loops.glob(f"{entry}_*_gap.json")):
        for row in json.loads(path.read_text()):
            name = row.get("source", {}).get("template")
            if name and row["method"] in names:
                names[row["method"]][name.rsplit(".", 1)[0].lower()] = 0
    homologs = [mirror / n[1:3] / f"{n}.cif" for n in names["homology"]]
    predicted = [models / f"{n.upper()}.cif" for n in names["alphafold"]] if models else []
    return [p for p in homologs + predicted if p.exists()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("entry", choices=entries("work"), metavar="entry")
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--cgenff")
    parser.add_argument("--ligand-chain")
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--allow", nargs="*", default=[], help="kind=procedure, chosen beforehand")
    parser.add_argument("--profile", choices=PROFILES, default="")
    args = parser.parse_args()
    if args.task == "docking" and not args.ligand_chain:
        parser.error("docking requires --ligand-chain ID")
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.mirror / args.entry[1:3] / f"{args.entry}.cif"
    allow = parse_allow(args.allow, args.profile)
    given = templates_for(args.mirror, args.templates, args.models, args.entry)
    if args.task == "md":
        prep = md(source, args.output, allow, given, args.cgenff)
    elif args.task == "docking":
        prep = docking(source, args.output, allow, given, args.ligand_chain)
    else:
        prep = dataset(source, args.output, allow)
    print(prep.review)
    return 3 if prep.review.open else 0


if __name__ == "__main__":
    sys.exit(main())
