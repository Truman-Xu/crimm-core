"""Build the loops of `loops.csv` with crimm's loop builders.

    python study/build_loops.py MIRROR CLUSTERS OUTPUT [--jobs 6]

Methods, each on the structure without the loop:

- `homology`: crimm's default, other entries with at least 95% identity;
- `relatives`: the same from 30% identity, without proteins of the same 95% cluster. This is
  what a user with a new structure can hope for;
- `backbone`: a prototype, not in crimm. The same relatives, but where the residues differ, which
  makes crimm refuse the template, the backbone is taken and the side chains are left out;
- `alphafold`: the AlphaFold database. Its models were trained on the PDB, these entries included;
- `arc`: crimm's last resort, a circular arc without side chains.

CLUSTERS is RCSB's `clusters-by-entity-95.txt`. Templates come from the mirror, or from RCSB if
the mirror lacks them. OUTPUT gets a JSON file for each chain, and what is there is not built
again. Needs crimm and the network.
"""

import argparse
import collections
import io
import itertools
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import crimm_core as cc
import requests
from common import BACKBONE, load, loop_mask, loops
from crimm import Fetchers
from crimm.Modeller import LoopBuilder
from crimm_core.adaptors.crimm import chain_names, to_crimm

TEMPLATES = 10  # crimm's default number of hits
REMOTE = {"identity": 0.3, "hits": 1000, "batch": 200}
CRASHES = (ZeroDivisionError, KeyError, RecursionError, AttributeError, TypeError)
METHODS = ("homology", "relatives", "backbone", "alphafold", "arc")

mirror: Path
same_protein: dict[str, int]


def fetch(pdb_id, local_entry=None, **options):
    """crimm's `fetch_rcsb`, from the mirror where possible."""
    path = mirror / pdb_id[1:3].lower() / f"{pdb_id.lower()}.cif"
    if not path.exists():
        return retry(Fetchers.fetch_rcsb, pdb_id, **options)
    parser = Fetchers.MMCIFParser(
        first_model_only=True,
        use_bio_assembly=False,
        include_hydrogens=False,
        include_solvent=False,
    )
    return parser.get_structure(str(path)).models[0]


def retry(call, *args, **options):
    """Services refuse a request now and then; that says nothing about a loop builder."""
    for wait in (2, 10, 30):
        try:
            return call(*args, **options)
        except (requests.RequestException, json.JSONDecodeError, ConnectionError):
            time.sleep(wait)
    return call(*args, **options)


def entity_of(instances: list[str]) -> dict[str, str]:
    """The polymer entity ("1ABC_1") of each chain ("1ABC.A")."""
    query = "query($ids:[String!]!){polymer_entity_instances(instance_ids:$ids)"
    query += "{rcsb_id polymer_entity{rcsb_id}}}"
    answer = requests.post(
        "https://data.rcsb.org/graphql",
        json={"query": query, "variables": {"ids": instances}},
        timeout=60,
    ).json()
    found = answer["data"]["polymer_entity_instances"] or []
    return {i["rcsb_id"]: i["polymer_entity"]["rcsb_id"] for i in found}


def homology(builder, entry, chain):
    retry(
        builder.build_from_homology,
        max_num_match=TEMPLATES,
        identity_score_cutoff=0.95,
        include_terminal=False,
    )


def relatives(builder, entry, chain, allow_mismatch=False):
    hits = retry(builder.query_seq_match, REMOTE["hits"], REMOTE["identity"])
    names = [f"{e}.{c}" for found in hits.values() for e, cs in found.items() for c in cs]
    own = same_protein.get(f"{entry.upper()}_{chain.entity_id}")
    others = []
    for batch in itertools.batched(names, REMOTE["batch"]):  # most hits may be the protein itself
        entity = retry(entity_of, list(batch))
        others += [n for n in batch if n in entity and same_protein.get(entity[n]) != own]
        if len(others) >= TEMPLATES:
            break
    templates = collections.defaultdict(list)
    for name in others[:TEMPLATES]:
        pdb_id, _, chain_id = name.partition(".")
        templates[pdb_id].append(chain_id)
    if not templates:
        raise LookupError("no relative in the PDB")
    builder.build_from_pdbids(
        dict(templates), include_terminal=False, allow_mismatch=allow_mismatch
    )


def backbone(builder, entry, chain):
    relatives(builder, entry, chain, allow_mismatch=True)


def alphafold(builder, entry, chain):
    retry(builder.build_from_alphafold)


class Tolerant(LoopBuilder.ChainLoopBuilder):
    """crimm's builder, but a template that makes it crash is skipped, and the AlphaFold model
    is read by crimm-core."""

    def _collect_repairables(self, *args, **options):
        try:
            return super()._collect_repairables(*args, **options)
        except CRASHES:
            return {}, {}

    def set_template_chain(self, template_chain):
        try:
            super().set_template_chain(template_chain)
        except CRASHES:
            self.translated_ids = {}

    def build_from_alphafold(self):
        accession = Fetchers.uniprot_id_query(self.pdbid, self.model_chain.entity_id)
        text = Fetchers._get_alphafold_fh(accession, None).read()
        model = cc.read(io.BytesIO(text.encode() if isinstance(text, str) else text))
        template = to_crimm(model.topology()).models[0].child_list[0]
        self.build_from_template(template, bfactor_label="pLDDT")


def from_template(method, entry: str, chain, wanted: list[dict]) -> list[dict]:
    """What crimm builds. If it crashes, what it would build without the crash, with the error
    as `crash`."""
    try:
        return build_with(LoopBuilder.ChainLoopBuilder, method, entry, chain, wanted)
    except CRASHES as error:
        crash = f"{type(error).__name__}: {str(error)[:200]}"
    try:
        found = build_with(Tolerant, method, entry, chain, wanted)
    except CRASHES:
        found = [{"residues": [], "source": {}} for _ in wanted]
    return [one | {"crash": crash} for one in found]


def build_with(kind, method, entry: str, chain, wanted: list[dict]) -> list[dict]:
    builder = kind(chain, pdbid=entry.upper())
    method(builder, entry, chain)
    built = builder.get_chain(return_incomplete_chain=True)
    names = dict(chain.reported_res)
    out = []
    for loop in wanted:
        gap = (loop["start"], loop["end"])
        source = next((r for r in builder.build_report if r["gap"] == gap), {})
        residues = plain(built[n] for n in range(gap[0], gap[1] + 1) if n in built)
        if method is backbone:
            residues = [
                {
                    "number": r["number"],
                    "name": names[r["number"]],
                    "atoms": {n: x for n, x in r["atoms"].items() if n in BACKBONE},
                }
                for r in residues
            ]
        out.append({"residues": residues, "source": source})
    return out


def arc(chain, loop: dict) -> dict:
    gap = next(
        g
        for g in LoopBuilder.report_loops(chain)
        if g["loop_res_ids"][0] == loop["start"] and g["loop_res_ids"][-1] == loop["end"]
    )
    ends = (gap["anchor_id"], gap["target_id"])
    walls = LoopBuilder._chain_heavy_coords(
        r for c in chain.parent for r in c if not (c is chain and r.id in ends)
    )
    return {"residues": plain(LoopBuilder.ArcLoopBuilder(gap, walls).build()), "source": {}}


def plain(residues) -> list[dict]:
    return [
        {
            "number": r.id[1],
            "name": "HIS" if r.resname in ("HSD", "HSE", "HSP") else r.resname,
            "atoms": {a.name: [float(x) for x in a.coord] for a in r.get_atoms()},
        }
        for r in residues
    ]


def attempt(call, *args):
    """The result with the warnings given, or the error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.time()
        try:
            result = call(*args)
        except Exception as error:
            result = f"{type(error).__name__}: {str(error)[:300]}"
    told = sorted({str(w.message)[:300] for w in caught if "/crimm/" in w.filename})
    return result, told[:8], round(time.time() - start, 1)


def build(task) -> str:
    """Every method on loops of one chain that can be missing at the same time."""
    output, wanted = task
    if output.exists():
        return ""
    entry, chain_id = wanted[0]["id"], wanted[0]["chain"]
    s = load(mirror, entry)
    if wanted[0]["kind"] == "hidden":
        s = s[~loop_mask(s, wanted[0])]
    model = to_crimm(s.topology()).models[0]
    chain = model[chain_names(s)[chain_id]]
    out = []
    for method in METHODS:
        if method == "arc":
            results = [attempt(arc, chain, loop) for loop in wanted]
        else:
            found, told, seconds = attempt(from_template, globals()[method], entry, chain, wanted)
            split = found if isinstance(found, list) else [found] * len(wanted)
            results = [(one, told, seconds) for one in split]
        for loop, (found, told, seconds) in zip(wanted, results, strict=True):
            row = {"loop": loop, "method": method, "warnings": told, "seconds": seconds}
            out.append(row | (found if isinstance(found, dict) else {"error": found}))
    output.write_text(json.dumps(out))
    return entry


def start(mirror_path: Path, clusters: Path) -> None:
    global mirror, same_protein
    mirror = mirror_path
    same_protein = {
        name: row
        for row, line in enumerate(clusters.read_text().splitlines())
        for name in line.split()
    }
    LoopBuilder.fetch_rcsb = fetch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="entries")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = [x for x in loops() if not args.only or x["id"] in args.only]
    groups = itertools.groupby(chosen, key=lambda x: (x["id"], x["chain"], x["kind"]))
    tasks = [(args.output / f"{i}_{c}_{k}.json", list(group)) for (i, c, k), group in groups]
    with multiprocessing.Pool(args.jobs, start, (args.mirror, args.clusters)) as pool:
        for n, entry in enumerate(pool.imap_unordered(build, tasks), start=1):
            if entry:
                print(f"{n}/{len(tasks)} {entry}", flush=True)


if __name__ == "__main__":
    main()
