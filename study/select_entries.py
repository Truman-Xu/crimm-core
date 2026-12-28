"""Choose the entries of the pipeline study, by feature and before any result is known.

    python study/select_entries.py MIRROR CLUSTERS

MIRROR is a directory of mmCIF files (`ab/1abc.cif`, compressed or not) and CLUSTERS the
RCSB file `clusters-by-entity-30.txt`. No two entries chosen share a protein cluster, so the
unseen entries are not relatives of those the work is done on. Writes `study/entries.csv`.
"""

import argparse
import csv
import multiprocessing
import random
from pathlib import Path

import crimm_core as cc
import numpy as np

SEED = 20261228
SAMPLE = 9000  # entries examined
MOST_ATOMS = 25_000  # heavy atoms of assembly 1; larger ones are slow, not different
SPLITS = {"work": 200, "unseen": 100}

# Fewest entries wanted with each feature among the 200; the unseen set gets half as many.
WANTED = {
    "gap 1-4": 20,
    "gap 5-8": 20,
    "gap 9-12": 20,
    "gap 13-20": 18,
    "gap 21-40": 14,
    "gap over 40": 8,
    "no gap": 24,
    "gap in nucleic acid": 6,
    "dna": 12,
    "rna": 12,
    "glycan": 16,
    "modified residue": 16,
    "covalent ligand": 12,
    "ligand": 50,
    "metal site": 24,
    "assembly has copies": 24,
    "alternate locations": 24,
    "disulfide": 24,
    "unusual polymer": 6,
    "nmr": 8,
    "cryo-em": 14,
}
GAPS = ((4, "gap 1-4"), (8, "gap 5-8"), (12, "gap 9-12"), (20, "gap 13-20"), (40, "gap 21-40"))

# Buffers, cryoprotectants, precipitants and detergents. The study drops them by name.
ADDITIVES = frozenset(
    [
        "SO4",
        "GOL",
        "EDO",
        "PO4",
        "ACT",
        "PEG",
        "DMS",
        "MES",
        "PG4",
        "MPD",
        "TRS",
        "PGE",
        "CIT",
        "EPE",
        "1PE",
        "MLI",
        "FMT",
        "NO3",
        "BME",
        "IPA",
        "IMD",
        "P6G",
        "SCN",
        "TLA",
        "MLA",
        "ACY",
        "EOH",
        "CAC",
        "NH4",
        "PE4",
        "2PE",
        "12P",
        "BOG",
        "LDA",
        "OLC",
        "LMT",
        "UNX",
        "UNL",
        "FLC",
        "MRD",
        "BU3",
        "PDO",
        "DTT",
        "DTU",
        "MOH",
        "CO3",
        "BCT",
        "AZI",
        "SIN",
        "TAM",
        "BTB",
        "BEZ",
        "HEZ",
        "PG0",
        "PE8",
        "PEU",
        "15P",
        "OLA",
        "PLM",
        "MYR",
        "D10",
        "D12",
        "C8E",
        "SO3",
        "PO3",
        "OXL",
    ]
)
METALS = frozenset(
    [
        "Li",
        "Na",
        "K",
        "Rb",
        "Cs",
        "Mg",
        "Ca",
        "Sr",
        "Ba",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Cd",
        "Hg",
        "Pt",
        "Au",
        "Ag",
        "Pb",
        "Al",
        "Ga",
        "In",
        "Tl",
        "V",
        "Cr",
        "Mo",
        "W",
        "Y",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Ru",
        "Rh",
        "Pd",
        "Os",
        "Ir",
        "U",
    ]
)


def features(path: Path) -> dict | None:
    """What makes an entry easy or hard to prepare; None if it is outside the study."""
    s = cc.read(path)
    nmr = "NMR" in s.info.method
    found = {"alternate locations"} if s.has_altlocs else set()
    s = s.model(0)
    if s.assemblies:
        assembly = s.assemblies[0]
        if any(len(rotations) > 1 for _, rotations, _ in assembly.generators):
            found.add("assembly has copies")
        size = sum(s.mask(chain=c).sum() * len(r) for c, r, _ in assembly.generators)
        if size > 2 * MOST_ATOMS:  # with hydrogens at most
            return None
        s = s.assembly(assembly.id)
    s = s.conformer()
    s = s[~np.isin(s.atoms.element, ("H", "D"))]
    kind = s.residue_kind
    if len(s) > MOST_ATOMS or not np.isin(kind, ("protein", "dna", "rna", "hybrid")).any():
        return None
    top = s.topology()
    names, kinds = s.residues.name, set(kind.tolist())
    found |= {k for k in ("dna", "rna") if k in kinds}
    if kinds & {"hybrid", "pna", "polymer"} or "polypeptide(D)" in s.entities.polymer_type:
        found.add("unusual polymer")

    lost = top.breaks.unobserved
    in_protein = kind[top.breaks.before] == "protein"
    longest = int(lost[in_protein].max(initial=0))
    if longest:
        found.add(next((name for most, name in GAPS if longest <= most), "gap over 40"))
    elif "protein" in kinds and len(top.breaks) == 0:
        found.add("no gap")
    if lost[~in_protein].any():
        found.add("gap in nucleic acid")

    library = top.components
    entry = library.find(names)
    sugar = np.char.find(library.entries.type[entry], "saccharide") >= 0
    derived = library.entries.parent[entry] != ""
    polymer = s.residues.seq_id > 0
    if (polymer & derived & (kind == "protein")).any():
        found.add("modified residue")
    if (sugar & (np.isin(kind, ("glycan", "ligand")))).any():
        found.add("glycan")
    linked = top.bonds[top.bonds.kind == "link"]
    ends = s.atoms.residue[np.stack([linked.a, linked.b])]
    guest = (kind == "ligand") & ~sugar & ~np.isin(names, list(ADDITIVES))
    if (guest[ends].any(axis=0) & polymer[ends].any(axis=0)).any():
        found.add("covalent ligand")
    if (guest & (np.diff(s.atom_offsets) >= 8)).any():
        found.add("ligand")
    if np.isin(s.atoms.element[top.contacts], list(METALS)).any():
        found.add("metal site")
    if (top.bonds.kind == "disulfide").any():
        found.add("disulfide")
    if nmr:
        found.add("nmr")
    if s.info.method == "ELECTRON MICROSCOPY":
        found.add("cryo-em")
    return {
        "atoms": len(s),
        "longest_gap": longest,
        "gaps": int(((lost > 0) & in_protein).sum()),
        "features": found,
        "entities": s.entities.id[np.unique(s.chains.entity)].tolist(),
    }


def examine(path: Path) -> dict | None:
    try:
        found = features(path)
    except cc.CrimmError as error:  # e.g. an entry without atoms
        print(f"{path.name}: {error}")
        return None
    return found and {"id": path.name[:4].lower(), **found}


def choose(entries: list[dict], cluster_of: dict[str, int]) -> list[dict]:
    """Fill the rarest features first, taking entries at random and no cluster twice."""
    random.Random(SEED).shuffle(entries)
    used, chosen = set(), []
    clusters = {
        e["id"]: {cluster_of.get(f"{e['id'].upper()}_{i}") for i in e["entities"]} - {None}
        for e in entries
    }
    have = {split: dict.fromkeys(WANTED, 0) for split in SPLITS}
    size = dict.fromkeys(SPLITS, 0)

    def take(entry: dict, split: str) -> None:
        used.update(clusters[entry["id"]])
        size[split] += 1
        for name in entry["features"]:
            have[split][name] += 1
        chosen.append(entry | {"split": split})

    def free(entry: dict) -> bool:
        return not (clusters[entry["id"]] & used) and all(c["id"] != entry["id"] for c in chosen)

    frequency = {name: sum(name in e["features"] for e in entries) for name in WANTED}
    for name in sorted(WANTED, key=frequency.get):
        for split, total in SPLITS.items():
            quota = WANTED[name] * total // SPLITS["work"]
            for entry in entries:
                if have[split][name] >= quota or size[split] >= total:
                    break
                if name in entry["features"] and free(entry):
                    take(entry, split)
    for split, total in SPLITS.items():  # the rest as they come, so common cases stay common
        for entry in entries:
            if size[split] >= total:
                break
            if free(entry):
                take(entry, split)
    for name in WANTED:
        print(f"{name:22}{frequency[name]:6}{have['work'][name]:6}{have['unseen'][name]:6}")
    return sorted(chosen, key=lambda e: (e["split"] != "work", e["id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(args.mirror.glob("??/*.cif*"))
    paths = random.Random(SEED).sample(paths, min(SAMPLE, len(paths)))
    with multiprocessing.Pool(args.jobs) as pool:
        entries = [e for e in pool.imap(examine, paths, 8) if e]
    print(f"{len(entries)} of {len(paths)} entries are within the study")
    cluster_of = {
        name: row
        for row, line in enumerate(args.clusters.read_text().splitlines())
        for name in line.split()
    }
    with open(Path(__file__).with_name("entries.csv"), "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "split", "atoms", "gaps", "longest_gap", "features"])
        for e in choose(entries, cluster_of):
            row = [e[k] for k in ("id", "split", "atoms", "gaps", "longest_gap")]
            writer.writerow([*row, "; ".join(n for n in WANTED if n in e["features"])])


if __name__ == "__main__":
    main()
