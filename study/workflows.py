"""Step 5: prepare a structure for MD, for docking or for a dataset, and stop if it is not fit.

    python study/workflows.py MIRROR 6k3a OUTPUT md --cgenff PROGRAM --loops DIR
    python study/workflows.py MIRROR 6k3a OUTPUT md ... --allow missing-loop=cap
    python study/workflows.py MIRROR 6k3a OUTPUT md ... --profile loops

`review.json` lists what was found and what was chosen. If something needs a decision, no input
for the task is written and the exit code is 3. The rules are in `review.py`.
"""

import argparse
import sys
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import entries
from crimm_core._native import neighbors
from crimm_core.adaptors import charmm
from fill_gaps import LONGEST_GUESS, built_mask, candidates, fill
from review import PROFILES, TASKS, NeedsDecision, Review, parse_allow
from to_charmm import Record, load, typed

SURE_GUESS = 2  # residues; 1 of 22 hidden arcs this short was over 2 A off, of 3 or 4: 10 of 21
LOOP_NEAR = 12.0  # Angstrom from the site to the residues beside a gap
CONTACT = 6.0  # Angstrom from the site to a partner or a side chain
STEP = 3.8  # Angstrom that one residue can span
OVERLAP = 1.6  # Angstrom between heavy atoms that are not bonded
POOR, FAIR = 50.0, 10.0  # CGenFF penalties
POLYMER = ("protein", "dna", "rna", "hybrid", "pna", "polymer")


# ------------------------------------------------------------------------------ the tasks


def md(s, output, review, program, loops=None):
    """Dry CHARMM input, not a solvated simulation."""
    told(review, s.issues)
    s, gaps, removed = filled(s, review, loops)
    missing(review, s, removed)
    told(review, s.topology().issues)
    record = Record(output / "report.json", s.info.id, "md")
    kinds = dict(zip(map(s.label, range(len(s.residues))), s.residue_kind.tolist(), strict=True))
    try:
        system = typed(s, record, program)
    except cc.StructureError as error:
        review.add("no-parameters", "system", str(error)[:300])
        review.require_clear()
    parameters(review, record.data["notes"], kinds)
    prepared(review, cc.prepare(s.topology(), termini="cap"))
    # clashes are judged after relaxing; the others are reported by name
    told(review, system.issues, skip=("clash", "residue-dropped", "residue-incomplete"))
    review.require_clear()  # before the slow part

    # observed heavy atoms stay near their place, built ones may move
    built = built_mask(system.structure, gaps)
    observed = (system.structure.atoms.element != "H") & ~built
    result = cc.minimize(system, hold=observed, strength=5.0, built=built)
    told(review, result.issues)
    if not result.converged:
        review.add("not-converged", "system", f"gradient {result.gradient:.2f} kcal/mol/A")
    for r, other, distance in clashes(result.system.topology):
        where = result.structure.label(r)
        review.add("clash", where, f"{distance:.2f} A from {result.structure.label(other)}")
    review.require_clear()
    record.note(gradient=result.gradient, atoms=len(result.structure))
    charmm.export(result.system, output)
    record.reach("exported")


def docking(s, output, review, ligand_chain, loops=None):
    """A protein receptor and one observed ligand pose, not docking-engine charges."""
    told(review, s.issues)
    ligand = s.mask(kind="ligand", chain=ligand_chain)
    if len(np.unique(s.atoms.residue[ligand])) != 1:
        raise ValueError("choose one ligand by label chain")
    top = s.topology()
    if np.any(ligand[top.bond_index[:, 0]] != ligand[top.bond_index[:, 1]]):
        raise ValueError("a covalent ligand needs a different protocol")
    site, pose = s.xyz[0][ligand], s[ligand]
    s, _, removed = filled(s, review, loops, site)
    missing(review, s, removed, site)
    top = s.topology()
    told(review, top.issues)

    # what else is there
    keep = s.residue_kind == "protein"
    mine = np.unique(s.atoms.residue[s.mask(kind="ligand", chain=ligand_chain)])
    for r in np.flatnonzero(~keep & (s.residue_kind != "water")).tolist():
        if r in mine:
            continue
        away = distance(s, r, site)
        found = review.add("partner-in-site", s.label(r), f"{away:.1f} A away", away <= CONTACT)
        keep[r] = found.chosen == "keep"
    plan = cc.prepare(s[keep[s.atoms.residue]].topology(), ph=7.4, breaks="cap")
    prepared(review, plan, site)
    receptor = plan.apply()
    new = [i for i in receptor.issues if i not in plan.topology.issues]
    told(review, new, skip=("clash", "residue-dropped"))  # reported with their place
    for r, other, apart in clashes(receptor):
        t = receptor.structure
        near = distance(t, r, site) <= CONTACT
        review.add("clash", t.label(r), f"{apart:.2f} A from {t.label(other)}", near)
    review.require_clear()
    cc.write_cif(receptor, output / "receptor.cif")
    cc.write_cif(pose, output / "pose.cif")


def dataset(s, output, review):
    """Observed heavy atoms only, with a list of what was not observed."""
    told(review, s.issues)
    top = s.topology()
    told(review, top.issues)
    missing(review, s)
    for r, other, apart in clashes(top):
        review.add("clash", s.label(r), f"{apart:.2f} A from {s.label(other)}")
    ends = [(c, a, b) for c, a, b, _ in unobserved_ends(s)]
    gaps = [(c, a, b) for c, a, b, *_ in open_gaps(s)]
    review.require_clear()
    np.savez_compressed(
        output / "observed.npz",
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
        # chain, first and last seq_id of residues without coordinates
        missing_chain=np.array([x[0] for x in gaps + ends], dtype=str),
        missing_range=np.array([x[1:] for x in gaps + ends], dtype=np.int64).reshape(-1, 2),
    )


# ---------------------------------------------------------------------------- the findings


def told(review, issues, skip=()):
    """Issues of the library, which do not say where; for docking they count as near."""
    for issue in dict.fromkeys(issues):
        if issue.code not in skip:
            review.add(issue.code, "structure", f"{issue.message} ({issue.count})")


def filled(s, review, loops, site=None):
    """Fill gaps, all or those that matter for the site, and judge what was put in."""
    if not loops:
        return s, [], []
    longest = 10_000 if review.choice("missing-loop") == "arc" else LONGEST_GUESS

    def wanted(loop):
        near, reach, _ = to_gap(s, loop["chain"], loop["start"], loop["end"], site)
        return near or reach

    offers = candidates(loops, s.info.id.lower())
    s, gaps = fill(s, offers, longest, None if site is None else wanted)
    removed = []
    for gap in gaps:
        if not gap.source:
            continue
        n = gap.end - gap.start + 1
        if gap.guess:
            kind = "short-guess" if n <= SURE_GUESS else "guessed-loop"
        else:
            kind = {"good": "built-loop"}.get(gap.trust, "doubtful-loop")
        near = to_gap(s, gap.chain, gap.start, gap.end, site)[0]
        fit = "" if gap.fit is None else f", template within {gap.fit:.2f} A around the gap"
        where = f"{gap.chain} {gap.start}-{gap.end}"
        if kind == "guessed-loop" and n > LONGEST_GUESS:
            review.allow.setdefault(f"{kind}@{where}", "accept")  # it was asked for
        found = review.add(kind, where, f"{n} residues, {gap.source}{fit}", near)
        if found.chosen == "cap":
            removed.append((gap.chain, gap.start, gap.end))
            s = s[~s.mask(chain=gap.chain, seq_id=range(gap.start, gap.end + 1))]
    kept = [g for g in gaps if (g.chain, g.start, g.end) not in removed]
    return s, kept, removed


def missing(review, s, removed=(), site=None):
    """Residues of the sequence without coordinates, inside chains and at their ends."""
    for chain, start, end, near, reach, away in open_gaps(s, site):
        if (chain, start, end) in removed:
            continue  # decided as the loop that was there
        n = end - start + 1
        detail = f"{n} residue{'s' * (n > 1)} not observed"
        if site is not None:
            detail += f", {away:.0f} A from the ligand" + (", could reach it" if reach else "")
        found = review.add("missing-loop", f"{chain} {start}-{end}", detail, near)
        if found.chosen == "arc":  # it was tried, and is still a gap
            review.findings[-1] = type(found)(
                *(found.kind, found.where, detail + "; no arc fits", found.level, ("cap",))
            )
    for chain, start, end, beside in unobserved_ends(s):
        near = site is None or distance(s, beside, site) <= LOOP_NEAR
        where = f"{chain} {start}-{end}"
        review.add("missing-end", where, f"{end - start + 1} residues not observed", near)


def parameters(review, notes, kinds):
    for label in notes["left_out"]:
        if kinds.get(label) in POLYMER:
            review.add("polymer-left-out", label, "a residue of a chain without parameters")
        else:
            name = label.split("/")[-1].split()[0]
            said = notes["ligands"].items()
            why = [v for k, v in said if name.startswith(k) and isinstance(v, str)]
            review.add("partner-left-out", label, why[0] if why else "no parameters")
    for name, penalty in notes["ligands"].items():
        if isinstance(penalty, dict) and max(penalty.values()) >= FAIR:
            kind = "poor-parameters" if max(penalty.values()) >= POOR else "fair-parameters"
            text = f"CGenFF penalties {penalty['parameters']:.0f} and {penalty['charges']:.0f}"
            review.add(kind, name, text)


def prepared(review, plan, site=None):
    """Residues that preparation completes or drops."""
    s, table = plan.topology.structure, plan.decisions
    rows = table.kind == "rebuild"
    for r, label, choice, reason in zip(
        table.residue[rows].tolist(),
        table.label[rows].tolist(),
        table.choice[rows].tolist(),
        table.reason[rows].tolist(),
        strict=True,
    ):
        near = site is None or distance(s, r, site) <= CONTACT
        kind = "residue-dropped" if choice == "drop" else "rebuilt-side-chain"
        review.add(kind, label, reason, near)


# ----------------------------------------------------------------------------- measuring


def distance(s, residue, site) -> float:
    x = s.xyz[0][s.atom_offsets[residue] : s.atom_offsets[residue + 1]]
    return float(np.sqrt(((x[:, None] - site[None]) ** 2).sum(-1)).min())


def to_gap(s, chain, start, end, site) -> tuple[bool, bool, float]:
    """Whether a gap is near the site, whether it could reach it if stretched, and how far the
    residues beside it are."""
    if site is None:
        return True, True, 0.0
    beside = [s.xyz[0][s.mask(chain=chain, seq_id=n, atom="CA")] for n in (start - 1, end + 1)]
    if not all(len(x) for x in beside):
        return True, True, 0.0  # not known, so counted as near
    a, b = (np.linalg.norm(site - x[0], axis=1) for x in beside)
    away = float(min(a.min(), b.min()))
    reach = float((a + b).min()) <= STEP * (end - start + 2)
    return away <= LOOP_NEAR, reach, away


def open_gaps(s, site=None):
    """Chain, first and last number, and `to_gap`, for gaps in any polymer."""
    breaks = s.topology().breaks
    for before, n in zip(breaks.before.tolist(), breaks.unobserved.tolist(), strict=True):
        if n > 0:
            chain = str(s.chains.id[s.residues.chain[before]])
            start = int(s.residues.seq_id[before]) + 1
            yield chain, start, start + n - 1, *to_gap(s, chain, start, start + n - 1, site)


def unobserved_ends(s):
    """Chain, first and last number, and the row of the residue beside it."""
    last = {}
    listed = s.sequences
    for entity, number in zip(listed.entity.tolist(), listed.seq_id.tolist(), strict=True):
        last[entity] = max(number, last.get(entity, 0))
    for c in range(len(s.chains.id)):
        rows = np.flatnonzero((s.residues.chain == c) & (s.residues.seq_id > 0))
        entity = int(s.chains.entity[c])
        if len(rows) == 0 or entity not in last:
            continue
        numbers, chain = s.residues.seq_id[rows], str(s.chains.id[c])
        low, high = int(numbers.argmin()), int(numbers.argmax())
        if numbers[low] > 1:
            yield chain, 1, int(numbers[low]) - 1, int(rows[low])
        if numbers[high] < last[entity]:
            yield chain, int(numbers[high]) + 1, last[entity], int(rows[high])


def clashes(top):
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


# ---------------------------------------------------------------------------- the command


def run(task, s, output, allow, *, cgenff=None, loops=None, ligand_chain=None) -> Review:
    """Prepare one structure. `review.json` is written whatever happens."""
    review, facts = Review(task, allow), {"id": s.info.id}
    try:
        if task == "md":
            md(s, output, review, cgenff, loops)
        elif task == "docking":
            docking(s, output, review, ligand_chain, loops)
        else:
            dataset(s, output, review)
    except NeedsDecision:
        pass
    except Exception as error:
        facts["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        raise
    finally:
        review.save(output / "review.json", **facts)
    return review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("entry", choices=entries("work"), metavar="entry")
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--cgenff")
    parser.add_argument("--ligand-chain")
    parser.add_argument("--loops", type=Path, help="output of build_loops.py")
    parser.add_argument("--allow", nargs="*", default=[], help="kind=procedure, chosen beforehand")
    parser.add_argument("--profile", choices=PROFILES, default="")
    args = parser.parse_args()
    if args.task == "md" and not args.cgenff:
        parser.error("md requires --cgenff PROGRAM")
    if args.task == "docking" and not args.ligand_chain:
        parser.error("docking requires --ligand-chain ID")
    args.output.mkdir(parents=True, exist_ok=False)
    review = run(
        args.task,
        load(args.mirror, args.entry),
        args.output,
        parse_allow(args.allow, args.profile),
        cgenff=args.cgenff,
        loops=args.loops,
        ligand_chain=args.ligand_chain,
    )
    print(review)
    if review.open:
        print(f"\nstopped: {len(review.open)} open; no input was written")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
