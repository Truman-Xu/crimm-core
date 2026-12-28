"""Step 5 pilot. Run one of three preparations on a work entry, not the unseen set."""

import argparse
import dataclasses
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import entries
from crimm_core.adaptors import charmm
from fill_gaps import built_mask, candidates, fill
from to_charmm import Record, load, typed


def md(s, output, program, loops=None):
    """Dry CHARMM input, not a solvated simulation. Gaps are filled if there are loops for them;
    the others are capped."""
    record = Record(output / "report.json", s.info.id, "md")
    gaps = []
    if loops:
        s, gaps = fill(s, candidates(loops, s.info.id.lower()))
        print(*gaps, *s.issues, sep="\n")
        record.note(gaps=[dataclasses.asdict(g) | {"trust": g.trust} for g in gaps])
    system = typed(s, record, program)
    # observed heavy atoms stay near their place, built ones may move
    built = built_mask(system.structure, gaps)
    observed = (system.structure.atoms.element != "H") & ~built
    result = cc.minimize(system, hold=observed, strength=5.0, built=built)
    record.note(
        gradient=result.gradient,
        converged=result.converged,
        changes=[str(i) for i in result.issues],
    )
    if result.issues or not result.converged:
        raise ValueError(f"inspect before export: {result}")
    charmm.export(result.system, output)
    record.reach("exported")


def docking(s, output, ligand_chain):
    """Save a protein receptor and one observed ligand pose, not docking-engine charges."""
    ligand = s.mask(kind="ligand", chain=ligand_chain)
    if len(np.unique(s.atoms.residue[ligand])) != 1:
        raise ValueError("choose one ligand by label chain")
    bonds = s.topology().bond_index
    if np.any(ligand[bonds[:, 0]] != ligand[bonds[:, 1]]):
        raise ValueError("a covalent ligand needs a different protocol")
    protein = s.select(kind="protein")
    receptor = cc.prepare(protein.topology(), ph=7.4, breaks="cap").apply()
    cc.write_cif(receptor, output / "receptor.cif")
    cc.write_cif(s[ligand], output / "pose.cif")
    print(
        "Excluded from receptor:",
        [s.label(i) for i in np.flatnonzero(~np.isin(s.residue_kind, ["water", "protein"]))],
    )
    print(*receptor.issues)


def dataset(s, output):
    """Observed heavy atoms only. No modelled positions in the target array."""
    top = s.topology()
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
    )
    print(*top.issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("entry", choices=entries("work"))
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=("md", "docking", "dataset"))
    parser.add_argument("--cgenff")
    parser.add_argument("--ligand-chain")
    parser.add_argument("--loops", type=Path, help="output of build_loops.py, for md")
    args = parser.parse_args()
    structure = load(args.mirror, args.entry)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.task == "md":
        if not args.cgenff:
            parser.error("md requires --cgenff PROGRAM")
        md(structure, args.output, args.cgenff, args.loops)
    elif args.task == "docking":
        if not args.ligand_chain:
            parser.error("docking requires --ligand-chain ID")
        docking(structure, args.output, args.ligand_chain)
    else:
        dataset(structure, args.output)
