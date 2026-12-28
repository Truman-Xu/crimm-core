"""Step 5 pilot. Run one of three preparations on a work entry, not the unseen set."""

import argparse
from pathlib import Path

import crimm_core as cc
import numpy as np
from common import entries
from crimm_core.adaptors import charmm
from to_charmm import Record, load, typed


def md(s, output, program):
    """Dry CHARMM input, not a solvated simulation. Breaks are capped, not filled."""
    record = Record(output / "report.json", s.info.id, "md")
    system = typed(s, record, program)
    heavy = system.structure.atoms.element != "H"
    result = cc.minimize(system, hold=heavy, strength=5.0)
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
    args = parser.parse_args()
    structure = load(args.mirror, args.entry)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.task == "md":
        if not args.cgenff:
            parser.error("md requires --cgenff PROGRAM")
        md(structure, args.output, args.cgenff)
    elif args.task == "docking":
        if not args.ligand_chain:
            parser.error("docking requires --ligand-chain ID")
        docking(structure, args.output, args.ligand_chain)
    else:
        dataset(structure, args.output)
