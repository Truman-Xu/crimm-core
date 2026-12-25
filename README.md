# crimm-core

Biomolecular structures as flat arrays, with their chemistry, for simulation and machine
learning.

```python
import crimm_core as cc

s = cc.read("6xu4.cif")  # every model, altloc and hydrogen in the file
s = s.assembly("1").conformer()  # one biological unit, one location per atom
top = s.topology()  # bonds from chemistry, not from a force field

top.bond_index  # (n, 2), ready for a graph network
top.angles, top.dihedrals  # (n, 3) and (n, 4)
top.breaks, top.missing  # chain breaks, absent heavy atoms
top.issues  # what had to be guessed or left out

s.xyz[0][s.mask(kind="protein", atom="CA")]
```

- **Any residue has topology.** Modified residues, chromophores, glycans, cyclic peptides,
  D-amino acids, DNA/RNA hybrids and ligands get their bonds from the wwPDB Chemical Component
  Dictionary, which is bundled.
- **Nothing is silent.** A guess or omission is an `Issue` with a code and a count.
- **Checked on the whole PDB** against an independent reader: see [docs/SURVEY.md](docs/SURVEY.md).

The design, and the proposed preparation and force-field layers, are in
[docs/DESIGN.md](docs/DESIGN.md).

## Not there yet

Building missing atoms and hydrogens, force-field parameters, and writing files. crimm does
these today.

## Development

Needs Python 3.11 or newer and Rust (the version in `rust-toolchain.toml`).

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin && maturin develop --release --extras test
pytest && cargo test --no-default-features
ruff check . && ruff format --check . && cargo clippy
```

`tools/build_ccd.py` rebuilds the bundled component dictionary.

GPL-3.0-or-later.
