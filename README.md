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

## Prepare it for simulation

```python
plan = cc.prepare(top, ph=7.0)  # decides; changes nothing
plan.decisions  # protonation, chain ends, rebuilt atoms, each with a reason
ready = plan.apply()  # every atom in place

system = cc.ForceField.charmm36().assign(ready)  # types, charges, parameters
system.undefined  # residues the force field does not know

from crimm_core.adaptors import charmm
from crimm_core.adaptors.openmm import to_openmm

charmm.export(system, "run")  # PSF, CRD, RTF, PRM and a script that loads them
topology, omm_system, positions = to_openmm(system)
```

`crimm_core.adaptors.torch.to_torch` turns a topology or system into a graph of tensors, and
`cc.write_cif` saves it.

**Start with the notebook**: [examples/tour.ipynb](examples/tour.ipynb) goes through all of this
with 3D views. It needs `pip install py3Dmol openmm jupyterlab`.

`select_pocket(ligand="E")` uses adaptive enclosure. `select_pocket(center=(x, y, z))` uses
rolling probes with a bottleneck check. Override either with `method="multi"`, `"adaptive"`
or `"probe"`. `define_cavity=False` keeps direct-distance selection. The former `"single"`
method was removed; omit `method` to use the new defaults.

[Compare cavity methods and load fpocket models](examples/fpocket.ipynb). The external
[fpocket](https://github.com/Discngine/fpocket) executable is optional; only `predict` requires it.

[Detect a cavity and highlight pocket atoms](examples/cavity.ipynb) with `view(prep, highlight_pocket=True)`.

[Compare ligand and coordinate pockets](examples/pockets.ipynb) and inspect method-specific checks.

[Try the preparation pipelines](examples/pipelines.ipynb) for capped MD segments, observed-only
ML data, template reconstruction and zinc retention during redocking preparation. Run from a
checkout. Only the zinc example needs a PDB mirror or network access.

The design and its known limits are in [docs/DESIGN.md](docs/DESIGN.md), and the rules for working on
the package in [AGENTS.md](AGENTS.md).

## Not there yet

Solvation, building of long missing loops, and parameters for arbitrary ligands.

## Development

Needs Python 3.11 or newer and Rust (the version in `rust-toolchain.toml`).

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin && maturin develop --release --extras test
pytest && cargo test --no-default-features
ruff check . && ruff format --check . && cargo clippy
```

`tools/build_ccd.py` rebuilds the bundled component dictionary, `tools/build_charmm36.py` the
bundled force field, and `tools/audit_system.py` checks preparation on a mirror of the PDB. The
CHARMM36 files are those of the [MacKerell lab](https://mackerell.umaryland.edu).

GPL-3.0-or-later.
