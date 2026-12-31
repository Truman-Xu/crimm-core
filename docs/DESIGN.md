# Design

crimm-core turns any PDB entry into arrays plus a chemical graph, and leaves force fields to
adaptors. The evidence behind each decision is in [SURVEY.md](SURVEY.md).

| Layer | Module | Question it answers |
| --- | --- | --- |
| 1. Files and chemistry | `cif` (Rust), `components` | What does the file say, and what is each residue? |
| 2. Structure | `mmcif`, `structure`, `conformers` | Which atoms, where, in what hierarchy? |
| 3. Topology | `topology` | What is bonded, what is missing, where is it broken? |
| 4. Preparation | `prepare` | Which protonation, termini, rebuilt atoms? |
| 5. Force field | `forcefield` | Which atom types, charges, parameters? |
| 6. Loop modelling | `loops` | Is there a template, or is this a guess? |
| 7. Adaptors | `adaptors.charmm`, `.crimm`, `.openmm`, `.torch` | How does another program want it? |
| 8. Procedures | `procedures` | What did we choose, and can we export? |

`review` stores findings and task-specific decisions without depending on the structural layers.
`fetch` returns the deposited structure, like `read`. `build_missing_loops` and
`add_missing_atoms` preserve the input type; standalone use selects the first model and one
conformer without expanding the assembly. Use `create_system` before repairs to retain the
full decision record. Only a `Preparation` can enter `apply_force_field` or `relax_structure`.

`select_pocket` looks for local voids around the reference. `radius` is the distance
from its nearest sample, not a limit on cavity growth. `define_cavity=False` measures from the
point or ligand directly. `detect_cavity` ignores water and hydrogens, tests enclosure on a
0.75 Å grid and limits the search to 8 Å from the seeds. Large, exposed or narrow sites may be
truncated or missed. Coordinates in `prep.cavity` are fixed at selection; export saves them in
`cavity.npy`. If none are found, the atom mask is empty and local docking stops. Distance-based
preparation checks still use the original reference in that case.

`select_pocket(method=...)` accepts `multi` (one start per seed),
`adaptive` (multi with relaxed wall counts near the seeds), and `probe` (small-probe centers
not covered by a large rolling probe). The probe radii are 0.9 and 4 Å; this is geometric
accessibility, not an exterior-solvent connectivity test. The `radius` argument always controls
the subsequent atom shell, not the probe radii. See the comparison in `study/README.md`.

Ligand selection defaults to `adaptive`, even for one ligand atom. A coordinate defaults to
`probe`. For `detect_cavity` alone, one point means probe and multiple points mean adaptive.

Probe growth first keeps face-connected voids reached from seeds. To test for a bottleneck,
remove one boundary layer: a core voxel must have all six face neighbors inside the void.
A passage that still connects cores is wide enough. Map each start to its nearest core(s) by
shortest face paths inside the void. With only one start, protect the whole neighborhood within
eight steps (6 Å of grid travel) before mapping. If that neighborhood contains no core, retain
the void rather than guessing which way to turn. Flood the selected cores, then restore boundary
voxels whose nearest core is selected, including ties. Components with no core stay intact.
The cut is a grid heuristic, not a measurement of a channel's physical diameter. Even after a
cut, the subsequent atom shell can still reach a neighboring ligand.

`crimm_core.adaptors.fpocket.predict` runs a separate optional program on protein heavy atoms;
`fpocket.read` imports an existing output directory. `select_pocket(model=...)` accepts one
ranked prediction in the receptor coordinate frame, using its alpha sphere centers directly.
It does not align structures. Exports retain the rank, scores and volume in `review.json`,
centers in `cavity.npy` and radii in `alpha_radii.npy`. With a pose, local docking requires
an explicit `poor-cavity-coverage=accept` decision for a nonempty cavity covering less than
half the pose atoms within 2 Å. This provisional check is sensitive to sampling density;
inspect the pocket before accepting. Blind docking does not apply this check.

For docking, `prep.pocket_atoms` indexes `prep.receptor`, not the original file. Pass the mask
to `receptor.residue_indices` for residue rows or `receptor.whole_residues` for an expanded
atom mask. Set the site before filtering and repairs. Gap review uses at least 12 Å even for a
smaller pocket. Adaptor filters add findings to a copy: `docking.local.issues(prep)` lists only
method requirements; `docking.local.review(prep)` includes preparation findings. The same
contract covers `docking.blind` and `charmm.inputs`. Unresolved findings block the export.

The [pipeline notebook](../examples/pipelines.ipynb) shows where MD, docking and dataset preparation diverge.

A module imports only from its own layer and those above it. Shortcuts such as
`structure.topology()` reach further down, and import inside the method. Nothing in layers 1 to 4
knows a force field. [architecture.html](architecture.html) is a chart of all modules and tables;
download it and open it in a browser.

## Principles

1. **Chemistry first.** Bonds come from the wwPDB Chemical Component Dictionary (CCD), the
   polymer sequence and the file's own link records. "This residue is not in the force field"
   is a layer 5 problem and cannot stop layers 1 to 4.
2. **Flat arrays, not object trees.** Atoms, residues and chains are tables joined by row
   index. Selecting, copying an assembly or picking a conformer is indexing.
3. **Values, not state.** Tables are read-only and each operation returns a new structure, so
   changing a copy can never move atoms in the original.
4. **Read everything, decide later.** The reader keeps every model, alternate location and
   hydrogen. Choices are separate, explicit calls.
5. **Nothing silent.** What cannot be represented raises an error naming the remedy. What had
   to be guessed or left out is an `Issue` with a stable code and a count.

## Data model

    atoms.residue -> residues.chain -> chains.entity -> entities

| Table | Columns |
| --- | --- |
| `atoms` | name, element, altloc, residue, occupancy, b_iso, charge, serial |
| `residues` | name, chain, seq_id, auth_seq_id, ins_code |
| `chains` | id, auth_id, entity |
| `entities` | id, kind, polymer_type, description |
| `sequences` | entity, seq_id, name |
| `links` | a, b, kind, in_place |

Coordinates are one array, `xyz[model, atom]`, with NaN where a model lacks an atom.

How the cases that needed special classes are represented:

| Case | Before | Now |
| --- | --- | --- |
| Alternate locations | `DisorderedAtom` wrappers | a column; `conformer()` filters it |
| Two residues at one position | `DisorderedResidue` wrapper | two rows with one `seq_id` |
| NMR and multi-state models | one object tree per model | first axis of `xyz` |
| Biological assembly | deep copies of the tree | tiled index arrays |
| Missing residues | list compared by name | `sequences` minus `residues` |
| Broken chains | chain flag plus segids | `topology.breaks`, `topology.segments` |
| Ligand, ion, water, glycan | chain subclasses | `entities.kind` |

`label_*` identifiers are the keys because they are always present and unique. The authors'
numbering is kept in `auth_*` for display and for matching the literature.

## Topology

`structure.topology()` builds the graph from four sources, in order of precedence:

1. **Component**: bonds of each residue from its definition, with order and aromaticity.
   Hydrogens the definition does not name join the nearest heavy atom of their residue.
2. **Backbone**: consecutive residues joined by C-N, O3'-P or C'-N1' within 2.5 A. It does not
   ask what type the chain is, so hybrids, D-peptides and PNA need no special case.
3. **Links** stated in the file: glycosylation, cyclic peptides, covalent ligands, crosslinks.
   A link that would give an atom an impossible number of neighbours is left out and reported.
4. **Disulfides** by distance, if the file states none.

Metal coordination is kept apart as `contacts`. Angles and dihedrals are enumerated from the
graph. The result also says what is missing (`missing`), where chains are broken (`breaks`)
and which atoms form one molecule (`molecules`).

## Preparation (layer 4)

```python
plan = cc.prepare(top, ph=7.0, termini="charged", breaks="cap")
plan.decisions  # every choice, with its reason, as a table
plan = plan.choose(rows, "neutral")  # another plan; the first is unchanged
ready = plan.apply()  # Topology with all atoms placed
```

- **A plan before a change.** Replacement, rebuilding, chain ends and protonation are rows of a
  table. The user can inspect or override one row; nothing has to be patched afterwards.
- **Missing heavy atoms** come from the CCD's ideal coordinates, superposed on the atoms that
  are there. Free torsions are scanned and the least crowded kept. This works for every
  component, unlike internal-coordinate tables, which exist only for force-field residues.
- **A residue with too few atoms to orient** is left out or left alone, and reported.
- **Breaks and termini** are the same thing: an open valence on a backbone atom. The ends of the
  sequence are charged by default; ends at unobserved residues get a cap. A cap is a residue of
  its own, outside the sequence (`seq_id` 0).
- **Hydrogens** follow from the graph: hybridisation and formal charge give their number and
  geometry. Protonation states are formal charges, not residue names.
- **Titratable groups are found in the graph**, so ligands and modified residues are treated like
  the standard ones. Their pKa values are typical ones; pass `pka` for calculated values.
- **Hydrogens in the file** count as evidence when they are there. The lack of one on a hydroxyl
  or carboxyl does not, since refinement programs leave out what they cannot locate.

## Force fields (layer 5)

Each residue, with what it is linked to, is matched against the force field's templates **by
graph**, not by name. The key of an atom is its element, its number of hydrogens and its links
out of the residue.

- CHARMM patches become templates: every patch is applied to every residue it fits, when a
  match needs it. Patches between two residues are cut into halves, so each cysteine of a
  disulfide is matched by itself. The user never names a patch.
- Residue and atom names stay as deposited. The match has the mapping, and the adaptor writes the
  names the other program expects.
- Chirality breaks ties, such as threonine and allo-threonine. A mirror image, such as a
  D-amino acid, gets the parameters of the other hand with its CMAP mirrored, and an issue.
- Impropers, CMAP and charge groups belong to the template and are created here.
- A residue with no template is listed in `System.undefined`, ready for CGenFF or another
  parameter source. The rest of the system is unaffected. A term without parameters is listed in
  `System.missing`, and exporting raises an error.

## Adaptors (layer 6)

An adaptor is a function from a topology or a typed system to another program's input. It owns
that program's limits and conventions.

- `charmm.export` writes PSF, CRD, and a topology and parameter file with exactly what the system
  uses, so the result does not depend on the order in which force-field files are read. Segment
  ids come from `segments`.
- `crimm.to_crimm` gives crimm's own objects. crimm derives bonded terms from CHARMM's definitions
  itself, so it gets the sequences, assembly, conformer and links, not our angles and dihedrals.
- `openmm.to_openmm` builds the `System` directly, including pair corrections (NBFIX).
- `torch.to_torch` gives a graph as tensors; `graph_arrays` the same without PyTorch.
- `write_cif` keeps links and charges, so that a prepared structure survives being saved.

## How layers 4 to 6 are checked

- **Against CHARMM.** CHARMM generated 1CRN (disulfides), 1UBQ (water) and 1BNA (DNA) itself from
  sequence and patches with the original files. The atoms, charges and each energy term agree with
  those found here. The values are in `tests/data/charmm_energies.json`.
- **Against OpenMM.** Its own reader of CHARMM files gives the energies of our direct route.
- **Against chemistry.** Every C, N and O of a prepared structure has its valence, and partial
  charges add up to the formal charge of each molecule.
- **On the archive.** `tools/audit_system.py` prepared and typed every 300th entry (`--offset
  150`, a sample not used in development): 662 entries, 10.9 million atoms, no crash, one entry
  refused because it has only CA atoms.

| | |
| --- | --- |
| Entries where some C, N or O has a wrong valence | 4, all with odd deposited links |
| Polymer residues without a template | 335 of 597,802 (0.06%) |
| Entries whose polymers are typed completely | 580 |
| Entries typed completely, ligands included | 294 |
| Entries with missing parameters | 7 |

## Known limits

- **Ligands** have templates only if CHARMM36 or the model compounds of CGenFF include them. That
  is the main reason for incomplete entries. Lone pairs (halogens in CGenFF) are not supported.
- **Terminal phosphates** have charge -2 at pH 7. The CHARMM36 files have only the singly charged
  5' form, so they stay untyped until `plan.choose(rows, "protonated")` is used on them.
- **Mirrored CMAP** terms cannot be expressed in a PSF; the direct OpenMM route has them.
- **Hydrogen positions** of hydroxyls and waters are reasonable, not optimized: minimize before
  dynamics.
- **Alternatives in different molecules**: two sugars or ligands that share a site as separate
  molecules, such as the anomers in 5J6Y, are both kept by `conformer()` and then overlap.
- **Solvation** and building of long missing loops are not part of this package yet.

## Choices worth knowing

- **Rust for two kernels only**: CIF tokenising and graph enumeration, where Python loops cost
  the most. Everything a scientist may want to read or change is Python and NumPy.
- **Not gemmi.** gemmi is excellent and is the reference in our tests. Its data model is a
  tree of objects, so using it would mean converting every atom, and its chemistry comes from
  a separate monomer library.
- **The CCD is bundled** (21 MB, every component), and so are the CHARMM36 files (1 MB), so results
  need no network and do not change between runs. It includes ideal coordinates: missing heavy atoms
  are placed with them, and those of hydrogens decide which name goes to which side. `tools/build_ccd.py` and
  `tools/build_charmm36.py` refresh them.
- **No CHARMM names** in layers 1 to 4.

## A minimizer of our own, in Rust

Preparation needs a minimizer to close loops and relax what was built, and it has to work after a
plain `pip install`. OpenMM stays an optional extra: it is large, and its GPU builds follow the
driver of the machine.

- **Rust, without a new crate.** The terms are loops over atoms and pairs, which NumPy does only
  with large temporary arrays, and the neighbour grid is there already.
- **Small**: the CHARMM and Amber functional forms with a cutoff, and L-BFGS. No PME or dynamics;
  those belong to a simulation program.
- **Holding parts of the system is part of the design, not an addition.** Most preparation steps
  relax one part while the rest stays. Every call takes selections (masks) for:
  - *fixed* atoms, which do not move at all. They leave the variables, and terms among fixed atoms
    only are omitted. Building the neighbour grid still visits the whole system;
  - *restrained* atoms, pulled to a reference position by a harmonic force, with a force constant
    for each atom;
  - *restrained geometry*: distances, angles and dihedrals. Trans peptides and L residues are held
    this way while a loop closes (step 3 of the study).
  Rigid bonds (as with SHAKE) are a different thing and are not needed to minimize.
  The restraint energy is reported apart from the force field's, and the result says how far held
  atoms moved.
- **Checked against OpenMM** term by term, energies and forces, on the systems of the tests, and
  then on the loops of the study, for which the OpenMM results exist.
- The Rust path uses bounded L-BFGS steps. For positive total Lennard-Jones energy or a badly
  stretched bond, start with softened repulsion and no electrostatics. Restore full interactions
  while guarding signed tetrahedral volumes and cis/trans peptide states, then release those guards
  but keep user restraints. Check the result against the start. If releasing turned a centre or
  flipped a peptide, return the guarded structure with the issue `strained` and the atoms: in all 27
  loops of the study that ended with a D residue, the hand changed at the release and not before. A
  peptide between built and observed atoms has no evidence for cis and becomes trans.
- This preserves evidence, not an assumed L configuration: it cannot identify an already inverted
  input. An issue is a reason to inspect the structure even if the gradient converged.
- An `engine="openmm"` option for large systems remains a proposal.

## Further design choices

### Build time

The core package compiles in **under 30 s on one core of a CPU from 2020**, everything included.
Before adding the minimizer: 17.5 s on one core of a Ryzen 9 5950X, of which almost all is dependencies. What needs more
goes into an optional package, not into the core. PyPI gets compiled wheels, so users do not
compile; the limit keeps installation from source and development quick.

### Parameters for small molecules

The source of ligand parameters is an argument of its own: CGenFF, OpenFF, GAFF and others give the
same tables for a residue, so that they can be compared on one system.

- **Matched pairs are the defaults**: Amber proteins with OpenFF, CHARMM36 with CGenFF.
- **Other pairs are allowed when asked for**, such as CHARMM36 with OpenFF, for benchmarks. The
  report names the pair and says that it was not parametrized together.
- **1-4 interactions keep the rule of their own source.** Amber and OpenFF scale them (0.5 for
  Lennard-Jones, 1/1.2 for charges); CHARMM does not scale charges and has separate Lennard-Jones
  values. A ligand that is not bound covalently has all its 1-4 pairs inside, so both rules can
  hold in one system. `System` needs a charge factor for each 1-4 pair.
- **The other program must be able to express it.** OpenMM can, pair by pair. In CHARMM, `E14FAC`
  is one factor for the whole system, but BLaDE and CHARMM's OpenMM interface take one for each atom
  (`scalar e14f set`; a pair gets the geometric mean; `doc/blade.info`, `doc/openmm.info`). Tested
  with BLaDE on 5PFE: scaling only the ligand changes the energy by -6.524 kcal/mol, as does
  CHARMM's CPU engine by a detour (-6.5241). Two traps, both silent, that the export has to guard:
  - the other energy routines ignore the setting, so preparing on the CPU gives another energy;
  - `e14fac` in a later energy or nonbonded command puts all atoms back to one value.
  BLaDE stores the factor by atom type, so ligand types must not be shared with the protein.
- **Between molecules** both families combine Lennard-Jones parameters in the same way
  (Lorentz-Berthelot), so a mixed system is well defined, if not validated.

## Moving crimm over

crimm-core is a separate repository because it needs Python 3.11 and a compiled part, and
because crimm's rules about old import paths would work against a new data model. crimm can
adopt it in steps, each useful alone:

1. crimm depends on crimm-core and reads files with it through `adaptors.crimm.to_crimm`, so the
   current pipeline gets the new reader and its assemblies.
2. Topology generation is replaced by layers 4 and 5, and the PSF and CRD writers by the CHARMM
   adaptor.
3. Loop building, solvation and visualisation move to the new `Structure`.
4. The Biopython-derived entities are removed.
