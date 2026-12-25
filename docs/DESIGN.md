# Design

crimm-core turns any PDB entry into arrays plus a chemical graph, and leaves force fields to
adaptors. The evidence behind each decision is in [SURVEY.md](SURVEY.md).

Status: layers 1 to 3 are built and tested. Layers 4 to 6 are proposed here and not built.

| Layer | Module | Question it answers | Status |
| --- | --- | --- | --- |
| 1. CIF | `cif` (Rust) | What does the file say? | built |
| 2. Structure | `mmcif`, `structure`, `conformers` | Which atoms, where, in what hierarchy? | built |
| 3. Topology | `components`, `topology` | What is bonded, what is missing, where is it broken? | built |
| 4. Preparation | `prepare` | Which protonation, termini, rebuilt atoms? | proposed |
| 5. Force field | `forcefield` | Which atom types, charges, parameters? | proposed |
| 6. Adaptors | `charmm`, `openmm`, `torch`, ... | How does another program want it? | proposed |

Each layer uses only those above it. Nothing in layers 1 to 4 knows a force field.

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

## Proposed: preparation (layer 4)

```python
plan = cc.prepare(top, ph=7.0, termini="charged", breaks="cap")
plan.decisions  # every change, as a table that can be read and edited
ready = plan.apply()  # Topology with all atoms placed
```

- **A plan before a change.** Protonation, terminus and rebuild choices are rows of a table.
  The user can inspect or override one row; nothing has to be patched afterwards.
- **Missing heavy atoms** come from the CCD's ideal coordinates, superposed on the atoms that
  are present, with torsions from a rotamer library. This works for every component, unlike
  internal-coordinate tables, which exist only for force-field residues.
- **A residue with too few atoms to orient** is reported and not guessed. The options are to
  drop it (a break) or rebuild the backbone with an external tool.
- **Hydrogens** follow from the graph: hybridisation and formal charge give their number and
  geometry. Protonation states are formal charges on the graph, not new residue names.
- **Breaks and termini** are the same thing: an open valence on a backbone atom. Each gets a
  cap, a charge or a neutral end by one rule, whatever the polymer.

## Proposed: force fields (layer 5)

Match each residue, together with the atoms it is linked to, against the force field's
templates **by graph**, not by name. The key of an atom is its element, its number of
hydrogens and its links out of the residue.

- CHARMM patches become ordinary templates, made once by applying every patch to every
  residue it fits. The user never names a patch.
- Residue and atom names stay as deposited. The match gives the mapping, and the adaptor
  writes the names the other program expects.
- Impropers, CMAP and charge groups belong to the template and are created here.
- A residue with no template is listed with its graph, ready for CGenFF, OpenFF or another
  parameter source. The rest of the system is unaffected.

**Feasibility.** `tools/forcefield_matching.py` tries this with the CHARMM files crimm bundles.
All 20 amino acids, 4 ribonucleotides and 4 deoxyribonucleotides find their template, the DNA
ones through patch-derived templates and no DNA-specific code. So do 438 of the 2,732 polymer
components of the CCD. It also showed what the key needs:

- hydrogen counts: without them dihydrouridine matches uridine;
- the protonation state from layer 4: phosphoserine is neutral in the CCD, charged in CHARMM;
- links out of the residue: aspartate and isoaspartate differ only there;
- chirality, to break ties such as threonine and allo-threonine.

## Proposed: adaptors (layer 6)

An adaptor is a function from a typed system to another program's input. It owns that
program's limits: 4-character segids, atom names, patches, file formats. For CHARMM it derives
segids from `segments`, so no limit on chain ids reaches the data model. For machine learning
it is almost nothing: `xyz`, `bond_index` and the integer columns are already tensors.

## Choices worth knowing

- **Rust for two kernels only**: CIF tokenising and graph enumeration, where Python loops cost
  the most. Everything a scientist may want to read or change is Python and NumPy.
- **Not gemmi.** gemmi is excellent and is the reference in our tests. Its data model is a
  tree of objects, so using it would mean converting every atom, and its chemistry comes from
  a separate monomer library.
- **The CCD is bundled** (9 MB, every component), so results need no network and do not change
  between runs. `tools/build_ccd.py` refreshes it.
- **No CHARMM names anywhere** in the core.

## Moving crimm over

crimm-core is a separate repository because it needs Python 3.11 and a compiled part, and
because crimm's rules about old import paths would work against a new data model. crimm can
adopt it in steps, each useful alone:

1. crimm depends on crimm-core and offers `to_crimm(structure)`, so the current pipeline gets
   the new reader and its assemblies.
2. Topology generation moves to layers 4 and 5; the PSF and CRD writers become the CHARMM
   adaptor, checked against the existing golden files and pyCHARMM tests.
3. Loop building, solvation and visualisation move to the new `Structure`.
4. The Biopython-derived entities are removed.
