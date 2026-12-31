# The pipeline study

What do people do again and again when they prepare a structure, and where does it go wrong? The
study runs real entries through whole pipelines, twice: with crimm, and with layers 4 to 6 of
crimm-core. Its results decide the public procedures and the design of the next crimm.

crimm itself is not changed. Its bugs become crimm issues; code made here is a prototype and
evidence.

| Step | State |
| --- | --- |
| 1. Entries and pass criteria, fixed before any result | done |
| 2. Bridge from crimm-core to crimm | done |
| *Checkpoint: the owner reviews* | passed |
| 3. Loop builders, on hidden known loops and on real gaps | done |
| 4. Both routes into CHARMM | done |
| *Checkpoint: the owner reviews* | passed |
| 5. Procedures: scripts first, then names for the steps that recur | in progress |
| 6. Readability test: can a structural biologist find the planted mistake? | |
| *Checkpoint* | |
| 7. The unseen entries, the survey and design documents, the final proposal | |

## Step 1. Entries

`entries.csv` lists 200 entries to work on and 100 unseen ones, chosen by `select_entries.py` from
a random 9,000 of the archive. Rare features are filled first, so the set is harder than the
archive: rates measured on it are not rates for the PDB. No two entries share a protein cluster at
30% identity, so the unseen ones are not relatives of the others.

Left out: assemblies of more than 25,000 heavy atoms, and entries without protein or nucleic acid.

| Feature | Among the 8,554 examined | Work | Unseen |
| --- | ---: | ---: | ---: |
| Longest protein gap 1-4 | 622 | 20 | 10 |
| 5-8 | 805 | 20 | 10 |
| 9-12 | 539 | 20 | 10 |
| 13-20 | 525 | 18 | 9 |
| 21-40 | 284 | 14 | 7 |
| over 40 | 168 | 8 | 4 |
| No gap | 5,399 | 89 | 46 |
| Gap in nucleic acid | 33 | 6 | 3 |
| DNA | 397 | 15 | 6 |
| RNA | 177 | 12 | 6 |
| Glycan | 780 | 16 | 9 |
| Modified residue | 1,053 | 22 | 21 |
| Covalent ligand | 347 | 12 | 6 |
| Ligand, not an additive | 3,707 | 99 | 46 |
| Metal site | 2,948 | 66 | 27 |
| Assembly with copies | 1,022 | 26 | 15 |
| Alternate locations | 3,819 | 82 | 37 |
| Disulfide | 1,877 | 30 | 25 |
| Unusual polymer | 11 | 6 | 3 |
| NMR | 618 | 14 | 9 |
| Cryo-EM | 353 | 15 | 9 |

## Pass criteria

Fixed before steps 3 and 4. They classify results; an entry that fails is a finding.

**A built loop**, measured before and after minimization:

- *closed*: C-N at both ends 1.2 to 1.5 A, and the angles there within 15 degrees of ideal;
- *free*: no heavy atom within 2.5 A of another it is not bonded to;
- *plausible*: peptides planar and trans (cis only before proline, or if the template has it), and
  L residues;
- *right*, for hidden loops only: backbone RMSD to the deposited loop with the rest superposed,
  reported by length and not turned into a pass.

A template must not be the entry itself. Results with and without templates of the same protein are
reported apart, since a user with a new structure has none. A hidden loop well ordered in the
crystal is easier than a real gap: that comparison is optimistic, and will be reported so.

**An entry on the way to CHARMM** gets as far as its last step passed:

1. read; 2. prepared, with every omission listed; 3. fully typed; 4. loaded, with atoms and total
charge equal to ours; 5. finite energy; 6. minimized, with no term still dominating; 7. intact:
observed heavy atoms moved less than 0.5 A RMSD, and no chirality or cis/trans changed.

Choices made by the owner: gaps not built become segments with neutral caps; ligands with a high
CGenFF penalty are kept and flagged; RFdiffusion is left out.

## Step 2. The bridge

`crimm_core.adaptors.crimm.to_crimm` turns a topology into crimm's objects. `compare_readers.py`
reads the 200 work entries that way and with crimm's own parser (crimm `3106082`, deposited
coordinates, first alternate location) and lets crimm generate topology from both.

- Atoms, residues, numbering and coordinates: **no difference in 200 entries**.
- Topology from crimm: the same terms or the same error in **196**. The other 4 differ by
  disulfides, where crimm-core is right: three are contacts to a symmetry copy that crimm bonds
  within the deposited coordinates, over up to 87 A or from an atom to itself (1EA6, 4X97, 6KK2),
  and one is a disulfide that the file does not state (6N5D).
- crimm generates topology for 165 of 200, so **parsing explains almost none of its failures**. The
  largest groups of the other 35: a residue left without a definition (9), an undefined modified
  residue (6), a gap in a nucleic acid (5), and a disulfide at a chain end (5). Step 4 traces them.

Differences expected and accepted: crimm-core lists peptide bonds to modified residues as backbone,
not as links; it keeps metal contacts to water, which crimm skips; components for which the CCD
gives no parent residue are X in the one-letter sequence (5 entries).

## Step 3. Loop builders

`select_loops.py` chose 180 hidden loops of 2 to 20 residues, one per protein, and the 224 real gaps
of the same entries. `build_loops.py` builds them with crimm, `score_loops.py` puts them into the
structure, minimizes with CHARMM36 in OpenMM and applies the criteria, and `report_loops.py` makes
the tables.

Methods: `homology` is crimm's default, other entries of the same protein. `relatives` is the same
from 30% identity without that protein. `backbone` is a prototype: relatives whose sequence differs
in the gap, without side chains. `alphafold` is the AlphaFold database, whose models were trained on
the PDB. `arc` is crimm's geometric arc.

Loops that are closed, free and plausible, out of all that were asked for. *Plain* is one
minimization; *guarded* first holds peptides trans and residues L, then lets go.

| Method | Hidden: built | as built | plain | guarded | Gaps: built | as built | plain | guarded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deposited (control) | 180 | 172 | 170 | 171 | | | | |
| homology | 155 | 94 | 139 | 140 | 113 | 1 | 57 | 93 |
| alphafold | 154 | 48 | 137 | 146 | 192 | 0 | 81 | 165 |
| relatives | 53 | 17 | 49 | 50 | 34 | 0 | 14 | 28 |
| backbone | 150 | 38 | 102 | 120 | 149 | 0 | 39 | 95 |
| arc | 178 | 47 | 101 | 137 | 219 | 49 | 144 | 190 |

**1. Passing these checks does not make a loop right.** Of the hidden loops that pass all three
after guarded minimization, this many are more than 2 A (backbone RMSD) from the crystal:

| deposited | homology | alphafold | relatives | backbone | arc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 of 171 | 5 of 140 | 16 of 146 | 4 of 50 | 23 of 120 | 104 of 137 |

An arc of 9 to 12 residues is typically 8.5 A off. An arc closes a chain; it does not predict one.

**2. How well the template fits around the gap predicts the error.** For copied loops that pass
(all four template methods together, so one loop can count more than once):

| Local RMSD, A | Loops | over 2 A | Median RMSD |
| --- | ---: | ---: | ---: |
| below 0.3 | 259 | 2 | 0.32 |
| 0.3-0.6 | 111 | 9 | 0.54 |
| 0.6-1 | 42 | 10 | 1.21 |
| 1-2 | 23 | 10 | 1.88 |
| over 2 | 21 | 17 | 3.36 |

**3. Copied loops need closing.** In real gaps 1 of 113 homology loops and 3 of 192 AlphaFold loops
fit at both ends as built. The crystal lacks these residues because they move, so its ends differ
from the template's.

**4. Plain minimization closes a loop by damaging it.** Of 182 AlphaFold loops in real gaps, it left
68 with a twisted peptide and 46 with a cis peptide; guarded, 12 and 4. D residues are not
solved: 8 of 182 guarded, against 6 plain.

**5. Trying the methods in order** (homology, AlphaFold, backbone, arc) leaves 16 of 224 real gaps
without a loop that passes, against 47 with plain minimization. 18 of the rest are arcs only.

**6. A crash on one template or file stops crimm for every gap of the chain.** In 205 cases (a loop
and a method) crimm crashed; skipping the cause gave a loop in 91. The confirmed causes are crimm
issues 227 to 229; 230 is about overlapping ends that are not reported.

### The same loops with crimm-core's own minimizer

`score_loops.py --gpus 0`, on one CPU core for each loop, with the same loops, restraint and
criteria. Loops that pass all three, out of 180 hidden loops and 224 real gaps:

| Method | Hidden: OpenMM, guarded | own | Gaps: OpenMM, guarded | own |
| --- | ---: | ---: | ---: | ---: |
| deposited (control) | 171 | 172 | | |
| homology | 140 | 146 | 93 | 100 |
| alphafold | 146 | 146 | 165 | 162 |
| relatives | 50 | 50 | 28 | 30 |
| backbone | 120 | 119 | 95 | 95 |
| arc | 137 | 147 | 190 | 206 |

- This is the second run. A loop that keeps its stereochemistry only under the guard is now returned
  guarded, reported as `strained` and counted as failed here (67 loops, the control included, 56 of them
  `backbone`); a peptide that joins the loop to the chain becomes trans.
- Trying the methods in order leaves 13 real gaps without a loop that passes, against 16.
- **D residues: none.** In the first run 27 `backbone` loops had one (OpenMM: 37). Every one came with
  the release of the guard, in loops whose ends began 6 to 50 A from the chain.
- **AlphaFold in real gaps** passes 162 times, 156 in the first run.
- **The place of a loop does not improve.** 112 of the 147 hidden arcs that pass are over 2 A off.
- Time for a loop: median 10 s, a tenth over 33 s, at most 9 minutes, on a busy machine.

### What to keep in mind

- Hidden loops are ordered in the crystal, so they are easier than real gaps, for which there is no
  truth to compare with.
- Three details of the criteria were settled **after** the first results, because deposited loops
  failed: N and O may be as close as 2.2 A (hydrogen bonds), contacts to metals are not clashes,
  and a cis peptide copied from the template is allowed. The 100 unseen entries will test them.
- The loops not minimized, 8 of 180 among the deposited ones, count as failed.

### What follows for the design

- A loop is reported with its source and local RMSD, not only as built.
- Copying, closing and checking are one step for the user, with guarded minimization inside.
- An arc is a last resort and is marked as a guess.

## Step 4. Into CHARMM

`to_charmm.py` takes each of the 200 entries through crimm-core and through crimm (`3106082`), both
from the same atoms, loads them with PyCHARMM and minimizes with the heavy atoms restrained
(5 kcal/mol/A^2, 200 steps of SD and 300 of ABNR). All measurements are made on what CHARMM holds.
`report_charmm.py` makes the tables. Gaps are not built here: chains become segments with neutral
caps. A ligand without CGenFF parameters is left out and named.

`mended` is crimm with one change, made by the study: the C-terminal caps are turned to where they
belong.

| Entries that got as far as | crimm-core | crimm | crimm, mended |
| --- | ---: | ---: | ---: |
| read | 200 | 200 | 200 |
| prepared | 200 | 165 | 165 |
| fully typed | 182 | 165 | 165 |
| loaded, no atoms on top of each other | 173 | 76 | 131 |
| finite energy | 173 | 73 | 126 |
| minimized, no strain left | 167 | 69 | 122 |
| intact | **162** | **68** | **121** |

**1. One bug costs crimm 53 entries.** The N of the CT3 cap is put at a fixed angle, often onto the
O of its own residue, 1UBQ with default settings included (crimm issue 233).

**2. The next cause is all or nothing.** One ion, disulfide or residue that crimm has no definition
for ends the preparation of the whole entry: 35 entries (issue 234 for ions). crimm-core leaves the
part out, names it, and goes on.

**3. Whatever is built is built blind.** Caps and side chains are placed by geometry alone, in both
programs, and land on neighbours or in short gaps on each other. In crimm-core heavy atoms overlap
in 9 entries.

**4. Minimization hides such faults instead of showing them.** In 5 entries
of crimm-core the energy came down nicely, and an L residue had become a D residue. In 3 of them a
cap or a built side chain had been put 0.5 to 0.9 A from its alpha hydrogen (7BGP, 5V6Z, 8DQJ); the
other 2 are not explained yet (5KZF, 7BTR). In 1HM0 it pushed apart three copies of one calcium. Step 3
found the same with loops. A structure has to be checked for clashes before minimization and for its
stereochemistry after it.

**5. What crimm-core leaves out, it says**: of the observed heavy atoms that did not reach CHARMM,
all are in a residue it names, but for the terminal OXT that a cap replaces (56 entries) and
residues with too few atoms, which are counted and not named (3 entries).

**6. Nucleic acids are the weak side of both.** RNA: 0 of 12 with crimm-core, 0 with crimm; DNA: 5
and 3 of 15. crimm-core does not know single nucleotides and some ends left by gaps. Some small
entries fail only by the strain criterion (below).

**7. Ligands.** CGenFF gave parameters for 125 of 233 kinds; 19 have a penalty over 50 and need
checking. 78 are bonded to another residue, which CGenFF cannot take as they are; 24 it refused; 6
have a halogen with a lone pair, which crimm-core does not support yet.

### What to keep in mind

- Two faults of crimm-core were found with these entries and fixed before the final run: copies of
  molecules on a symmetry axis, and dihedrals over a straight angle. crimm has the second one too
  (issue 235) and was not changed. **The comparison therefore favours crimm-core**; the 100 unseen
  entries will give the fair one.
- "No strain left" includes a van der Waals energy below zero. That is too strict for small nucleic
  acids: 5 entries fail by it with an otherwise normal energy. The rule was fixed before the results
  and was kept.
- The check for overlapping atoms was added after a trial with 8 entries, before the full run. A
  check for chirality first counted a flat ligand (5U3F) and now ignores flat atoms.
- Structures with loops built in step 3 have not been taken into CHARMM yet.

### What follows for the design

- An entry is never all or nothing: what cannot be typed is left out by name.
- Placing atoms looks at the surroundings: rotate a cap or side chain to a free position, and say so
  if there is none. For a gap of one or two residues there may be no room for two caps.
- Checking is a step of its own, before and after minimization, and part of every procedure.
- The minimizer holds chirality and peptide planes until clashes are gone, as in step 3.

## Step 5. Procedures (proposed names)

See [the executable examples](../examples/pipelines.ipynb). The scripts now import
`crimm_core.procedures`. Start with `create_system(source, purpose=...)`. Keep each result to
compare choices without changing earlier preparations.

- MD: `build_missing_loops` → `add_missing_atoms` → `apply_force_field` → `relax_structure`
  → `export_for_charmm`. Use `show_issues` and `decide` before relaxation and check again before
  export. Pass `decisions` when opening if a choice changes how a step runs.
- Docking: optionally call `prep.select_pocket(ligand="E", radius=6)` or use `center=(x, y, z)`
  instead of `ligand`. Then `build_missing_loops` if needed → `select_receptor` →
  `add_missing_atoms` → `export_for_docking`. A reference ligand is removed as the pose.
  Metals within the radius stay with a warning. Without a pocket all nonwater partners are
  treated conservatively as nearby. `docking.local` requires a pocket; `docking.blind` does not.
- Dataset: `export_dataset` writes observed atoms and missing ranges, not repaired coordinates.

Use `--templates LOOPS --models DIR` to supply the step 3 template list and local prediction files.
These are optional. A missing template file is not a successful reconstruction.

### Earlier pilot (before site metals were retained)


`workflows.py` starts from the first model, first available assembly and highest-occupancy
conformers, as in step 4. Run from the repository root, with new output directories:

```sh
python study/workflows.py MIRROR 5g22 md-input md --cgenff PROGRAM
python study/workflows.py MIRROR 5g22 redock docking --ligand-chain E
python study/workflows.py MIRROR 5g22 training dataset
```

- **MD:** cap breaks and ends, assign CHARMM36 and CGenFF as in step 4, relax while holding
  heavy atoms and refuse export on a stereochemistry change or failure to converge. Check
  `report.json` for omitted residues and ligand penalties. This produces dry inputs, not a box.
  CHARMM read back 6,927 atoms and returned a finite energy for 5G22.
- **Docking:** separate YN4 from the receptor before preparation. Only the protein is prepared
  at pH 7.4; the pose stays observed. The two CIFs are not docking-engine inputs. The example
  excludes Mg and other nonprotein partners; this choice needs review before docking.
- **ML:** store all 3,410 deposited heavy-atom positions selected for this assembly, atom and
  residue identities and inferred edges as NumPy arrays. Do not repair missing atoms or minimize
  training targets.

The common part ends earlier than preparation: choosing coordinates is shared, but the decision
about which molecules belong must precede building atoms. Keep that decision visible. These are
study scripts, not settled API names. Solvation is not part of this pilot.

### Filling gaps

`fill_gaps.py` fills all gaps of a structure, symmetry copies included, and says where each loop came
from and what was refused (the earlier pilot used these results). Another copy of the protein in
the structure comes first, then the loops of step 3. A loop copied from a filled chain keeps the
source and the trust of the original. The 93 entries with gaps have 383:

| | first rules | present rules |
| --- | ---: | ---: |
| filled from a template | 193 | 290 |
| of these good / doubtful | 131 / 62 | 136 / 154 |
| filled with an arc, a guess | 138 | 11 |
| still a gap | 47 | 82 |
| entries complete without a guess | 30 | 55 |

- **The first rules** refused every template that missed the chain by over 3 A, and took an arc
  instead. That was wrong: of 17 hidden loops that began 3 to 6 A apart, the template ended closer
  to the crystal than the arc in 13. Such a template is now used, after all better ones, and marked
  doubtful (as is one that differs by over 1 A around the gap). Over 6 A it is refused.
- **An arc is for up to 4 residues.** Of the longer hidden arcs that pass, 101 of 104 are over 2 A
  off; of the shorter ones 11 of 43. The first rules even drew arcs of over 100 residues.
- The first run stopped at two entries (5 gaps, not in its column) with incomplete residues next to
  a gap. Now only that gap stays.
- These limits were chosen on the hidden loops of the same entries. The unseen entries will test them.

### What stops a workflow

`crimm_core.review` gives each finding a level that depends on the task: `note`, `warning`, `decision`
(stops unless a procedure was chosen) or `stop` (no procedure makes it right). For docking it also
depends on the distance to the ligand. An issue without a rule needs a decision. Everything is in
`review.json`, with what was chosen; if anything is open, no input is written.

| Finding | MD | Docking, near the site | elsewhere | Dataset | Procedures |
| --- | --- | --- | --- | --- | --- |
| missing loop | decision | decision (12 A) | note | note | `cap`, `arc` |
| loop from a doubtful template | decision | decision | note | - | `accept`, `cap` |
| arc of 1-2 / 3 or more residues | warning / decision | decision | note | - | `accept`, `cap` |
| ligand or ion without parameters | decision | - | - | - | `leave-out` |
| CGenFF penalty over 50 / 10 | decision / warning | - | - | - | `accept` |
| metal in the site | - | warning (6 A) | note | - | kept |
| other partner in the site | - | decision (6 A) | note | - | `keep`, `leave-out` |
| side chain that was completed | note | decision (6 A) | note | - | `accept` |
| overlapping atoms | stop, after relaxing | decision (6 A) | note | warning | `accept` |
| residue of a chain without parameters | stop | - | - | - | |
| changed hand, flipped peptide | stop | - | - | - | |

Arcs of more than 4 residues are built only for `missing-loop=arc`. Procedures are chosen for a kind
(`--allow missing-loop=cap`), for one finding (`"missing-loop@A 52-66=cap"`) or as a set
(`--profile loops`: no doubtful or guessed loop is used, and gaps are capped).

`run_workflows.py` ran the 200 entries with `crimm_core.procedures`, site metals kept. This
baseline uses `define_cavity=False` for direct distances, not the newer cavity default. How many
go through:

| Chosen beforehand | MD, of 200 | Docking, of 91 with a free ligand | Dataset, of 200 |
| --- | ---: | ---: | ---: |
| nothing | 66 | 48 | 200 |
| `--profile loops` | 111 | 55 | 200 |
| and ligands without parameters left out | 133 | 55 | 200 |
| everything that can be accepted | 166 | 91 | 200 |

- No AlphaFold models were available to this run: loops come from other copies, PDB homologs or arcs.
- CHARMM read back all 165 MD systems that were written, with every atom and an energy. 6DA7 is the
  166th: it needs `residue-incomplete=accept`, which the run did not give, so it was not tried.
- The other 34 MD entries stop for good: 33 for missing parameters, and 5J6Y for two forms of a
  sugar in one place.
- With nothing chosen, 43 docking entries stop: 30 have a partner in the site, 9 a missing loop there
  (some have both, or other findings). 47 entries have a missing loop somewhere.
- The ligand for docking is the largest free one, whatever it is; some are buffer molecules.
- 12 datasets carry a warning for atoms closer than 1.6 A that are not bonded.
- The MD rows are derived from one run with nearly everything accepted, the docking rows from one with
  nothing chosen.
- The levels and distances are first choices, to be adjusted in use. "Clear" means that no rule
  objects, not that the structure is right.

### Cavity comparison on known sites

Run `python study/check_cavities.py MIRROR results.jsonl --jobs 6` with fpocket 4.2.4 on PATH.
The table below is the historical baseline before pruning. Use commit `5d27a8f` to reproduce
the original `single` and unpruned `probe` rows.
The same 91 eligible complexes as above were used; no unseen entries. Remove the largest free
ligand and use either its heavy atoms or their centroid as seeds. Grid methods see the remaining
nonwater heavy atoms; fpocket sees protein only. Match a ranked model by the closest alpha sphere
center within 4 Å of any seed. Rank 1 uses no site information. Scores and ranks may vary by run.

| Method | Nonempty ligand / center | ≥80% covered ligand / center | Mean coverage ligand / center | Extra ligand, ligand / center |
| --- | ---: | ---: | ---: | ---: |
| Single | 84 / 61 | 40 / 42 | 60.5% / 53.8% | 3 / 1 |
| Multi | 84 / 61 | 44 / 42 | 68.6% / 53.8% | 3 / 1 |
| Adaptive | 89 / 77 | 64 / 51 | 82.0% / 67.2% | 4 / 1 |
| Probe | 90 / 85 | 79 / 74 | 91.7% / 84.4% | 7 / 1 |
| fpocket matched | 89 / 84 | 51 / 51 | 72.3% / 72.6% | 4 / 4 |

Coverage counts deposited ligand heavy atoms within 2 Å of a grid sample or alpha sphere center.
Empty selections count as zero. The samples differ in density; this measures these selection
rules, not binding prediction accuracy. Rank 1 alone covered at least 80% in 15 cases. The
reference ligand need not be the primary site. An extra ligand means the 6 Å shell reached
another ligand of at least 10 heavy atoms wholly outside the direct ligand shell. Only 45 entries
had such a partner. This is a warning about extent, not proof of a wrong pocket.

Probe missed 7M8B with ligand seeds. Its median nonempty protein shell contained 410.5 atoms
versus 292 for adaptive and 232 for single. Higher coverage comes with a larger selection;
the current ligand default is adaptive and the center default is probe.

### Separating neighboring chambers

The same 91 work cases were used to choose the single-start safeguard and measure the result.
These are development results, not independent validation. No unseen structures were used.

| Probe seeds | Median protein shell, before → after | ≥80% coverage | Mean coverage | Extra ligand |
| --- | ---: | ---: | ---: | ---: |
| Ligand atoms | 410.5 → 320.5 | 79 → 79 | 91.7% → 91.7% | 7 → 6 |
| Centroid | 263 → 250 | 74 → 74 | 84.4% → 84.3% | 1 → 1 |

Shell medians exclude empty cavities. The 6 Å atom shell shrank in 83 ligand-seeded and 60
centroid-seeded cases. Ligand-seeded coverage and recovery of protein contacts within 4 Å of
the pose were unchanged entry by entry. Centroid coverage fell in 6N7T (100% to 96.6%) and
7BWR (23.4% to 12.5%). For ligand seeds only 1EXX stopped reaching an extra ligand. A smaller
shell is not evidence by itself that a second biological site was excluded.
