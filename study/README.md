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
| 4. Both routes into CHARMM | |
| *Checkpoint* | |
| 5. Procedures: scripts first, then names for the steps that recur | |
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
