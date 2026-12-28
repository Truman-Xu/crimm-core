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
| *Checkpoint: the owner reviews* | **now** |
| 3. Loop builders, on hidden known loops and on real gaps | |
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
