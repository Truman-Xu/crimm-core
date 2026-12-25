# What the PDB asks of a structure library

Two runs over the same 198,800 mmCIF entries, December 2026:

1. **crimm** (master at `5dc83b3`): parse, organize, resolve alternate locations, generate the
   topology of every protein and nucleic acid chain. No loops were built; broken chains were
   generated as segments where crimm allows it.
2. **crimm-core** (`5a5c7bd`): read, pick a conformer, build the topology of everything in the
   entry, and compare the atoms with gemmi's reading of the same file.

The entries are those of an older mirror brought up to date. 65,961 newer entries were not in
it, so recent large cryo-EM structures are under-represented.

## crimm

Of the 198,774 entries with a polymer:

| Outcome | Entries | Share |
| --- | ---: | ---: |
| No exception, modified residues kept (`coerce=False`) | 159,495 | 80.2% |
| No exception, modified residues replaced (`coerce=True`) | 181,662 | 91.4% |
| The same, and no silent fault from the second table below | 146,262 | 73.6% |

Chains with a failure even with `coerce=True`:

| Chain type | Failed | Total | Share |
| --- | ---: | ---: | ---: |
| Polypeptide(L) | 17,939 | 704,911 | 2.5% |
| DNA | 4,919 | 25,988 | 18.9% |
| RNA | 6,334 | 17,683 | 35.8% |
| DNA/RNA hybrid, D-peptide, PNA, other | 742 | 742 | 100% |

### Failures that raise

An entry can have several causes. Shares are of all 198,800 entries.

| Entries | Share | Cause | Why it happens | Examples |
| ---: | ---: | --- | --- | --- |
| 31,777 | 15.98% | Residue not in the force field, `coerce=False` | Topology is a lookup of the residue name in the CHARMM files | 6HQV 6JY3 |
| 8,633 | 4.34% | The same with `coerce=True` | No parent residue to fall back on: UNK, D-amino acids, chromophores, many modified bases | 6UUC 7AF3 |
| 5,703 | 2.87% | Disulfide on a terminal cysteine | A disulfide is a patch, and a patched residue does not take a second one ([crimm #208](https://github.com/BrooksResearchGroup-UM/crimm/issues/208)) | 3AX2 1GCD |
| 4,655 | 2.34% | Broken nucleic acid chain | Segments are supported for proteins only | 6X43 2A2E |
| 1,043 | 0.52% | Terminal residue has too few atoms | Atoms are built from internal coordinates, which need three placed neighbours | 2P2S 4DMI |
| 451 | 0.23% | Trace-only chain (CA or P) | The same | 7V3I 4B03 |
| 378 | 0.19% | Polymer type not supported | One residue library is loaded per chain type | 1GTC 3O3G |
| 215 | 0.11% | Residue lookup shared between chains | Chains of one entity share one dictionary, so an insertion code or modified residue in one copy redirects lookups in another. 44 of these stop the parser | 4YFL 4V9R |
| 124 | 0.06% | Modified and unmodified form at one position | Both are kept as consecutive residues, so the backbone bond is sought between the wrong pair | 5L6U 3M8Z |
| 114 | 0.06% | Chain id too long for a segid | CHARMM's 4-character limit applies to the data model | 6NU2 5GM6 |
| 26 | 0.01% | Amino acid in a nucleic acid chain, or the reverse | One residue library per chain type | 1OB5 1HZS |
| 9 | <0.01% | Water listed twice | The parser requires atom names to be unique in a residue | 1XLB 5CPA |
| 8 | <0.01% | Shared or renamed hydrogen | Alternative residues with different hydrogens | 1B5N 2M7M |
| 21 | 0.01% | Others: 7 disulfides to a non-cysteine, 7 breaks without missing residues, 3 assembly expressions, 4 single cases | | 5HCV 6M9Z 2C0X |

**One failure spread to other entries.** When the terminal patch of a chain ending in ACE fails
(2NBL, 2N6H), the generator keeps a definition made by patching a patch. Every later structure
handled by that generator then fails, 1CRN included. This hit 267 entries of the survey; they
were run again with a new generator and are counted by their own result.

### Faults that raise nothing

These matter more: the user gets a structure and no sign that it is wrong.

| Entries | Share | Fault | Why it happens | Examples |
| ---: | ---: | --- | --- | --- |
| 23,851 | 12.00% | A covalent link to a polymer gets no bond | Only backbone and disulfide bonds have a representation. Glycans and covalent inhibitors come apart | 6HQV 5L6A |
| 14,005 | 7.04% | Modified residue rebuilt as its parent | `coerce=True`; phosphoserine becomes serine (7A53). MSE is not counted | 6JY3 1CWD |
| 5,941 | 2.99% | Assembly copies in the wrong place | See below | 4C82 2YYO |
| 2,063 | 1.04% | Bond made across a chain break | Residues with consecutive numbers are joined at any distance, 12 A in 4D2U | 4D2U 6FYY |
| 1,424 | 0.72% | Polymer chains missing from the assembly | The assembly table has several rows and not all are used | 3QWD 2RDL |
| 1,430 | 0.72% | Polymer chains missing without an assembly | The chain list is taken from the assembly even with `use_bio_assembly=False` | 6P5T 5SUR |
| 230 | 0.12% | Component name read as a number | Values are converted by appearance: component `010` becomes 10 | 6LU7 2AMQ |

Causes of the 5,941 wrong assemblies:

| Entries | Cause |
| ---: | --- |
| 3,868 | Rotation applied transposed: `coords @ matrix`, should be `coords @ matrix.T` (`MMCIFParser.py:433`) |
| 565 | Operator id used as a row number (`MMCIFParser.py:394`) |
| 633 | Both |
| 449 | Transposed, and only one of several rows used |
| 412 | Only one of several rows used |
| 14 | The deposited position is always kept, though the assembly does not include it |

The transposition is invisible for two-fold axes, the most common operators, because their
matrices are symmetric. It affects every other rotation: 3-, 4-, 5- and 6-fold axes, helices.
Replacing `@ matrix` by `@ matrix.T` takes 2YYO from 1,305 misplaced atoms to none.

## What follows for the design

Nearly every row above comes from one of six choices. Fixing rows one at a time would leave
the choices in place.

| Choice in crimm | Rows it causes | crimm-core |
| --- | --- | --- |
| Topology is a force-field lookup by residue name | not in the force field, coerced, unsupported polymer, mixed chain | Bonds come from the component dictionary; the force field is a later layer |
| Bonds are properties of residues and patches | lost links, terminal disulfide | One bond table; every covalent bond is a row |
| Behaviour depends on chain class | broken nucleic acids, hybrids, PNA | No chain classes; one backbone rule for every polymer |
| Mutable objects shared between owners | shared lookup, poisoned generator | Read-only tables; operations return new values |
| Position in a list means adjacency | bonds across breaks, two forms at one position | Adjacency is sequence position and distance; alternatives share a position |
| CIF values and CHARMM limits leak into the model | numeric names, segids, duplicate waters | Columns are typed by the dictionary; limits belong to adaptors |

Rebuilding atoms where fewer than three are placed is not solved by any of this. It needs a
decision from the user (drop the residue, or model it), so the proposed preparation layer
reports it.

## crimm-core on the same entries

| Check | Result |
| --- | --- |
| Entries read and given a topology | 198,800 of 198,800 |
| Atoms, residues | 1,708,832,300 and 236,471,506 |
| Entries that differ from gemmi's reading | 0 |
| First assembly agrees with gemmi | 198,777; the other 23 exceed 6 million atoms and were not compared |
| Residues without a definition | 0 |
| Bonds outside the backbone (`link`) | 228,568 in 28,103 entries |

What was compared: for the first model, chain, residue, atom, alternate location, numbering,
insertion code, element and coordinates of every atom; for later models, atom counts and
coordinate sums; for assemblies, atom counts and the mean and covariance of the coordinates.

What it reports instead of failing:

| Issue | Entries | Meaning |
| --- | ---: | --- |
| `conformer-mixed` | 1,742 | The chosen alternate location is absent for some atoms, so another was taken |
| `link-to-symmetry-copy` | 991 | The bond leaves the asymmetric unit |
| `disulfide-inferred` | 611 | Found by distance, not stated in the file |
| `atom-unexpected` | 589 | An atom its component does not define; mostly UNL, the unknown ligand |
| `models-differ` | 334 | Models have different atoms |
| `link-impossible` | 245 | A stated bond would break valence |
| `residue-alternative` | 237 | Two residues at one position; one was chosen |

**Is the graph right?** There is no reference for that, so three plausibility checks were made.

- *Impossible valence.* C or N with more than 4 heavy neighbours, or O with more than 2, occurs
  in 274 entries, always in a component with boron or metal atoms, such as carboranes, tungstates
  and the clusters of nitrogenase and photosystem II.
- *Bond lengths.* 1,587 entries have a stated disulfide over 2.6 A and 55 another such link; they
  are kept, because the depositors state them. 1,194 have a bond over 3 A inside a residue.
- *Missing bonds.* In every 60th entry, the pairs of organic heavy atoms within 1.75 A that the
  graph does not join were counted: about 1,580 among 26.8 million pairs. The examples read
  were clashes and distorted geometry, not missed chemistry, apart from a few: 8E56 has two
  residues at bonding distance although the sequence has an unobserved one between them, and 6IG1 and 3BL8 have plausible bonds that
  their files do not state.

## Speed

One core, best of several runs, files in the disk cache, milliseconds:

| Entry | Atoms | Read | gemmi | crimm | Topology with angles |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1CRN | 327 | 1.3 | 0.6 | 13 | 1.5 |
| 4HHB | 4,779 | 5.1 | 7.5 | 155 | 2.6 |
| 1FJG | 51,995 | 47 | 56 | 1,493 | 13 |
| 7ABG | 73,818 | 69 | 111 | 2,841 | 22 |

crimm's reader includes organizing work that the other two leave out. gemmi is faster on very
small files.
