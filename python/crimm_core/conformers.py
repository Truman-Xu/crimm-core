"""Reduce alternate locations to a single conformer."""

import dataclasses

import numpy as np

from .columns import dense
from .components import ComponentLibrary
from .errors import Issue
from .structure import Structure


def select_conformer(structure: Structure, altloc: str = "occupancy") -> Structure:
    """Keep one location for every atom and one residue at every sequence position.

    Parameters
    ----------
    altloc
        "occupancy" keeps the label with the highest occupancy, "first" the first label in
        alphabetical order, and any other value that label where it exists.

    Notes
    -----
    Bonded neighbours that are disordered together get the same label: the choice is made
    once for each unbroken run of polymer residues that share labels. An atom without the
    chosen label keeps its best other one, reported as the issue "conformer-mixed". Where
    a position holds alternative residues (a mixture in the crystal), one is kept, with the
    atoms the file lists only once because all alternatives share them.
    """
    s = structure
    atoms, residues = s.atoms, s.residues
    polymer = residues.seq_id > 0
    site, _ = dense(
        residues.chain,
        residues.seq_id,
        np.where(polymer, 0, residues.auth_seq_id),
        np.where(polymer, 0, dense(np.unique(residues.ins_code, return_inverse=True)[1])[0]),
        # outside polymers different components at one number are neighbours, not alternatives
        np.where(polymer, 0, 1 + np.unique(residues.name, return_inverse=True)[1]),
    )
    n_sites = int(site.max()) + 1
    if not s.has_altlocs and n_sites == len(residues):
        return s

    labels, label = np.unique(atoms.altloc, return_inverse=True)  # "" sorts first
    labelled = atoms.altloc != ""
    atom_site = site[atoms.residue]
    weight = _site_label_weight(atom_site[labelled], label[labelled], atoms.occupancy[labelled])
    chosen = _choose_labels(weight, labels, altloc, n_sites, site, residues)

    # the residue kept at each site: the one with most atoms under the chosen label
    has_label = labelled & (label == chosen[atom_site])
    votes = np.bincount(atoms.residue[has_label], minlength=len(residues))
    order = np.lexsort((np.arange(len(residues)), -votes, site))
    kept_residue = order[np.r_[True, np.diff(site[order]) != 0]]  # by site

    target = kept_residue[atom_site]
    stays = atoms.residue == target
    shared = np.flatnonzero(~stays & ~labelled)
    stays[shared[_belongs(s, shared, target[shared])]] = True

    # of the atoms with one name in one residue: unlabelled, chosen label, most occupied
    rank = np.where(labelled, np.where(has_label, 2.0, np.minimum(atoms.occupancy, 1.0)), 3.0)
    name = np.unique(atoms.name, return_inverse=True)[1]
    rows = np.flatnonzero(stays)
    rows = rows[np.lexsort((rows, -rank[rows], name[rows], target[rows]))]
    best = np.r_[True, (np.diff(target[rows]) != 0) | (np.diff(name[rows]) != 0)]
    rows = np.sort(rows[best])

    issues = []
    n_mixed = int((rank[rows] < 2).sum())
    if n_mixed:
        issues.append(Issue("conformer-mixed", "atoms without the chosen altloc label", n_mixed))
    n_dropped = len(residues) - n_sites
    if n_dropped:
        issues.append(Issue("residue-alternative", "alternative residues left out", n_dropped))
    # reorder when shared atoms moved to a residue further on, then drop the rest
    moved = dataclasses.replace(
        s, atoms=atoms.replace(residue=target, altloc=np.full(len(atoms), ""))
    )
    return moved[rows].with_issues(*issues)


def _site_label_weight(site, label, occupancy):
    """(site, label, mean occupancy) of every label found at every site."""
    pair, first = dense(site, label)
    count = np.bincount(pair)
    mean = np.bincount(pair, weights=occupancy) / np.maximum(count, 1)
    return site[first], label[first], mean


def _choose_labels(weight, labels, altloc, n_sites, site, residues) -> np.ndarray:
    """The label code chosen for each site; -1 where nothing is labelled."""
    w_site, w_label, w_mean = weight
    run = _runs(w_site, w_label, n_sites, site, residues)[w_site]
    if altloc == "occupancy":
        # labels compete by their occupancy over the whole run
        pair, _ = dense(run, w_label)
        score = np.bincount(pair, weights=w_mean)[pair]
    elif altloc == "first":
        score = -w_label.astype(float)
    else:
        score = (labels[w_label] == altloc) * 2.0 + w_mean
    chosen = np.full(n_sites, -1)
    order = np.lexsort((-w_label, np.round(score, 6), w_site))  # the best comes last
    chosen[w_site[order]] = w_label[order]
    return chosen


def _runs(w_site, w_label, n_sites, site, residues) -> np.ndarray:
    """Number the runs of consecutive polymer sites whose label sets overlap."""
    first_residue = np.empty(n_sites, np.int64)
    first_residue[site[::-1]] = np.arange(len(site))[::-1]
    chain, seq_id = residues.chain[first_residue], residues.seq_id[first_residue]
    pairs = set(zip(w_site.tolist(), w_label.tolist(), strict=True))
    follows = np.zeros(n_sites, bool)
    candidates = np.flatnonzero(
        (chain[1:] == chain[:-1]) & (seq_id[:-1] > 0) & (seq_id[1:] == seq_id[:-1] + 1)
    )
    adjacent = set((candidates + 1).tolist())
    for here, code in pairs:
        if here in adjacent and (here - 1, code) in pairs:
            follows[here] = True
    return np.cumsum(~follows)


def _belongs(s: Structure, atoms, targets) -> np.ndarray:
    """Whether each atom's name is part of the component of its target residue."""
    if len(atoms) == 0:
        return np.empty(0, bool)
    names = np.unique(s.residues.name[targets])
    library = s.components | ComponentLibrary.ccd().take(
        [i for i in ComponentLibrary.ccd().find(names) if i >= 0]
    )
    known = set(
        zip(
            library.entries.name[library.atoms.component].tolist(),
            library.atoms.name.tolist(),
            strict=True,
        )
    )
    pairs = zip(s.residues.name[targets].tolist(), s.atoms.name[atoms].tolist(), strict=True)
    return np.array([pair in known for pair in pairs], bool)
