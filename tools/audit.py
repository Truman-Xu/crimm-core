"""Check crimm_core against gemmi's independent reading (docs/SURVEY.md).

    python tools/audit.py <file.cif> ...

Prints one JSON record per file. Needs gemmi.
"""

import collections
import json
import sys
import time
import traceback
from pathlib import Path

import crimm_core as cc
import gemmi
import numpy as np


def column(table, i):
    return np.array([gemmi.cif.as_string(v) for v in table.column(i)])


def compare_atoms(s, path):
    """The number of atom_site rows whose content differs from what the reader made of it."""
    block = gemmi.cif.read(path).sole_block()
    names = [
        "id",
        "label_asym_id",
        "label_comp_id",
        "label_atom_id",
        "label_alt_id",
        "label_seq_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "type_symbol",
        "pdbx_PDB_model_num",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]
    table = block.find("_atom_site.", names)
    columns = [column(table, i) for i in range(len(names))]
    model = columns[9]
    first_seen = list(dict.fromkeys(model.tolist()))
    a, r = s.atoms, s.residues
    residue = a.residue
    # rows of the first model are found by serial number, which is unique in the archive
    here = model == first_seen[0]
    serial = columns[0][here].astype(np.int64)
    order, mine = np.argsort(serial), np.argsort(a.serial, kind="stable")
    mine = mine[np.isin(a.serial[mine], serial)]
    if len(order) != len(mine):
        return {"rows_first_model": [int(here.sum()), len(mine)]}
    ours = [
        s.chains.id[r.chain[residue]],
        r.name[residue],
        a.name,
        a.altloc,
        r.seq_id[residue],
        r.auth_seq_id[residue],
        r.ins_code[residue],
        np.char.upper(a.element),
    ]
    out = {}
    for name, theirs, own in zip(names[1:9], columns[1:9], ours, strict=True):
        theirs = theirs[here][order]
        if own.dtype.kind == "i":
            theirs = np.where(theirs == "", "0", theirs).astype(np.int64)
        if name == "type_symbol":
            theirs = np.char.upper(theirs)
        n = int((theirs != own[mine]).sum())
        if n:
            out[name] = n
    xyz = np.stack([c.astype(float) for c in columns[10:]], axis=1)
    if (np.abs(xyz[here][order] - s.xyz[0][mine]) > 1e-9).any():
        out["xyz"] = 1
    if len(first_seen) != s.n_models:
        out["models"] = [len(first_seen), s.n_models]
    for i, m in enumerate(first_seen[1:], 1):
        theirs = xyz[model == m]
        own = s.xyz[i][~np.isnan(s.xyz[i][:, 0])]
        if len(theirs) != len(own) or np.abs(theirs.sum(0) - own.sum(0)).max() > 1e-3:
            out["later_models"] = out.get("later_models", 0) + 1
    return out


def moments(xyz):
    return np.concatenate([xyz.mean(0), np.cov(xyz.T).ravel()])


def compare_assembly(s, path, limit=400_000):
    if not s.assemblies:
        return {"none": True}
    single = s.model(0) if s.n_models > 1 else s
    size = sum(
        int(single.mask(chain=ids).sum()) * len(rot) for ids, rot, _ in s.assemblies[0].generators
    )
    if size > limit or size == 0:
        return {"skipped": size}
    ours = single.assembly(s.assemblies[0].id)
    st = gemmi.read_structure(path)
    theirs = gemmi.make_assembly(st.assemblies[0], st[0], gemmi.HowToNameCopiedChain.Short)
    pos = np.array([x.atom.pos.tolist() for x in theirs.all()])
    if len(pos) != len(ours):
        return {"count": [len(pos), len(ours)]}
    if len(pos) > 1 and np.abs(moments(pos) - moments(ours.xyz[0])).max() > 0.05:
        return {"moments": float(np.abs(moments(pos) - moments(ours.xyz[0])).max())}
    return {}


def topology_facts(s, t):
    out = collections.Counter()
    b, xyz, element = t.bonds, s.xyz[0], s.atoms.element
    length = np.linalg.norm(xyz[b.a] - xyz[b.b], axis=1)
    for kind in ("component", "hydrogen", "backbone", "disulfide", "link"):
        mine = b.kind == kind
        out[f"bonds_{kind}"] = int(mine.sum())
        limit = 3.0 if kind == "component" else 2.6
        out[f"long_{kind}"] = int((length[mine] > limit).sum())
        out[f"short_{kind}"] = int((length[mine] < 0.6).sum())
    out["breaks_unobserved"] = int((t.breaks.unobserved > 0).sum())
    near = t.breaks.unobserved == 0
    out["breaks_no_atoms"] = int((near & np.isnan(t.breaks.distance)).sum())
    far = t.breaks.distance[near & ~np.isnan(t.breaks.distance)]
    out["breaks_far"] = len(far)
    heavy = ~np.isin(element, ("H", "D"))
    degree = np.bincount(np.concatenate([b.a, b.b]), minlength=len(s))
    hd = np.bincount(np.concatenate([b.a[heavy[b.b]], b.b[heavy[b.a]]]), minlength=len(s))
    for symbol, most in (("C", 4), ("N", 4), ("O", 2)):
        out[f"overbonded_{symbol}"] = int((hd[element == symbol] > most).sum())
    alone = np.bincount(s.atoms.residue)[s.atoms.residue] > 1
    out["isolated_in_residue"] = int((alone & (degree == 0) & heavy).sum())
    out["missing_heavy"] = len(t.missing)
    out["missing_residues"] = len(np.unique(t.missing.residue))
    out["undefined_residues"] = len(t.undefined)
    out["unexpected_atoms"] = len(t.unexpected)
    out["contacts"] = len(t.contacts)
    record = {k: v for k, v in out.items() if v}
    record["undefined_names"] = np.unique(s.residues.name[t.undefined]).tolist()[:10]
    record["unexpected_names"] = sorted(
        {f"{s.residues.name[s.atoms.residue[a]]}:{s.atoms.name[a]}" for a in t.unexpected[:200]}
    )[:8]
    record["far"] = np.round(far[:20], 2).tolist()
    return record


def survey(path, entry):
    record = {"id": entry, "stage": "read"}
    try:
        t0 = time.perf_counter()
        s = cc.read(path)
        t1 = time.perf_counter()
        record["stage"] = "conformer"
        c = (s.model(0) if s.n_models > 1 else s).conformer()
        t2 = time.perf_counter()
        record["stage"] = "topology"
        top = c.topology()
        assert len(top.angles) >= 0 and len(top.molecules) == len(c)  # computed on demand
        t3 = time.perf_counter()
        record.update(t_read=t1 - t0, t_conformer=t2 - t1, t_topology=t3 - t2)
        record.update(
            n_atoms=len(s),
            n_models=s.n_models,
            n_residues=len(s.residues),
            kinds=dict(collections.Counter(s.entities.kind[s.chains.entity].tolist())),
        )
        record["issues"] = {i.code: i.count for i in (*c.issues, *top.issues)}
        record["stage"] = "conformer-check"
        pair = np.stack([c.atoms.residue, np.unique(c.atoms.name, return_inverse=True)[1]])
        record["duplicate_names"] = int(len(c) - np.unique(pair, axis=1).shape[1])
        polymer = c.residues.seq_id > 0
        where = np.stack([c.residues.chain[polymer], c.residues.seq_id[polymer]])
        record["duplicate_positions"] = int(where.shape[1] - np.unique(where, axis=1).shape[1])
        record["topology"] = topology_facts(c, top)
        record["stage"] = "compare"
        record["differences"] = compare_atoms(s, path)
        record["stage"] = "assembly"
        record["assembly"] = compare_assembly(s, path)
        record["stage"] = "done"
    except Exception as exc:
        f = traceback.extract_tb(exc.__traceback__)[-1]
        place = f"{Path(f.filename).name}:{f.lineno}"
        record["error"] = f"{type(exc).__name__} {place}: {exc}"[:400]
    return record


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(survey(path, Path(path).name.split(".")[0])))
