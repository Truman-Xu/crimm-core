# Working on crimm-core

crimm-core prepares any biomolecular structure for simulation, docking and machine learning. It
has two kinds of reader: programs, which want arrays, and people, who must be able to check a
script by reading it. crimm's own rules do not apply here; these do.

Read [docs/DESIGN.md](docs/DESIGN.md) first, then [study/README.md](study/README.md) for the work
in progress. [docs/architecture.html](docs/architecture.html) shows how the modules connect.

## What you may decide

Agents develop this package on their own: design, code, tests, refactoring, and pushing to
`main`. Ask the owner before:

- releasing a package, or changing the licence or the visibility of the repository;
- adding a required dependency (now: NumPy only) or a service that must stay online;
- fixing the names of the public procedures, and passing a checkpoint of the study;
- changing anything in another repository. A crimm bug becomes a crimm issue, not a workaround
  here.

## Evidence

1. **Measure before claiming.** A number in a document, commit or reply comes from a run, and the
   script that made it is in `study/` or `tools/`.
2. **Compare with something independent**: gemmi for reading, CHARMM and OpenMM for energies, the
   deposited coordinates for rebuilt atoms. Our own output is not a reference.
3. **A bug gets a test that fails without the fix**, on the smallest real entry that shows it.
   Then look for the same mistake elsewhere, and rerun the audit on entries not used before.
4. **Leave the unseen entries alone.** Those marked `unseen` in `study/entries.csv` are run once,
   at the end. Looking at them earlier spoils them.
5. **Report failures as found**, with counts and what was left out. "Loads" is not "correct".

## Code

- **Layers import downwards only**; `tests/test_layers.py` checks it. Layers 1 to 4 know no force
  field and no other program.
- **Tables are read-only NumPy columns and operations return new values.** No hidden state, no
  objects per atom. Python loops over atoms belong in adaptors or in Rust.
- **Rust only where a profile shows a Python loop dominating.** What a scientist may want to read
  or change stays in Python.
- **Never silent.** Raise an error that names a remedy, or record an `Issue`. No bare `except`,
  no fallback that the caller cannot see.
- **Choices are arguments with a stated default**, and end up in the report.
- **The core installs quickly and conflicts with nothing.** `pip install crimm-core` gives working
  essentials with NumPy alone. The Rust part compiles in under 30 s on one core of a CPU from
  2020, dependencies included; measure before adding a crate. Anything heavier is optional.
- **Optional packages are imported inside the function** that needs them, and live in an extra.
- **Reproducible**: seeds are explicit, bundled data has the script that built it, and a result
  that used the network records what it got.
- The package is young: change an interface when a better one is found, and update the tests,
  notebook and documents in the same commit. Keep no aliases for old names.

## Names

- A procedure is a verb phrase that a structural biologist would say: `build_missing_loops`, not
  `run_loop_modeller`. One call is one scientific decision.
- No force-field codes in general functions (`CT3`, `HSD`). They belong to the adaptor of the
  program that uses them, where its experienced users expect them.
- Units, defaults and what is *not* done go in the docstring. Comments say why, not what.

## Before pushing

```bash
ruff check . && ruff format --check .
cargo fmt --check && cargo clippy --no-default-features -- -D warnings
cargo test --no-default-features
pytest
python tools/build_architecture.py  # if modules, tables or signatures changed
```

- One concern per commit, with the reason in the message. Pull before you push; never rewrite
  `main`. Use a branch for work that leaves `main` broken for longer than one commit, or when
  another agent works on the same files.
- End the message with a `Co-Authored-By:` line naming the model. No names or session notes in
  files.
- CI must be green. If it is not, that is the next task.
- `examples/tour.ipynb` is committed without outputs. The owner experiments in it: do not commit
  or overwrite changes you did not make.
- The repository is public: no paths, host names, accounts, unpublished data or other private
  projects, and nothing of CHARMM or the CGenFF program, which are licensed.

## Where things are written down

| What | Where |
| --- | --- |
| How it works and why | `docs/DESIGN.md` |
| What was measured on the archive | `docs/SURVEY.md` |
| The current plan, its state and results | `study/README.md` |
| Bugs, ideas and open questions | GitHub issues |
| What was done | the commit history; keep no activity log |
