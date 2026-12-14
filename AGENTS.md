# rusty-parahuman

`parahuman-core` turns a `parahuman-data/1` bundle and a `parahuman/1` recipe
into a fitted, skinned character: mesh, wardrobe, face, skin texture and GLB.
This repository is the only home of that code. It must not become a
renderer, a second copy of Asset Studio's authoring tools, or a place where
character data is committed.

Den guidance: run `den-tool den get_agent_guidance --project-id _global` and
read `_global/den-operating-contract` before task work. Tasks for this
repository are filed in the Den project `asset-studio`.

Refer to Patch by name in docs, comments, commit messages and task notes.

## Who owns what

- **Asset Studio** (`/home/agent/dev/asset-studio`) authors and exports the
  bundle (`studio export-parahuman-data`) and is the reference for how a
  character should look. A fit here follows Asset Studio's; name the source
  function you ported in the doc comment and say where you depart from it.
- **This repository** owns the bundle reader, the recipe, the builder and
  [the contract](docs/CONTRACT.md). `parahuman-cli` is the tool boundary:
  verification, inspection and benchmarks live there.
- **Rusty Engine** (`/home/agent/dev/rusty-engine`) consumes `parahuman-core`
  as a git dependency pinned to a commit, with `default-features = false`.
  Its `Characters` service owns resources, materials, threads and drawing.
  The Engine never carries a copy of this code. A change the Engine needs is
  made here and then taken by moving the pin.

## Runtime content is trusted

Everything `parahuman-core` reads at runtime comes from Asset Studio's export
or from the product: bundles, recipes, wardrobe GLBs, textures. Patch's rule
for all Engine and product runtime content applies here.

- No validation, hashing or integrity check on a runtime path. Checks belong
  at a tool boundary: `parahuman verify` (the `verify` feature, which alone
  may depend on `sha2`), Asset Studio's export, or a test.
- Return an error only where going on would crash or cannot produce a
  character: a file the build needs is missing, a buffer is shorter than an
  index into it. Anything else that merely looks wrong is taken as written.
  If it should be seen, hand it to the caller as a warning; do not refuse.
- Never decide what something is from its first bytes. Take the type the
  data declares: a glTF image's `mimeType`, a catalog field, a manifest
  entry.
- No silent substitutes either. Dropping a texture, or falling back to a
  made-up value without telling the caller, hides the problem a warning
  would show.
- A cache key or identity is a name, not a proof. Build it from the fields
  that distinguish the thing. Do not add a hash to make one.

## Keeping it small

- Handle what exported bundles contain. Before adding support for a shape of
  data (node transforms, another primitive mode, another container), find it
  in a real export; if it is not there, the exporter keeps it out.
- A mechanism needs a concrete failure or a required behavior, and the
  smallest remedy for it. Existing code or a task brief asking for it is not
  that reason: check the bundle, and ask Patch when the reason is not
  concrete.
- Prefer an established crate to hand-written format parsing when the
  Engine's lock file already carries it. Otherwise keep the embedded
  dependency set at `flate2`, `png`, `serde` and `serde_json`.
- Keep doc comments that say what a function does and what it was ported
  from. Do not strip them when editing nearby.

## The Engine seam

- The embedded build is `--no-default-features`: bytes in, bytes and plain
  data out, no `std::fs`, no threads, no globals. `fs`, `verify` and
  `synthetic` are opt-in features.
- What a consumer needs to know about a built character (bounds, the
  material table and which piece each slot is, joints, morph target names)
  is returned by the builder. A consumer must not have to re-derive it from
  how the GLB happens to be written.
- A change to the GLB's layout, the joint list, the material order or a
  public type is a change for the Engine. Say so in the commit message and in
  `docs/CONTRACT.md`, and check the Engine against the new commit with a real
  bundle before its pin moves: Engine CI only sees the synthetic bundle.
- When moving the Engine's `parahuman-core` pin, run
  `cargo +stable update -p parahuman-core` (not an older default toolchain) and
  verify `git diff Cargo.lock` only touches `parahuman-core` — older Cargo
  resolvers can silently downgrade `syn 3.0.9` on Windows-only DLSS crates
  (`bindgen 0.73.2`) and break `rusty-windows-pairs.service` while Linux CI
  stays green.

## Character data

- `data/` is a local export and is never committed. No exported character
  bytes go into this repository or into rusty-engine.
- Tests that must run everywhere use the `synthetic` feature's in-memory
  bundle. Tests against `data/` skip when it is absent.
- The synthetic figure has eye joints, soft-capable tunic and cloak shells
  and a `skirt:long` shell with both UV sets, but no face or real wardrobe.
  `synthetic::overlay_files()` is a `parahuman-overlay/1` pack for it: a
  `tuck-crown` hat, tintable hair, a v2 tunic texture, a v1 skirt texture
  and an iris override. A change to
  fitting, faces, morphs, garments or wardrobe is checked visually on a real
  export before it is called done using the `parahuman-visual-verify` skill
  (`.agents/skills/parahuman-visual-verify/SKILL.md`), which exports the curated
  canary cast (`tests/visual_cast.json` via `parahuman visual-cast`), renders
  2×2 proof sheets with `rusty-engine`'s `parahuman_proof` renderer, and runs
  parallel vision-critic subagents against blessed golden baselines in
  `/home/agent/dev/parahuman-baselines/`.

## Workflow, tasks & git

All repositories on this machine are Patch's solo repos. Err on the side of
clean working trees with code pushed rather than asking permission to commit
or push.

- **Den tasks:** When starting a task, immediately set its status to
  `in_progress`. Record progress, findings, and handoff notes as task messages
  on the task. When the work is finished, run the checks below, commit on
  `main` with `(#<task id>)` in the subject, push, and submit the task for
  review with the check name `verify` automatically (no need to ask Patch to
  okay committing, pushing, or submitting).
- **Ad-hoc / non-task work:** Even outside a formal Den task, commit and push
  any finished work on this repo (or sibling repos you edited) before ending a
  turn or reaching out for input.

## Before review

CI runs these on every push; run them first.

```bash
cargo fmt --all -- --check
```

```bash
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

```bash
cargo test --workspace
```

```bash
cargo test -p parahuman-core --no-default-features --features synthetic
```

```bash
cargo check -p parahuman-core --no-default-features
```

With a local export, also run:

```bash
cargo run --release -p parahuman-cli -- verify ./data
```

Commit on `main` with `(#<task id>)` in the subject, push, and submit the
task for review with the check name `verify`.
