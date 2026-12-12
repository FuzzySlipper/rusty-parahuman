---
name: parahuman-visual-verify
description: >-
  Run semantic visual verification on rusty-parahuman's curated canary cast
  (`tests/visual_cast.json`) using headless rusty-engine 2x2 contact sheets and
  parallel vision-critic subagents, comparing against blessed golden baselines
  in `/home/agent/dev/parahuman-baselines`. Use before review on any commit
  touching fitting, morphs, skinning, garments, wardrobe, faces, or eyes, or
  after re-exporting `./data`.
---

# Parahuman Visual Verification

Semantic visual verification catches real anatomy, skinning, and layering defects
(detached sleeves, inner shirts poking through coats/waistcoats/cloaks, floating
hair/hats, crown hair clipping, broken morphs) without the false positives of
brittle pixel-diff checks.

## Prerequisites

- Local export bundle present at `./data` (never committed).
- Sibling `rusty-engine` checkout at `/home/agent/dev/rusty-engine` containing
  `examples/parahuman_proof.rs`.
- Out-of-repo baselines repo at `/home/agent/dev/parahuman-baselines/`
  (`FuzzySlipper/parahuman-baselines`, private):
  - `characters/` — 25 authored textured Amiga demo characters
  - `visual_cast.json` — curated 10-character textured canary cast
  - `clips/mixamo_walking.glb` — verified Mixamo Walking animation clip
  - `studio_ref/` — ground-truth Asset Studio Three.js reference sheets
    (regenerated via `python3 /home/agent/dev/asset-studio/scripts/render_studio_refs.py`)
  - `sheets/` — blessed golden `rusty-engine` sheets (promoted via `bless_baselines.py`)
  Falls back to `tests/visual_cast.json` when `parahuman-baselines` is absent.

## Procedure

1. **Run the parallel vision-critic workflow** via `run_workflow`:

   ```python
   run_workflow(
       ScriptPath="/home/agent/dev/rusty-parahuman/scripts/visual_verify.py",
       Description="Visual verification of rusty-parahuman canary cast",
       Args={
           "model": "flash",       # fast vision critic (Hydrogen/Medium tier)
           "batch_size": 2,        # 2 cast members per parallel critic
           "mode": "baseline",     # "baseline" (Engine goldens, fallback studio_ref) or "parity" (always vs studio_ref)
           # Optional:
           # "only": "02_amiga_mercenary,06_amiga_wizard_robe",
           # "context": "Short note describing intentional visual changes",
       },
   )
   ```

   This automatically:
   - Exports the canary cast GLBs fitted to `mixamo_walking.glb` via
     `parahuman visual-cast ./data target/visual-verify/glbs --clip-pack ...`.
   - Renders 2×2 contact sheets (`T-pose front`, `head/shoulders close-up`,
     `Mixamo walk 3/4 front`, `Mixamo walk 3/4 back`) plus side-by-side
     `*__compare.png` sheets (`LEFT = blessed baseline or Studio reference`,
     `RIGHT = Engine candidate`).
   - Fans out parallel vision-critic subagents to return structured
     `PASS` / `WARN` / `FAIL` verdicts and writes `target/visual-verify/report.{md,json}`.

2. **Publish proofs to Art Proof Viewer** (`art-proof-viewer_viewer::open_proofs`):
   - If any characters returned `FAIL` or `WARN`, open their flagged sheets
     (or `*__compare.png` when baselines exist) so Patch can inspect them directly.
   - For major visual commits or initial baseline creation, open the full batch
     from `target/visual-verify/sheets/` (excluding `*__compare.png` unless
     comparing).
   - Always include the returned sidecar pill in chat and link the feed URL in
     the Den review summary.

3. **Resolve or document defects:**
   - Fix any `FAIL` caused by `rusty-parahuman` before submitting for review.
   - If a defect originates in Asset Studio's exported bundle (`./data`), note the
     exact Asset Studio source file/line clearly for Patch instead of adding a
     fragile runtime workaround in `parahuman-core`.

4. **Bless golden baselines (only after Patch approves):**
   ```bash
   python3 scripts/bless_baselines.py --note "Approved <short reason>"
   ```
   Use `--only <id1,id2>` to update individual cast members without touching
   other blessed baselines. Never commit rendered PNGs or baselines to git.
