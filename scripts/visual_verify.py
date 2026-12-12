"""Dynamic Antigravity workflow for semantic visual verification of rusty-parahuman.

Exports the curated canary cast (`tests/visual_cast.json`) via `parahuman-cli`,
renders 2x2 high-resolution contact sheets (T-pose front, head/shoulders close-up,
mid-stride walk 3/4 front, walk 3/4 back) + optional side-by-side baseline
comparisons via `rusty-engine`'s `parahuman_proof` renderer, and fans out parallel
vision-critic subagents to identify real fitting/skinning/layering defects while
ignoring harmless shadow or sub-pixel drift.

Run via the Antigravity `run_workflow` tool:
    run_workflow(
        ScriptPath="/home/agent/dev/rusty-parahuman/scripts/visual_verify.py",
        Description="Visual verification of rusty-parahuman canary cast",
        Args={
            "only": "",              # optional comma-separated cast ids
            "context": "",           # optional note on intentional visual changes
            "model": "flash",        # vision critic model tier (default: flash)
            "batch_size": 2,         # characters per parallel critic
        },
    )
"""

import json
import os
import subprocess
from pathlib import Path

repo_root = Path(WORKSPACES[0]) if WORKSPACES else Path("/home/agent/dev/rusty-parahuman")
bundle_dir = Path(args.get("bundle_dir", str(repo_root / "data")))
baselines_root = Path(args.get("baselines_dir", "/home/agent/dev/parahuman-baselines"))
mode = (args.get("mode") or "baseline").strip().lower()
baselines_sheets_dir = (
    baselines_root / "sheets" if (baselines_root / "sheets").is_dir() else baselines_root
)
studio_ref_dir = baselines_root / "studio_ref"
default_clip = baselines_root / "clips/mixamo_walking.glb"
clip_pack = Path(args.get("clip_pack", str(default_clip))) if default_clip.exists() or args.get("clip_pack") else None
walk_time = float(args.get("walk_time", 0.42))
default_cast = (
    baselines_root / "visual_cast.json"
    if (baselines_root / "visual_cast.json").exists()
    else repo_root / "tests/visual_cast.json"
)
cast_path = Path(args.get("cast_path", str(default_cast)))
engine_dir = Path(args.get("engine_dir", "/home/agent/dev/rusty-engine"))
out_dir = Path(args.get("out_dir", str(repo_root / "target/visual-verify")))
only = (args.get("only") or "").strip()
context_note = (args.get("context") or "").strip()
critic_model = args.get("model") or "flash"
batch_size = max(1, int(args.get("batch_size", 2)))
tile = int(args.get("tile", 960))

glbs_dir = out_dir / "glbs"
sheets_dir = out_dir / "sheets"
glbs_dir.mkdir(parents=True, exist_ok=True)
sheets_dir.mkdir(parents=True, exist_ok=True)


def run_checked(cmd, cwd):
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.stdout.strip():
        for line in proc.stdout.strip().splitlines()[-12:]:
            log("  " + line)
    if proc.returncode != 0:
        if proc.stderr.strip():
            log("STDERR:\n" + proc.stderr.strip()[-2000:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


phase("Export canary cast GLBs")
cast_doc = json.loads(cast_path.read_text())
cast_entries = cast_doc["characters"]
if only:
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    cast_entries = [c for c in cast_entries if c["id"] in wanted]
if not cast_entries:
    raise RuntimeError(f"No matching cast entries in {cast_path} (only={only!r})")

cli_cmd = [
    "cargo",
    "run",
    "--release",
    "-p",
    "parahuman-cli",
    "--",
    "visual-cast",
    str(bundle_dir),
    str(glbs_dir),
    "--cast",
    str(cast_path),
]
if clip_pack and clip_pack.exists():
    cli_cmd.extend(["--clip-pack", str(clip_pack)])
if only:
    cli_cmd.extend(["--only", only])
run_checked(cli_cmd, cwd=repo_root)

phase("Render 2x2 proof sheets")
proof_bin = engine_dir / "target/release/examples/parahuman_proof"
proof_src = engine_dir / "rust/crates/render-wgpu/examples/parahuman_proof.rs"
if not proof_bin.exists() or (
    proof_src.exists() and proof_src.stat().st_mtime > proof_bin.stat().st_mtime
):
    run_checked(
        ["cargo", "build", "--release", "-p", "render-wgpu", "--example", "parahuman_proof"],
        cwd=engine_dir,
    )

# Resolve reference directory per mode:
# - "parity": compare against Asset Studio ground-truth renders (`studio_ref/`)
# - "baseline": compare against blessed Engine golden baselines (`sheets/`),
#   falling back to `studio_ref/` for any character without a blessed baseline.
ref_staging_dir = out_dir / "refs"
ref_staging_dir.mkdir(parents=True, exist_ok=True)
ref_kind_by_id = {}
for entry in cast_entries:
    cid = entry["id"]
    dst = ref_staging_dir / f"{cid}.png"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    chosen = None
    if mode == "parity":
        cand = studio_ref_dir / f"{cid}.png"
        if cand.exists():
            chosen = ("studio_ref", cand)
    else:
        cand_base = baselines_sheets_dir / f"{cid}.png"
        cand_studio = studio_ref_dir / f"{cid}.png"
        if cand_base.exists():
            chosen = ("baseline", cand_base)
        elif cand_studio.exists():
            chosen = ("studio_ref", cand_studio)
    if chosen is not None:
        ref_kind_by_id[cid] = chosen[0]
        dst.symlink_to(chosen[1])

render_cmd = [
    str(proof_bin),
    "--in",
    str(glbs_dir),
    "--out",
    str(sheets_dir),
    "--tile",
    str(tile),
    "--walk-time",
    str(walk_time),
]
if clip_pack and clip_pack.exists():
    render_cmd.extend(["--clip-pack", str(clip_pack)])
if ref_kind_by_id:
    render_cmd.extend(["--baselines", str(ref_staging_dir)])
if only:
    render_cmd.extend(["--only", only])
run_checked(render_cmd, cwd=engine_dir)

phase("Parallel vision-critic review")
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
                    "has_baseline": {"type": "boolean"},
                    "regression": {
                        "type": "string",
                        "enum": ["none", "minor", "major", "no_baseline"],
                    },
                    "defects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "quadrant": {
                                    "type": "string",
                                    "enum": [
                                        "tpose_front",
                                        "closeup",
                                        "walk_front",
                                        "walk_back",
                                        "multiple",
                                    ],
                                },
                                "region": {"type": "string"},
                                "severity": {"type": "string", "enum": ["minor", "major"]},
                                "description": {"type": "string"},
                            },
                            "required": ["quadrant", "region", "severity", "description"],
                        },
                    },
                    "summary": {"type": "string"},
                },
                "required": ["id", "verdict", "has_baseline", "regression", "defects", "summary"],
            },
        }
    },
    "required": ["results"],
}

batches = [cast_entries[i : i + batch_size] for i in range(0, len(cast_entries), batch_size)]


def build_critic_prompt(batch):
    items_desc = []
    for entry in batch:
        cid = entry["id"]
        sheet = sheets_dir / f"{cid}.png"
        cmp_img = sheets_dir / f"{cid}__compare.png"
        has_cmp = cmp_img.exists()
        block = [
            f"- **{cid}** (LOD: {entry.get('lod', 'medium')})",
            f"  - Focus: {entry.get('focus', '')}",
            f"  - Candidate contact sheet: `{sheet}`",
        ]
        if has_cmp:
            ref_kind = ref_kind_by_id.get(cid, "baseline")
            ref_label = (
                "Asset Studio Three.js ground-truth reference"
                if ref_kind == "studio_ref"
                else "blessed Engine golden baseline"
            )
            block.append(
                f"  - Side-by-side comparison (`LEFT = {ref_label}`, `RIGHT = rusty-parahuman + rusty-engine candidate`): `{cmp_img}`"
            )
        else:
            block.append("  - Reference: NONE (standalone defect inspection only)")
        items_desc.append("\n".join(block))

    intent_block = (
        f"\nIntentional change context from author (do not flag as regression if expected):\n{context_note}\n"
        if context_note
        else ""
    )

    return f"""You are a visual QA critic for `rusty-parahuman` 3D character assembly renders.
Your ONLY job is to read the PNG images listed below using `read_file` and return a structured visual verdict via `finish`. Do NOT run shell commands or edit any files.

Each candidate contact sheet is a 2x2 grid:
- Top-left (`tpose_front`): Rest T-pose front full body
- Top-right (`closeup`): Head & shoulders close-up (3/4 front)
- Bottom-left (`walk_front`): Mid-stride walk 3/4 front
- Bottom-right (`walk_back`): Mid-stride walk 3/4 back

When a `__compare.png` image is listed, also read it (`LEFT = reference`, `RIGHT = rusty-parahuman + rusty-engine candidate`).
- If `LEFT` is an **Asset Studio ground-truth reference**, focus your comparison on **Studio-vs-Engine parity gaps** (e.g. shifted/broken garment UVs or textures, mismatched sleeve/hem length, missing accessories, worse belt/wardrobe/cloak fit, or broken skinning in Engine compared to Studio) while ignoring expected renderer lighting/tone-mapping/shader differences between Three.js and wgpu.
- If `LEFT` is a **blessed Engine golden baseline**, focus on **regressions** compared to that Engine baseline.
{intent_block}
### Inspection Rubric (semantic vibe check — NOT pixel diffing)
IGNORE harmless differences:
- Minor shadow-edge movement, lighting/exposure noise, or sub-pixel silhouette jitter.
- Stylized low-poly faceting inherent to Low LOD.

FLAG as **major (`FAIL`)** any real structural or visual-consistency defect:
- **Skinning / Pose:** detached or drooping sleeves, stretched geometry spikes, limbs breaking out of clothing, garments failing to follow arms/legs/torso in T-pose or walk.
- **Layering / Poke-through:** inner shirt/tunic/armor/body noticeably poking through an outer coat, waistcoat, cloak, tabard, or apron; trousers clipping broadly through boots or tunic; belt buried or floating detached from waist.
- **Head / Hair / Headgear:** floating or sunken hair/hat/helmet; crown hair poking out through a hat (`tuck-crown` failure); hair still visible under a `hide` helmet; misaligned beard or eyes; neck gap.
- **Geometry / Materials:** inside-out faces, missing pieces/accessories expected by Focus, broken textures, or floating disconnected fragments.
- **Regression (when baseline exists):** any new poke-through, worse fit, broken skinning, missing piece, or unintended material/color shift compared to the left-side baseline.

FLAG as **minor (`WARN`)** small cosmetic blemishes that do not break the silhouette (e.g. tiny dark dots at boot toe tips, hairline seam slivers only at extreme pose). Use **`PASS`** when the character looks clean and consistent with no major defects or regressions.

### Characters to inspect
{chr(10).join(items_desc)}

Read every listed candidate sheet (and comparison image if present) with `read_file`, inspect carefully across all 4 quadrants, and call `finish` with one result entry per character."""


critic_outputs = await parallel(
    batches,
    lambda batch: agent(
        prompt=build_critic_prompt(batch),
        schema=CRITIC_SCHEMA,
        role=f"Visual Critic ({', '.join(c['id'] for c in batch)})",
        type_name="self",
        model=critic_model,
    ),
)

phase("Aggregate verdicts")
all_results = []
for out in critic_outputs:
    all_results.extend(out["results"])

counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
for r in all_results:
    counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

report = {
    "schema": "parahuman-visual-verify/1",
    "bundle_dir": str(bundle_dir),
    "baselines_dir": str(baselines_sheets_dir),
    "sheets_dir": str(sheets_dir),
    "model": critic_model,
    "counts": counts,
    "results": all_results,
}
report_json_path = out_dir / "report.json"
report_json_path.write_text(json.dumps(report, indent=2) + "\n")

lines = [
    f"# Parahuman Visual Verification ({counts['PASS']} PASS / {counts['WARN']} WARN / {counts['FAIL']} FAIL)",
    "",
    "| Character | Verdict | Regression | Summary |",
    "| :--- | :--- | :--- | :--- |",
]
flagged_paths = []
all_sheet_paths = []
for r in all_results:
    cid = r["id"]
    sheet = sheets_dir / f"{cid}.png"
    cmp_img = sheets_dir / f"{cid}__compare.png"
    all_sheet_paths.append(str(sheet))
    if r["verdict"] != "PASS":
        flagged_paths.append(str(cmp_img if cmp_img.exists() else sheet))
    summary = r["summary"].replace("|", "\\|")
    lines.append(f"| `{cid}` | **{r['verdict']}** | `{r['regression']}` | {summary} |")
    for d in r["defects"]:
        lines.append(
            f"| | `{d['severity']}` ({d['quadrant']}) | `{d['region']}` | {d['description'].replace('|', '\\\\|')} |"
        )

lines.extend(
    [
        "",
        f"- Report JSON: `{report_json_path}`",
        f"- Contact sheets dir: `{sheets_dir}`",
    ]
)
if flagged_paths:
    lines.append("- Flagged proofs:")
    for p in flagged_paths:
        lines.append(f"  - `{p}`")

report_md = "\n".join(lines) + "\n"
(out_dir / "report.md").write_text(report_md)
print(report_md)
