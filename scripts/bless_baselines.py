#!/usr/bin/env python3
"""Promote verified parahuman contact sheets to the out-of-repo golden baselines directory.

Usage:
    python3 scripts/bless_baselines.py [--sheets target/visual-verify/sheets] \
        [--baselines /home/agent/dev/parahuman-baselines] [--only id1,id2]
"""

import argparse
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path


def git_head(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", default=str(repo / "target/visual-verify/sheets"))
    ap.add_argument("--baselines", default="/home/agent/dev/parahuman-baselines")
    ap.add_argument("--only", default="", help="Comma-separated cast ids (default: all)")
    ap.add_argument("--note", default="", help="Optional note recorded in baselines.json")
    ns = ap.parse_args()

    sheets_dir = Path(ns.sheets)
    base_dir = Path(ns.baselines)
    base_sheets_dir = base_dir / "sheets"
    base_sheets_dir.mkdir(parents=True, exist_ok=True)

    wanted = {s.strip() for s in ns.only.split(",") if s.strip()} if ns.only else None
    manifest_path = base_dir / "baselines.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"schema": "parahuman-visual-baselines/1", "entries": {}}
    )

    commit = git_head(repo)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    garments_pack = repo / "data/packs/garments.aspack"
    garments_size = garments_pack.stat().st_size if garments_pack.exists() else None

    blessed = []
    for png in sorted(sheets_dir.glob("*.png")):
        if png.stem.endswith("__compare"):
            continue
        cid = png.stem
        if wanted is not None and cid not in wanted:
            continue
        dst = base_sheets_dir / png.name
        shutil.copy2(png, dst)
        manifest["entries"][cid] = {
            "file": f"sheets/{png.name}",
            "commit": commit,
            "blessed_at": now,
            "garments_pack_bytes": garments_size,
            "note": ns.note,
        }
        blessed.append(cid)

    manifest["updated_at"] = now
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Blessed {len(blessed)} baseline(s) in {base_sheets_dir}: {', '.join(blessed)}")


if __name__ == "__main__":
    main()
