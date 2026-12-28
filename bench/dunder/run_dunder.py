#!/usr/bin/env python3
"""Build & run bench/dunder (single-threaded kraft), save JSON, and compare vs rivals."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIVALS_JSON = HERE.parent / "rivals" / "results.json"
COMPARE_PY = HERE.parent / "compare.py"
OUT_JSON = HERE / "results_dunder.json"
DUNDER = shutil.which("dunder") or "dunder"


def build():
    cmd = [DUNDER, "build", "--symbols"]
    print(f"[cmd] {' '.join(cmd)}", file=sys.stderr)
    subprocess.run(cmd, cwd=HERE, check=True)


def run_bench(out_path: Path):
    exe = HERE / "build" / "arm64-macos" / "kraft-bench"
    if not exe.exists():
        candidates = sorted((HERE / "build").glob("*")) if (HERE / "build").exists() else []
        sys.exit(f"Built binary not found at {exe}; build/ contains: {candidates}")
    print(f"[cmd] {exe}", file=sys.stderr)
    proc = subprocess.run([str(exe)], check=True, text=True, capture_output=True)
    data = json.loads(proc.stdout)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"[ok] Wrote {out_path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-compare", action="store_true")
    args = ap.parse_args()

    if not args.no_build:
        build()
    run_bench(OUT_JSON)
    if not args.no_compare and COMPARE_PY.exists() and RIVALS_JSON.exists():
        subprocess.run([sys.executable, str(COMPARE_PY), str(OUT_JSON)], check=False)


if __name__ == "__main__":
    main()
