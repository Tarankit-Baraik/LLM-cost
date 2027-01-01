"""Rebuilds everything: python -m src.pipeline [--retune] [--from STEP]

Finished downloads, embeddings and tuning files are reused. --retune runs the hyperparameter search again.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from .config import ARTIFACTS, CACHE, ROOT, SEED

STEPS = {
    "audit": ["src.evaluation.audit"],            # version 1: downloads votes and WildChat, scores every policy
    "replay": ["src.evaluation.replay"],          # version 1: prices and retirements
    "report": ["src.evaluation.report"],          # version 1: docs/index.html
    "diagnostics": ["src.data.diagnostics"],
    "tune": ["src.models.train", "tune"],
    "fit": ["src.models.train", "fit"],
    "analysis": ["src.evaluation.analysis"],
    "router": ["src.evaluation.router"],
    "current": ["src.evaluation.current"],
    "votes_2026": ["src.evaluation.votes_2026"],
    "export": ["src.models.export"],
    "insights": ["src.evaluation.insights"],      # after export: reads the router's table
}


def run_info():
    v = pd.read_parquet(CACHE / "votes.parquet", columns=["ts"])
    # The ID of the src/ folder, not of a commit: it depends on the code alone, so it survives a history rewrite.
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD:src"], cwd=ROOT, capture_output=True, text=True)
    (ARTIFACTS / "run_info.json").write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "code": git.stdout.strip() or "unknown", "seed": SEED,
        "votes": len(v), "votes_from": str(v.ts.min().date()), "votes_to": str(v.ts.max().date())}, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retune", action="store_true")
    p.add_argument("--from", dest="start", choices=STEPS, default="audit")
    a = p.parse_args()
    if a.retune:
        for f in (ARTIFACTS / "tuning").glob("*.json"):
            f.unlink()
    names = list(STEPS)
    for name in names[names.index(a.start):]:
        t = time.time()
        print(f"{name} ...", flush=True)
        # Version 2 runs four processes at once, so each gets one thread.
        env = os.environ if name in ("audit", "replay", "report") else {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        subprocess.run([sys.executable, "-W", "ignore", "-m", *STEPS[name]], cwd=ROOT, env=env, check=True)
        print(f"{name} done in {time.time() - t:.0f} s", flush=True)
    run_info()
    for last in ("src.evaluation.summary", "src.site"):
        subprocess.run([sys.executable, "-m", last], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
