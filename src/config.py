"""Loads config.yaml and resolves its paths against the repository root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = CFG["seed"]
RAW, CACHE, RESULTS, ARTIFACTS, PRICES, CATALOG = (
    ROOT / CFG["paths"][k] for k in ("raw", "cache", "results", "artifacts", "prices", "catalog"))
