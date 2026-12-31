"""How far do other prompts lie from the training prompts? Shared by the API's /metrics and the own-traffic check. Counts only, no text."""
import json
from collections import Counter

import numpy as np

from .config import ARTIFACTS, CFG

BINS, D = CFG["embedding"]["length_bins"], CFG["diagnostics"]
VALUES = {"prompt_type": ["code", "math", "creative", "other"], "language": ["English", "other"], "characters": [f"up to {b}" for b in BINS] + [f"over {BINS[-1]}"]}


def describe(kind, english, chars):
    """The three facts counted about a prompt."""
    return {"prompt_type": kind, "language": "English" if english else "other", "characters": VALUES["characters"][int(np.searchsorted(BINS, chars))]}


def shares(facts):
    """List of describe() results -> {fact: {value: share}}"""
    out = {}
    for k, values in VALUES.items():
        n = Counter(f[k] for f in facts)
        out[k] = {v: n[v] / len(facts) for v in values}
    return out


def psi(p, q):
    """Population stability index between two lists of shares."""
    p, q = (np.maximum(np.asarray(x, float), 1e-4) for x in (p, q))
    return float(((q - p) * np.log(q / p)).sum())


def level(x):
    return "large" if x > D["psi_alert"] else "moderate" if x > D["psi_warn"] else "small"


def drift(facts):
    """Shares now and in training, with the size of the shift."""
    was, now = json.loads((ARTIFACTS / "training_mix.json").read_text()), shares(facts)
    return {k: {"psi": (x := psi(list(was[k].values()), list(now[k].values()))), "level": level(x), "training": was[k], "now": now[k]} for k in VALUES}
