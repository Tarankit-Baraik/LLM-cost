# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers<5", "pandas", "pyarrow", "numpy", "pyyaml"]
# ///
"""Scores the later votes with RouteLLM's released BERT router. Output is committed, so the audit needs no torch.

Run: uv run scripts/routellm_scores.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
NAME = sys.argv[1] if len(sys.argv) > 1 else "routellm/bert_gpt4_augmented"
VERSION = sys.argv[2] if len(sys.argv) > 2 else "86237e3df400762178ea98379477b8296e66d5e4" if len(sys.argv) == 1 else "main"
v = pd.read_parquet(ROOT / "data/cache/votes.parquet", columns=["prompt"])
prompts = v.prompt.iloc[int(yaml.safe_load((ROOT / "config.yaml").read_text())["split"]["test_from"] * len(v)):].tolist()
tok = AutoTokenizer.from_pretrained(NAME, revision=VERSION)
model = torch.quantization.quantize_dynamic(
    AutoModelForSequenceClassification.from_pretrained(NAME, revision=VERSION, num_labels=3).eval(), {torch.nn.Linear}, torch.qint8)
order = np.argsort([len(p) for p in prompts])
out = np.zeros(len(prompts), np.float32)
with torch.inference_mode():
    for i in range(0, len(order), 32):
        ix = order[i:i + 32]
        x = tok([prompts[j] for j in ix], return_tensors="pt", padding=True, truncation=True, max_length=256)
        out[ix] = 1 - model(**x).logits.softmax(-1)[:, -2:].sum(-1).numpy()  # P(strong model wins), as in RouteLLM
        if i % 3200 == 0:
            print(i, flush=True)
np.save(ROOT / "results/routellm_scores.npy", out)
