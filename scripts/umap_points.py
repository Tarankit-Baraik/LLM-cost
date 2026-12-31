# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["umap-learn==0.5.12", "numba>=0.61", "pandas", "pyarrow"]
# ///
"""UMAP map of the prompts on the Explore page. Run after the diagnostics step: uv run scripts/umap_points.py

A script of its own, because UMAP needs an older numpy than the rest of the project.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from umap import UMAP

ROOT = Path(__file__).resolve().parent.parent
x = np.load(ROOT / "data/cache/explore_directions.npy")
points = UMAP(random_state=0, n_jobs=1).fit_transform(x)
pd.DataFrame(points.astype(np.float32), columns=["UMAP 1", "UMAP 2"]).to_parquet(ROOT / "artifacts/umap.parquet", compression="zstd")
