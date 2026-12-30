"""Prompt type (code, math, creative, other) predicted from the prompt text alone."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report

from ..data import sources as data

MIX = data.RESULTS / "wildchat_mix.csv"
VEC = HashingVectorizer(ngram_range=(1, 2), n_features=2**20, alternate_sign=False)
_model = None


def _fit(x, y):
    return SGDClassifier(loss="log_loss", alpha=1e-6, random_state=0).fit(x, y)


def add_segments(v):
    """Out-of-fold predictions, so no vote's segment comes from a model trained on that vote."""
    path = data.CACHE / "segments.parquet"
    if not path.exists():
        x, tag = VEC.transform(v.prompt), v.tag.to_numpy()
        fold = np.random.default_rng(1).integers(0, 5, v.group.max() + 1)[v.group]
        seg = np.empty(len(v), object)
        for i in range(5):
            seg[fold == i] = _fit(x[fold != i], tag[fold != i]).predict(x[fold == i])
        report = classification_report(tag, seg, output_dict=True)
        data.RESULTS.mkdir(exist_ok=True)
        (data.RESULTS / "segment_quality.json").write_text(json.dumps(report, indent=1))
        pd.DataFrame({"seg": seg}).to_parquet(path)
    return v.assign(seg=pd.read_parquet(path).seg.to_numpy())


def _count(path):
    df = pd.read_parquet(path, columns=["prompt", "language"])
    seg = _model.predict(VEC.transform(df.prompt.fillna("")))
    lang = np.where(df.language == "English", "en", "other")
    return pd.Series(1, pd.MultiIndex.from_arrays([seg, lang], names=["seg", "lang"])).groupby(level=[0, 1]).sum()


def wildchat_mix(v):
    """Share of each segment across all WildChat conversations."""
    global _model
    if not MIX.exists():
        _model = _fit(VEC.transform(v.prompt), v.tag.to_numpy())
        with ProcessPoolExecutor(4) as ex:
            n = pd.concat(ex.map(_count, data.wildchat())).groupby(level=[0, 1]).sum().rename("conversations").reset_index()
        if n.conversations.sum() != data.EXPECTED_CHATS:
            raise ValueError("some WildChat conversations were not counted")
        n.to_csv(MIX, index=False)
    n = pd.read_csv(MIX)
    return (n.conversations / n.conversations.sum()).set_axis(n.seg + "/" + n.lang)
