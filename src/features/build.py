"""Turns votes into model inputs. Training, testing and the live form all go through the same functions."""
import hashlib
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.linear_model import SGDClassifier

from ..config import CACHE, CFG, PRICES, SEED
from ..data import sources
from . import history
from .prompt import embed

F = CFG["features"]
TYPES = ["code", "creative", "math", "other"]
CELLS = [f"{t}/{l}" for t in TYPES for l in ("en", "other")]
HASH = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** F["segment_hash_bits"], alternate_sign=False)
PATTERNS = {
    "ps_code_fence": r"```", "ps_code_marks": r"[{}();=<>\\]", "ps_digits": r"\d", "ps_questions": r"\?", "ps_lines": r"\n",
    "ps_math_marks": r"[+*/^=∑∫√≤≥π$]", "ps_upper": r"[A-Z]", "ps_non_latin": r"[^\x00-\u024F]", "ps_bullets": r"(?m)^\s*(?:[-*•]|\d+[.)])\s"}


def provider(model):
    return next(p for p, starts in F["providers"].items() if model.startswith(tuple(starts)))


def prompt_shape(prompt, chars, turns, ts):
    """Features of the prompt text and the time of the request."""
    p = pd.Series(np.asarray(prompt, object), dtype="str")
    n = p.str.len().to_numpy()
    x = {"ps_log_chars": np.log1p(chars), "ps_log_words": np.log1p(p.str.count(r"\S+")), "ps_turns": np.log1p(turns)}
    for name, rx in PATTERNS.items():
        c = p.str.count(rx).to_numpy()
        x[name] = np.log1p(c) if name in ("ps_code_fence", "ps_questions", "ps_lines", "ps_bullets") else c / n
    x["ps_word_len"] = n / np.maximum(np.expm1(x["ps_log_words"]), 1)
    ts = pd.DatetimeIndex(ts)
    for name, v, period in (("hour", ts.hour + ts.minute / 60, 24), ("weekday", ts.dayofweek, 7)):
        x[f"tm_{name}_sin"], x[f"tm_{name}_cos"] = np.sin(2 * np.pi * v / period), np.cos(2 * np.pi * v / period)
    return pd.DataFrame({k: np.asarray(v, np.float32) for k, v in x.items()})


class Encoder:
    """Everything learned from prompt text: type and language probabilities, embedding directions, topics."""

    def fit(self, prompt, tag, is_en, emb, group, train):
        """Fits on training rows. Training rows get out-of-fold type probabilities, so no row labels itself."""
        x, tag, tr = HASH.transform(prompt), np.asarray(tag), np.flatnonzero(train)
        fold = np.random.default_rng(SEED).integers(0, 5, group.max() + 1)[group]
        make = lambda: SGDClassifier(loss="log_loss", alpha=1e-6, random_state=SEED)
        self.type_clf, self.en_clf = make().fit(x[tr], tag[tr]), make().fit(x[tr], is_en[tr])
        self.type_p, self.en_p = self.type_clf.predict_proba(x), self.en_clf.predict_proba(x)[:, 1]
        for i in range(5):
            fit, out = tr[fold[tr] != i], tr[fold[tr] == i]
            self.type_p[out] = make().fit(x[fit], tag[fit]).predict_proba(x[out])
            self.en_p[out] = make().fit(x[fit], is_en[fit]).predict_proba(x[out])[:, 1]
        self.mu = emb[tr].mean(0)
        _, s, vt = np.linalg.svd(np.cov((emb[tr] - self.mu).T.astype(np.float64)))
        k = CFG["embedding"]["directions"]
        self.axes = (vt[:k].T / np.sqrt(s[:k])).astype(np.float32)
        self.explained = s / s.sum()
        self.topics = MiniBatchKMeans(F["topics"], random_state=SEED, n_init=5, batch_size=4096).fit(emb[tr])
        for c in (self.type_clf, self.en_clf):
            c.sparsify()
        return self

    def transform(self, prompt, emb):
        x = HASH.transform(prompt)
        return self.columns(self.type_clf.predict_proba(x), self.en_clf.predict_proba(x)[:, 1], emb)

    def columns(self, type_p, en_p, emb):
        """(feature columns, prompt-type cell, topic)"""
        out = {f"pt_{t}": type_p[:, i] for i, t in enumerate(TYPES)} | {"pt_english": en_p}
        out |= {f"pc_{i:02d}": v for i, v in enumerate(((emb - self.mu) @ self.axes).T)}
        cell = type_p.argmax(1) * 2 + (en_p < 0.5)
        return pd.DataFrame({k: np.asarray(v, np.float32) for k, v in out.items()}), cell, self.topics.predict(emb.astype(np.float32))


def topic_words(prompt, topic, k=6):
    """Most typical words of each topic. Only words used in many prompts, so no single prompt can be read back."""
    cv = CountVectorizer(stop_words="english", min_df=60, binary=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    x = cv.fit_transform(prompt)
    share = np.stack([np.asarray(x[topic == t].mean(0)).ravel() for t in range(F["topics"])])
    lift = share * np.log(share / np.maximum(np.asarray(x.mean(0)).ravel(), 1e-9) + 1e-9)
    words = cv.get_feature_names_out()
    return [", ".join(words[np.argsort(-r)[:k]]) for r in lift]


class Tables:
    """Per-day model tables plus prices, and the functions that turn them into inputs for any model on any prompt."""

    def __init__(self, models, tables, cells, h2h, log_in, log_out):
        self.models, self.t, self.cells, self.h2h = list(models), tables, cells, h2h
        self.price = {"pr_log_in": log_in, "pr_log_out": log_out}
        org = [provider(m) for m in self.models]
        self.orgs = sorted(set(org))
        self.one = {"id_" + re.sub(r"\W", "_", m): np.arange(len(org)) == i for i, m in enumerate(self.models)}
        self.one |= {f"org_{o}": np.array(org) == o for o in self.orgs}

    def last_day(self):
        """Only the newest row of every table, for serving."""
        return Tables(self.models, {k: v[-1:] for k, v in self.t.items()}, {k: v[-1:] for k, v in self.cells.items()},
                      self.h2h[-1:], *(v[-1:] for v in self.price.values()))

    def _model(self, day, m, cell, topic):
        x = {k: v[day, m] for k, v in self.t.items()}
        x |= {k: v[day, m, topic if k == "te_topic" else cell] for k, v in self.cells.items()}
        return x | {k: v[day, m] for k, v in self.price.items()}

    def pair(self, ctx, day, cell, topic, a, b):
        """Inputs for "will A beat B?". Every model column is A minus B, so swapping A and B flips its sign."""
        xa, xb = self._model(day, a, cell, topic), self._model(day, b, cell, topic)
        out = {k: v[a].astype(np.float32) - v[b] for k, v in self.one.items()}
        out |= {k: xa[k] - xb[k] for k in xa}
        out["te_head_to_head"] = self.h2h[day, a, b] - 0.5
        for c in ("pt_code", "pt_math", "pt_creative", "pt_english", "ps_log_chars"):
            out[f"ix_bt_{c[3:]}"] = out["h_bt"] * ctx[c].to_numpy()
        for c in ("pt_code", "ps_log_chars"):
            out[f"ix_len_{c[3:]}"] = out["h_len"] * ctx[c].to_numpy()
        # The size of the price gap, not its sign: a product of two differences would not flip when A and B swap.
        out["ix_bt_price"] = out["h_bt"] * np.abs(np.nan_to_num(out["pr_log_out"]))
        return self._frame(ctx, out)

    def single(self, ctx, day, cell, topic, m):
        """Inputs for "how long will M's answer be?"."""
        out = {k: v[m] for k, v in self.one.items()} | self._model(day, m, cell, topic)
        out["ix_len_log_chars"] = out["h_len"] * ctx["ps_log_chars"].to_numpy()
        out["ix_len_code"] = out["h_len"] * ctx["pt_code"].to_numpy()
        return self._frame(ctx, out)

    @staticmethod
    def _frame(ctx, out):
        x = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in out.items()})
        return pd.concat([x, ctx.reset_index(drop=True)], axis=1)


def flip(x):
    """The same inputs with A and B swapped."""
    x = x.copy()
    model_side = [c for c in x if not c.startswith(("ps_", "pt_", "pc_", "tm_"))]
    x[model_side] = -x[model_side]
    return x


def group_columns(columns, groups):
    prefixes = tuple(p for g in groups for p in F["groups"][g])
    return [c for c in columns if c.startswith(prefixes)]


def load():
    """Data(), cached on disk under a key made from the settings and code that shape it."""
    used = json.dumps([CFG[k] for k in ("seed", "data", "embedding", "split", "features")]).encode()
    code = used + b"".join(p.read_bytes() for p in [PRICES, *sorted(Path(__file__).parent.glob("*.py"))])
    path = CACHE / f"features_{hashlib.sha1(code, usedforsecurity=False).hexdigest()[:10]}.joblib"
    if not path.exists():
        for old in CACHE.glob("features_*.joblib"):
            old.unlink(missing_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}")  # renamed when complete, so no other process reads half a file
        joblib.dump(Data(), tmp)
        tmp.replace(path)
    return joblib.load(path)


class Data:
    """Votes with features attached. `train` marks the rows every learned transform may look at."""

    def __init__(self):
        v, e = sources.votes(), sources.extras()
        self.v = v = pd.concat([v, e], axis=1)
        self.models = sorted(set(v.model_a) | set(v.model_b))
        ix = {m: i for i, m in enumerate(self.models)}
        self.a, self.b = v.model_a.map(ix).to_numpy(), v.model_b.map(ix).to_numpy()
        self.y, self.group = v.y.to_numpy(), v.group.to_numpy()
        self.day0 = v.ts.min().normalize()
        self.day = (v.ts.dt.normalize() - self.day0).dt.days.to_numpy()
        n = len(v)
        self.test = np.arange(n) >= int(CFG["split"]["test_from"] * n)
        self.train = ~self.test & ~np.isin(self.group, self.group[self.test])
        emb = embed(v.prompt, "votes")
        self.enc = Encoder().fit(v.prompt, v.tag, (v.lang == "en").to_numpy(), emb, self.group, self.train)
        cols, self.cell, self.topic = self.enc.columns(self.enc.type_p, self.enc.en_p, emb)
        self.ctx = pd.concat([prompt_shape(v.prompt, v.chars, v.turns, v.ts), cols], axis=1)
        self.tables = self.build_tables()

    def build_tables(self):
        v = self.v
        t, cells, h2h = history.build(
            self.day, self.a, self.b, self.y, (v.winner == "both_bad").to_numpy(float), self.cell, self.topic,
            v.out_a / v.turns, v.out_b / v.turns, v.lk_fmt_a / v.turns, v.lk_fmt_b / v.turns, len(self.models), len(CELLS), F["topics"])
        return Tables(self.models, t, cells, h2h, *self.prices(len(h2h)))

    def prices(self, days):
        """Log price per day and model: the newest monthly snapshot on or before that day.

        LiteLLM often lists a model weeks after launch, so earlier days use its first listed price.
        """
        p = sources.prices()
        key = sources.catalog().price_key.reindex(self.models).fillna("-")
        dates = pd.DatetimeIndex(self.day0 + pd.to_timedelta(np.arange(days), "D"))
        out = []
        for c in ("usd_in", "usd_out"):
            g = p.pivot(index="date", columns="price_key", values=c).ffill()
            g.index = pd.to_datetime(g.index)
            g = g.reindex(g.index.union(dates)).ffill().bfill()
            out.append(np.log(g.reindex(dates).reindex(columns=key).to_numpy()))
        return out

    def pair(self, rows):
        x = self.tables.pair(self.ctx.iloc[rows], self.day[rows], self.cell[rows], self.topic[rows], self.a[rows], self.b[rows])
        return x

    def leaky(self, rows):
        """Answer length and formatting, A minus B. Known only after both answers exist: for one labelled ablation row."""
        v = self.v.iloc[rows]
        return pd.DataFrame({"lk_length": np.log1p(v.out_a) - np.log1p(v.out_b), "lk_format": np.log1p(v.lk_fmt_a) - np.log1p(v.lk_fmt_b)}
                            ).astype(np.float32).reset_index(drop=True)

    def answers(self, rows):
        """One row per answer for the cost task: (inputs, log tokens per answer, vote row, model)."""
        v = self.v
        r, m = np.r_[rows, rows], np.r_[self.a[rows], self.b[rows]]
        tokens = np.r_[v.out_a.to_numpy()[rows], v.out_b.to_numpy()[rows]] / v.turns.to_numpy()[r]
        keep = tokens > 0  # 119 empty answers: a failed call says nothing about length
        r, m = r[keep], m[keep]
        return self.tables.single(self.ctx.iloc[r], self.day[r], self.cell[r], self.topic[r], m), np.log1p(tokens[keep]), r, m
