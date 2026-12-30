"""Prompt features: embeddings, and the design matrices of the Bradley-Terry models."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from ..config import CACHE, CFG
from ..data.sources import download

E = CFG["embedding"]
SEGMENTS = [f"{s}/{l}" for s in ("code", "math", "creative", "other") for l in ("en", "other")]
LENGTH_BINS = E["length_bins"]


@lru_cache(1)
def _encoder():
    """(tokenizer, ONNX session). Downloads 135 MB on first use."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model = download(E["url"].format(E["model"]), CACHE / "e5/model.onnx")
    tok = Tokenizer.from_file(str(download(E["url"].format("tokenizer.json"), CACHE / "e5/tokenizer.json")))
    tok.enable_truncation(E["max_tokens"])
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    return tok, ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])


def encode(prompts):
    """Unit-length multilingual sentence embeddings, [prompts, 384]."""
    tok, sess = _encoder()
    enc = tok.encode_batch(["query: " + p for p in prompts])
    feed = {"input_ids": np.array([e.ids for e in enc], np.int64), "attention_mask": np.array([e.attention_mask for e in enc], np.int64)}
    if "token_type_ids" in {i.name for i in sess.get_inputs()}:
        feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
    h, m = sess.run(None, feed)[0], feed["attention_mask"][..., None]
    v = (h * m).sum(1) / m.sum(1)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def embed(prompts, name, batch=64):
    """encode() for a whole table on CPU, cached under `name`."""
    out = CACHE / f"emb_{name}.npy"
    if out.exists():
        return np.load(out)
    prompts = list(prompts)
    order = np.argsort([len(p) for p in prompts])  # similar lengths together keeps padding small
    vec = np.zeros((len(prompts), 384), np.float32)

    def run(ix):
        vec[ix] = encode([prompts[i] for i in ix])

    _encoder()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, np.array_split(order, max(1, len(order) // batch))))
    np.save(out, vec)
    return vec


def z_global(df):
    return np.ones((len(df), 1))


def z_segment(df):
    key = (df.seg + "/" + df.lang).to_numpy()
    return np.c_[np.ones(len(df)), np.array(SEGMENTS) == key[:, None]].astype(float)


def z_length(df):
    b = np.digitize(df.prompt.str.len(), LENGTH_BINS)
    return np.c_[np.ones(len(df)), np.eye(len(LENGTH_BINS) + 1)[b]]


def z_embedding(df, emb, train, k=E["directions"]):
    """Segment dummies plus the main embedding directions, fitted on training rows only."""
    mu = emb[train].mean(0)
    _, s, vt = np.linalg.svd(np.cov((emb[train] - mu).T.astype(np.float64)))
    return np.c_[z_segment(df), (emb - mu) @ vt[:k].T / np.sqrt(s[:k])]
