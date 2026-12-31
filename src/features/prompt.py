"""Prompt features: embeddings, and the design matrices of the Bradley-Terry models."""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from ..config import CACHE, CFG
from ..data.sources import download

E = CFG["embedding"]
SEGMENTS = [f"{s}/{l}" for s in ("code", "math", "creative", "other") for l in ("en", "other")]
LENGTH_BINS = E["length_bins"]


@lru_cache(1)
def _session():
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # read at import; the call below alone would come too late
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    return ort.InferenceSession(str(download(E["url"].format(E["model"]), CACHE / "e5/model.onnx")), opt, providers=["CPUExecutionProvider"])


@lru_cache(1)
def _tokenizer():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(download(E["url"].format("tokenizer.json"), CACHE / "e5/tokenizer.json")))
    tok.enable_truncation(E["max_tokens"])
    return tok


@lru_cache(1)
def _small_tokenizer():
    from sentencepiece import SentencePieceProcessor

    return SentencePieceProcessor(model_file=str(download(E["url"].format("sentencepiece.bpe.model"), CACHE / "e5/sentencepiece.bpe.model")))


def token_ids(texts):
    return [e.ids for e in _tokenizer().encode_batch(texts)]


def small_token_ids(texts):
    """The same tokens from a file that needs 230 MB less memory, for serving.

    It splits 72 of the 135,624 prompts differently, where two splits score the same. Training keeps the original.
    """
    out = []
    for t, ids in zip(texts, _small_tokenizer().encode(texts)):
        ids = [i + 1 if i else 3 for i in ids] + [6] * t[-1:].isspace()  # XLM-R numbering; 6 is a closing space
        out.append([0, *ids[:E["max_tokens"] - 2], 2])
    return out


def encode(prompts, tokens=small_token_ids):
    """Unit-length multilingual sentence embeddings, [prompts, 384]."""
    ids, sess = tokens(["query: " + p for p in prompts]), _session()
    n = max(map(len, ids))
    feed = {"input_ids": np.array([i + [1] * (n - len(i)) for i in ids], np.int64),
            "attention_mask": np.array([[1] * len(i) + [0] * (n - len(i)) for i in ids], np.int64)}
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
        vec[ix] = encode([prompts[i] for i in ix], token_ids)

    _tokenizer(), _session()  # load once, before the threads start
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
