"""Prompt features and the vote model.

One estimator serves every policy: P(A beats B | x) = sigmoid(z(x) . (T[A] - T[B])).
z = [1] gives a plain leaderboard, z = segment dummies a per-segment one, z = embeddings a learned router.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from .data import CACHE, download

E5 = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/onnx/{}"
SEGMENTS = [f"{s}/{l}" for s in ("code", "math", "creative", "other") for l in ("en", "other")]
LENGTH_BINS = [40, 120, 400, 1500]  # characters


def embed(prompts, name, max_tokens=128, batch=64):
    """Multilingual sentence embeddings on CPU, cached under `name`."""
    out = CACHE / f"emb_{name}.npy"
    if out.exists():
        return np.load(out)
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model = download(E5.format("model_qint8_avx512_vnni.onnx"), CACHE / "e5/model.onnx")
    tok = Tokenizer.from_file(str(download(E5.format("tokenizer.json"), CACHE / "e5/tokenizer.json")))
    tok.enable_truncation(max_tokens)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    prompts = list(prompts)
    order = np.argsort([len(p) for p in prompts])  # similar lengths together keeps padding small
    vec = np.zeros((len(prompts), 384), np.float32)

    def run(ix):
        enc = tok.encode_batch(["query: " + prompts[i] for i in ix])
        feed = {"input_ids": np.array([e.ids for e in enc], np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], np.int64)}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        h = sess.run(None, feed)[0]
        m = feed["attention_mask"][..., None]
        v = (h * m).sum(1) / m.sum(1)
        vec[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)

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


def z_embedding(df, emb, train, k=32):
    """Segment dummies plus the main embedding directions, fitted on training rows only."""
    mu = emb[train].mean(0)
    _, s, vt = np.linalg.svd(np.cov((emb[train] - mu).T.astype(np.float64)))
    return np.c_[z_segment(df), (emb - mu) @ vt[:k].T / np.sqrt(s[:k])]


def fit(z, a, b, y, n_models, ridge, w=None):
    """Weighted Bradley-Terry fit. Column 0 is barely penalised; the rest shrink toward it by `ridge`."""
    k = z.shape[1]
    w = np.ones(len(y)) if w is None else w
    pen = np.full(k, float(ridge))
    pen[0] = 1.0

    def loss(t):
        t = t.reshape(n_models, k)
        m = np.einsum("ij,ij->i", z, t[a] - t[b])
        g = (w * (expit(m) - y))[:, None] * z
        grad = np.stack([np.bincount(a, g[:, j], n_models) - np.bincount(b, g[:, j], n_models) for j in range(k)], 1)
        return -(w * (y * log_expit(m) + (1 - y) * log_expit(-m))).sum() + (pen * t**2).sum() / 2, (grad + pen * t).ravel()

    r = minimize(loss, np.zeros(n_models * k), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return r.x.reshape(n_models, k)


def log_loss(z, t, a, b, y):
    m = np.einsum("ij,ij->i", z, t[a] - t[b])
    return -(y * log_expit(m) + (1 - y) * log_expit(-m))
