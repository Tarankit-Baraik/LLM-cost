"""Every model family on small synthetic votes with a known answer."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics as mt
from src.features.build import flip
from src.models import families as fam
from src.models.train import blend_weights

PARAMS = {"lightgbm": {"min_child_samples": 20}, "xgboost": {"max_depth": 3}, "catboost": {"depth": 3}, "mlp": {"width": 8, "learning_rate": 0.01}, "linear": {}}


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(0)
    x = pd.DataFrame(r.normal(size=(3000, 4)).astype(np.float32), columns=["h_bt", "h_len", "ps_log_chars", "pt_code"])
    p = 1 / (1 + np.exp(-1.5 * x.h_bt * (1 + 0.5 * x.pt_code)))
    y = np.where(r.random(3000) < 0.2, 0.5, (r.random(3000) < p).astype(float))
    return x, y


@pytest.mark.parametrize("family", fam.FAMILIES)
def test_family_learns_is_symmetric_and_repeatable(family, data):
    x, y = data
    fit = lambda: fam.Model(family, "preference", PARAMS[family], trees=20).fit(x[:2000], y[:2000])
    m, new = fit(), x[2000:]
    p = m.predict(new)
    assert fam.loss("preference", p, y[2000:]) < np.log(2) - 0.03
    np.testing.assert_allclose(p, -m.predict(flip(new)), atol=1e-6)
    np.testing.assert_array_equal(p, fit().predict(new))


@pytest.mark.parametrize("task", ["preference", "cost"])
@pytest.mark.parametrize("family", ["linear", *fam.TREES])
def test_contributions_add_up_to_the_prediction(family, task, data):
    x, y = data
    m = fam.Model(family, task, PARAMS[family], trees=20).fit(x, y if task == "preference" else 5 + x.h_len.to_numpy() * 0.5)
    np.testing.assert_allclose(m.contributions(x[:100]).sum(axis=1), m.predict(x[:100]), atol=1e-4)


def test_a_tie_becomes_half_a_win_and_half_a_loss():
    x, label, w = fam._hard_labels(np.arange(3)[:, None], np.array([1, 0.5, 0]))
    assert x.ravel().tolist() == [0, 1, 2, 1] and label.tolist() == [1, 1, 0, 0] and w.tolist() == [1, 0.5, 1, 0.5]


def test_blend_keeps_the_good_model():
    r = np.random.default_rng(1)
    good = r.normal(size=50000)
    y = (r.random(50000) < 1 / (1 + np.exp(-good))).astype(float)
    w = blend_weights([good, r.normal(size=50000)], y)
    assert w[0] == pytest.approx(1, abs=0.1) and w[1] < 0.1


def test_metrics_on_a_hand_worked_case():
    m, y = np.array([2.0, 1.0, -1.0, -2.0]), np.array([1.0, 0.0, 1.0, 0.0])
    c = mt.confusion(m, y)
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1} and mt.rates(c)["f1"] == 0.5
    assert mt.classification(m, y)["roc_auc"] == 0.75
    g = mt.curves(m, y)["gains"]
    assert g["y"][0] == 0 and g["y"][-1] == 1
    e = mt.regression(np.log1p(np.array([10.0, 20])), np.log1p(np.array([20.0, 20.001])))
    assert e["mae_tokens"] == pytest.approx(5, abs=1e-2) and e["mape_pct"] == pytest.approx(25, abs=0.1)


def test_interval_covers_the_mean():
    x = np.random.default_rng(0).normal(1, 1, 2000)
    mean, low, high = mt.mean_interval(x, np.arange(2000) // 2)
    assert low < mean < high and high - low == pytest.approx(4 / np.sqrt(2000), rel=0.25)
