"""
Tests de cohérence (lancer avec :  python -m pytest -q   ou   python tests/test_var.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backtesting as bt
import var_models as vm

W = np.array([0.3, 0.25, 0.2, 0.15, 0.1])


def _gaussian_returns(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    cov = 1e-4 * (0.4 * np.ones((5, 5)) + 0.6 * np.eye(5))
    x = rng.multivariate_normal(np.zeros(5), cov, size=n)
    return pd.DataFrame(x, index=pd.bdate_range("2020-01-01", periods=n))


def test_parametric_matches_closed_form():
    r = _gaussian_returns()
    sigma_p = np.sqrt(W @ r.cov().to_numpy() @ W)
    var, es = vm.parametric_var_es(r, W, 0.99)
    assert abs(var - (2.3263478740 * sigma_p - (W @ r.mean().to_numpy()))) < 1e-12
    assert es > var > 0


def test_three_methods_agree_on_gaussian_data():
    r = _gaussian_returns(20000)
    port = vm.portfolio_returns(r, W)
    h, _ = vm.historical_var_es(port.to_numpy(), 0.99)
    p, _ = vm.parametric_var_es(r, W, 0.99)
    m, _ = vm.monte_carlo_var_es(r, W, (0.99,), 400_000, seed=1)[0.99]
    assert abs(h - p) / p < 0.05 and abs(m - p) / p < 0.03


def test_rolling_parametric_equals_covariance_formula():
    r = _gaussian_returns(800)
    port = vm.portfolio_returns(r, W)
    roll = vm.rolling_parametric(port, 500, 0.99).iloc[-1]       # fenêtre = 500 jours avant le dernier jour
    direct, _ = vm.parametric_var_es(r.iloc[-501:-1], W, 0.99)
    assert abs(roll - direct) < 1e-12


def test_var_increases_with_confidence_and_es_exceeds_var():
    port = vm.portfolio_returns(_gaussian_returns(), W).to_numpy()
    v95, e95 = vm.historical_var_es(port, 0.95)
    v99, e99 = vm.historical_var_es(port, 0.99)
    assert v99 > v95 > 0 and e95 >= v95 and e99 >= v99


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    ok = pd.Series(([1] + [0] * 99) * 25)          # 1 % d'exceptions exactement
    bad = pd.Series(([1] + [0] * 19) * 125)        # 5 % d'exceptions
    assert bt.kupiec_pof(ok, 0.99)[1] > 0.99
    assert bt.kupiec_pof(bad, 0.99)[1] < 1e-6


def test_basel_zones():
    assert [bt.basel_zone(x) for x in (0, 4, 5, 9, 10)] == ["vert", "vert", "jaune", "jaune", "rouge"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
