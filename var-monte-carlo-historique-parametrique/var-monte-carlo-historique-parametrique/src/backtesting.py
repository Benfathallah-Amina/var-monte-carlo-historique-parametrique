"""
backtesting.py
--------------
Tests de validation d'un modèle de VaR : une "exception" survient quand la perte
réalisée dépasse la VaR prévue la veille.

  * Kupiec (1995)        : le taux d'exceptions est-il égal à 1 - alpha ?
  * Christoffersen (1998): les exceptions sont-elles indépendantes (pas de grappes) ?
  * Feu tricolore Bâle   : zone verte / jaune / rouge sur 250 jours à 99 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


def exceptions(returns: pd.Series, var: pd.Series) -> pd.Series:
    """1 si rendement réalisé < -VaR, 0 sinon (uniquement là où la VaR existe)."""
    ok = var.notna()
    return (returns[ok] < -var[ok]).astype(int)


def kupiec_pof(hits: pd.Series, alpha: float) -> tuple[float, float]:
    """Test du taux de couverture (Proportion Of Failures). H0 : P(exception) = 1 - alpha."""
    n, x, p = len(hits), int(hits.sum()), 1 - alpha
    pi = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, df=1)


def christoffersen_independence(hits: pd.Series) -> tuple[float, float]:
    """Test d'indépendance : une exception aujourd'hui rend-elle une exception demain plus probable ?"""
    h = hits.to_numpy()
    prev, cur = h[:-1], h[1:]
    n00 = np.sum((prev == 0) & (cur == 0)); n01 = np.sum((prev == 0) & (cur == 1))
    n10 = np.sum((prev == 1) & (cur == 0)); n11 = np.sum((prev == 1) & (cur == 1))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, df=1)


def basel_zone(n_exceptions_250d: int) -> str:
    """Feu tricolore de Bâle (VaR 99 % sur 250 jours) : <=4 vert, 5-9 jaune, >=10 rouge."""
    return "vert" if n_exceptions_250d <= 4 else ("jaune" if n_exceptions_250d <= 9 else "rouge")


def backtest_summary(returns: pd.Series, var: pd.Series, alpha: float) -> dict:
    hits = exceptions(returns, var)
    n, x = len(hits), int(hits.sum())
    lr_pof, p_pof = kupiec_pof(hits, alpha)
    lr_ind, p_ind = christoffersen_independence(hits)
    p_cc = 1 - stats.chi2.cdf(lr_pof + lr_ind, df=2)      # couverture conditionnelle
    worst_250 = int(hits.rolling(250).sum().max())         # pire fenêtre de 250 jours
    return {
        "jours_testés": n,
        "exceptions_attendues": round(n * (1 - alpha), 1),
        "exceptions_observées": x,
        "taux_observé_%": round(100 * x / n, 2),
        "Kupiec_p": round(p_pof, 4),
        "Christoffersen_ind_p": round(p_ind, 4),
        "Cond_coverage_p": round(p_cc, 4),
        "exceptions_250j": int(hits.iloc[-250:].sum()),
        "zone_Bâle_250j": basel_zone(int(hits.iloc[-250:].sum())) if abs(alpha - 0.99) < 1e-9 else "n/a",
        "pire_250j": worst_250,
        "zone_Bâle_pire_250j": basel_zone(worst_250) if abs(alpha - 0.99) < 1e-9 else "n/a",
    }
