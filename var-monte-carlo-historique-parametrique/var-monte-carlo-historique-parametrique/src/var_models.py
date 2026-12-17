"""
var_models.py
-------------
Calcul de la Value at Risk (VaR) et de l'Expected Shortfall (ES) par trois méthodes :

  1. historique        : quantile empirique des rendements passés du portefeuille ;
  2. paramétrique      : hypothèse de normalité (méthode variance-covariance) ;
  3. Monte Carlo       : simulation de rendements multivariés puis réévaluation
                         complète du portefeuille (loi normale ou Student).

Convention : VaR et ES sont renvoyées comme des PERTES POSITIVES exprimées en
fraction de la valeur du portefeuille (0.02 = perte de 2 %). Multiplier par le
montant investi pour obtenir un montant en euros.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Outils communs
# --------------------------------------------------------------------------- #
def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements arithmétiques journaliers : P_t / P_{t-1} - 1."""
    return prices.pct_change().dropna()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements logarithmiques journaliers : ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Rendement du portefeuille à poids constants : R_p = sum_i w_i * R_i."""
    return returns @ weights


# --------------------------------------------------------------------------- #
# 1. VaR historique
# --------------------------------------------------------------------------- #
def historical_var_es(port_ret: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    """VaR = -quantile de niveau (1-alpha) ; ES = perte moyenne au-delà de la VaR."""
    r = np.asarray(port_ret, dtype=float)
    q = np.quantile(r, 1 - alpha)
    return -q, -r[r <= q].mean()


# --------------------------------------------------------------------------- #
# 2. VaR paramétrique (variance-covariance, loi normale)
# --------------------------------------------------------------------------- #
def parametric_var_es(returns: pd.DataFrame, weights: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    """
    R_p ~ N(mu_p, sigma_p^2) avec mu_p = w'mu et sigma_p^2 = w' Sigma w.
        VaR = z_alpha * sigma_p - mu_p
        ES  = sigma_p * phi(z_alpha) / (1 - alpha) - mu_p
    """
    mu_p = weights @ returns.mean().to_numpy()
    sigma_p = np.sqrt(weights @ returns.cov().to_numpy() @ weights)
    z = stats.norm.ppf(alpha)
    return z * sigma_p - mu_p, sigma_p * stats.norm.pdf(z) / (1 - alpha) - mu_p


# --------------------------------------------------------------------------- #
# 3. VaR Monte Carlo
# --------------------------------------------------------------------------- #
def draw_standard_shocks(
    n_sims: int, n_assets: int, dist: str = "normal", df: float = 5.0, seed: int = 0
) -> np.ndarray:
    """
    Chocs centrés, de matrice de covariance identité.
      - 'normal'  : N(0, I)
      - 't'       : Student multivariée à df degrés de liberté, rééchelonnée pour
                    avoir une variance unitaire (queues plus épaisses).
    """
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n_sims, n_assets))
    if dist == "normal":
        return g
    if dist == "t":
        chi2 = rng.chisquare(df, size=(n_sims, 1))
        return g * np.sqrt(df / chi2) * np.sqrt((df - 2) / df)
    raise ValueError("dist doit valoir 'normal' ou 't'")


def monte_carlo_var_es(
    log_ret: pd.DataFrame | np.ndarray,
    weights: np.ndarray,
    alphas=(0.99,),
    n_sims: int = 100_000,
    dist: str = "normal",
    df: float = 5.0,
    seed: int = 0,
    shocks: np.ndarray | None = None,
):
    """
    1) estime mu et Sigma des rendements log sur la fenêtre ;
    2) simule x = mu + L e   (L = Cholesky de Sigma, e = chocs standards) ;
    3) réévalue le portefeuille : R_p = sum_i w_i (exp(x_i) - 1) ;
    4) lit la VaR (quantile) et l'ES (moyenne de queue) sur les pertes simulées.
    Renvoie un dict {alpha: (VaR, ES)}.
    """
    x = np.asarray(log_ret, dtype=float)
    mu, cov = x.mean(axis=0), np.cov(x, rowvar=False)
    if shocks is None:
        shocks = draw_standard_shocks(n_sims, x.shape[1], dist, df, seed)
    sims = mu + shocks @ np.linalg.cholesky(cov).T
    port = np.expm1(sims) @ weights
    out = {}
    for a in alphas:
        q = np.quantile(port, 1 - a)
        out[a] = (-q, -port[port <= q].mean())
    return out


def estimate_t_df(port_ret: np.ndarray) -> float:
    """Estime les degrés de liberté d'une Student par maximum de vraisemblance."""
    df, _, _ = stats.t.fit(np.asarray(port_ret, dtype=float))
    return float(df)


# --------------------------------------------------------------------------- #
# VaR glissante (fenêtre mobile) pour le backtesting
# La VaR du jour t n'utilise que les rendements jusqu'à t-1 (aucun look-ahead).
# --------------------------------------------------------------------------- #
def rolling_historical(port_ret: pd.Series, window: int, alpha: float) -> pd.Series:
    return -port_ret.rolling(window).quantile(1 - alpha).shift(1)


def rolling_parametric(port_ret: pd.Series, window: int, alpha: float) -> pd.Series:
    """Équivalent à w' Sigma w sur la fenêtre, car les poids sont constants."""
    mu = port_ret.rolling(window).mean().shift(1)
    sd = port_ret.rolling(window).std().shift(1)
    return stats.norm.ppf(alpha) * sd - mu


def rolling_monte_carlo(
    log_ret: pd.DataFrame, weights: np.ndarray, window: int, alphas, shocks: np.ndarray
) -> dict:
    """Même tirage `shocks` réutilisé chaque jour (nombres aléatoires communs) => séries lisses."""
    x = log_ret.to_numpy()
    out = {a: np.full(len(x), np.nan) for a in alphas}
    qs = [1 - a for a in alphas]
    for t in range(window, len(x)):
        w_ = x[t - window:t]
        sims = w_.mean(axis=0) + shocks @ np.linalg.cholesky(np.cov(w_, rowvar=False)).T
        q = np.quantile(np.expm1(sims) @ weights, qs)
        for a, qa in zip(alphas, q):
            out[a][t] = -qa
    return {a: pd.Series(v, index=log_ret.index) for a, v in out.items()}
