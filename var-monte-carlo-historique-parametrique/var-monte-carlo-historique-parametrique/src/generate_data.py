"""
generate_data.py
----------------
Génère un jeu de données de prix journaliers SIMULÉS (reproductible : seed fixe).

Pourquoi simuler ? Pour que le projet soit autonome et rejouable à l'identique
par n'importe qui, sans dépendre d'une API de marché. Les prix simulés
reproduisent des caractéristiques classiques des rendements d'actions :
  * corrélations positives entre actifs ;
  * queues épaisses (innovations de Student à 5 degrés de liberté) ;
  * regroupement de volatilité (GARCH(1,1) commun à tous les actifs) ;
  * deux épisodes de stress (volatilité x2-3 et dérive négative).

Pour travailler sur de VRAIES données, voir download_real_data.py : il écrit un
fichier data/prices.csv au même format.

Usage (depuis la racine du dépôt) :
    python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Graine choisie pour obtenir des trajectoires de prix plausibles (sans lien avec les résultats de VaR)
SEED = 36
START, END = "2015-01-02", "2024-12-31"
ASSETS = ["SIM_TECH", "SIM_BANQUE", "SIM_ENERGIE", "SIM_SANTE", "SIM_INDUSTRIE"]

MU = np.array([0.12, 0.08, 0.06, 0.09, 0.07])      # rendement annuel espéré
SIGMA = np.array([0.28, 0.24, 0.30, 0.18, 0.20])   # volatilité annuelle (régime normal)
CORR = np.array([
    [1.00, 0.55, 0.40, 0.45, 0.60],
    [0.55, 1.00, 0.50, 0.40, 0.65],
    [0.40, 0.50, 1.00, 0.30, 0.55],
    [0.45, 0.40, 0.30, 1.00, 0.40],
    [0.60, 0.65, 0.55, 0.40, 1.00],
])
P0 = 100.0                 # prix initial de chaque actif
DF = 5                     # degrés de liberté de la loi de Student
GARCH_ALPHA, GARCH_BETA = 0.10, 0.88
# (date de début, durée en jours ouvrés, multiplicateur de volatilité initial, dérive quotidienne initiale)
STRESS_EPISODES = [("2018-10-01", 25, 2.2, -0.004), ("2022-02-14", 35, 2.8, -0.005)]


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range(START, END)
    T, n = len(dates), len(ASSETS)

    # 1) Innovations corrélées à queues épaisses (Student multivarié, variance unitaire)
    chol = np.linalg.cholesky(CORR)
    gauss = rng.standard_normal((T, n)) @ chol.T
    chi2 = rng.chisquare(DF, size=(T, 1))
    z = gauss * np.sqrt(DF / chi2) * np.sqrt((DF - 2) / DF)

    # 2) Volatilité stochastique commune : GARCH(1,1), variance de long terme = 1
    market_shock = z.sum(axis=1) / np.sqrt(CORR.sum())      # choc "marché" de variance 1
    h = np.ones(T)
    for t in range(1, T):
        h[t] = (1 - GARCH_ALPHA - GARCH_BETA) + GARCH_ALPHA * market_shock[t - 1] ** 2 + GARCH_BETA * h[t - 1]

    # 3) Épisodes de stress : volatilité et dérive négative qui s'atténuent linéairement
    vol_mult = np.ones(T)
    drift_shock = np.zeros(T)
    for start, length, mult, drift in STRESS_EPISODES:
        i0 = int(dates.searchsorted(pd.Timestamp(start)))
        decay = 1 - np.arange(length) / length
        vol_mult[i0:i0 + length] *= 1 + (mult - 1) * decay
        drift_shock[i0:i0 + length] += drift * decay

    # 4) Rendements logarithmiques puis prix
    daily_vol = SIGMA / np.sqrt(252) * np.sqrt(h * vol_mult ** 2)[:, None]
    log_ret = (MU - 0.5 * SIGMA ** 2) / 252 + daily_vol * z + drift_shock[:, None]
    prices = P0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(prices.round(4), index=dates, columns=ASSETS)


if __name__ == "__main__":
    df = simulate()
    out = ROOT / "data" / "prices.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index_label="Date")
    print(f"{len(df)} lignes x {df.shape[1]} actifs écrits dans {out}")
    print(df.head(3), "\n...\n", df.tail(3), sep="")
