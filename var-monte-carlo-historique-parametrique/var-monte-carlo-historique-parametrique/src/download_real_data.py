"""
download_real_data.py
---------------------
(Optionnel) Télécharge de VRAIS prix journaliers ajustés depuis Yahoo Finance et
écrit data/prices.csv au même format que le jeu simulé. Il suffit ensuite de
relancer :  python src/run_analysis.py

Prérequis : connexion internet et  pip install yfinance
Les 5 titres ci-dessous couvrent les mêmes secteurs que les actifs simulés
(technologie, banque, énergie, santé, industrie). Modifiez-les librement,
mais gardez 5 actifs (ou adaptez WEIGHTS dans run_analysis.py).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["AAPL", "JPM", "XOM", "JNJ", "CAT"]
START, END = "2015-01-01", "2024-12-31"


def main():
    import yfinance as yf

    raw = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close[TICKERS].dropna()
    if close.empty:
        raise SystemExit("Aucune donnée téléchargée : vérifiez la connexion ou les tickers.")
    out = ROOT / "data" / "prices.csv"
    close.round(4).to_csv(out, index_label="Date")
    print(f"{len(close)} lignes x {close.shape[1]} actifs écrits dans {out}")


if __name__ == "__main__":
    main()
