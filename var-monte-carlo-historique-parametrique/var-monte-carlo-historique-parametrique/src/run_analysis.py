"""
run_analysis.py
---------------
Pipeline complet du projet :
  1. chargement des prix et calcul des rendements ;
  2. statistiques descriptives ;
  3. VaR / ES à la dernière date (3 méthodes + variante Monte Carlo Student) ;
  4. convergence de la VaR Monte Carlo ;
  5. VaR glissante et backtesting (Kupiec, Christoffersen, feu tricolore Bâle) ;
  6. export des tableaux (results/tables) et des graphiques (results/figures).

Usage (depuis la racine du dépôt) :
    python src/run_analysis.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import var_models as vm
import backtesting as bt

# --------------------------------------------------------------------------- #
# Paramètres du projet
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "prices.csv"
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"

WEIGHTS = np.array([0.30, 0.25, 0.20, 0.15, 0.10])   # poids du portefeuille
NOTIONAL = 1_000_000                                  # valeur du portefeuille (euros)
WINDOW = 500                                          # fenêtre d'estimation (jours ouvrés)
ALPHAS = (0.95, 0.99)                                 # niveaux de confiance
N_SIMS = 200_000                                      # simulations Monte Carlo (calcul à la dernière date)
N_SIMS_ROLL = 20_000                                  # simulations Monte Carlo (VaR glissante)
SEED = 2024

METHODS = ["Historique", "Paramétrique", "Monte Carlo (normale)", "Monte Carlo (Student)"]
COLORS = {"Historique": "#257de0", "Paramétrique": "#f47230",
          "Monte Carlo (normale)": "#00b894", "Monte Carlo (Student)": "#6a4ce2"}
INK, MUTED, GRID, DATA_C = "#191919", "#666666", "#e6e6e6", "#6b6b6b"


# --------------------------------------------------------------------------- #
# Style des graphiques
# --------------------------------------------------------------------------- #
def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9.5, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def spread(values, gap):
    """Écarte des étiquettes trop proches (même ordre, écart minimal `gap`)."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for i in range(1, len(order)):
        if out[order[i]] - out[order[i - 1]] < gap:
            out[order[i]] = out[order[i - 1]] + gap
    return out


def fr(x, nd=2):
    """Nombre avec virgule décimale (affichage français)."""
    return f"{x:.{nd}f}".replace(".", ",")


FR_AXIS = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def main():
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    prices = pd.read_csv(DATA, index_col="Date", parse_dates=True)
    simulated = prices.columns[0].startswith("SIM_")      # jeu de données simulé ou réel ?
    assert len(WEIGHTS) == prices.shape[1] and abs(WEIGHTS.sum() - 1) < 1e-12
    ret, lret = vm.simple_returns(prices), vm.log_returns(prices)
    port = vm.portfolio_returns(ret, WEIGHTS)
    print(f"Données : {prices.index[0].date()} -> {prices.index[-1].date()} ({len(ret)} rendements)")

    # ----------------------------------------------------------------------- #
    # 2. Statistiques descriptives
    # ----------------------------------------------------------------------- #
    rows = {}
    for name, s in list(ret.items()) + [("PORTEFEUILLE", port)]:
        rows[name] = {
            "Rendement annualisé (%)": 252 * s.mean() * 100,
            "Volatilité annualisée (%)": np.sqrt(252) * s.std() * 100,
            "Skewness": stats.skew(s), "Kurtosis en excès": stats.kurtosis(s),
            "Pire jour (%)": s.min() * 100, "Meilleur jour (%)": s.max() * 100,
        }
    desc = pd.DataFrame(rows).T.round(2)
    desc.to_csv(TAB / "descriptive_stats.csv", encoding="utf-8")
    jb_stat, jb_p = stats.jarque_bera(port)
    print("\n== Statistiques descriptives ==\n", desc.to_string())
    print(f"Jarque-Bera (portefeuille) : stat = {jb_stat:.0f}, p-value = {jb_p:.3g}")
    corr = ret.corr()
    corr.round(2).to_csv(TAB / "correlation.csv", encoding="utf-8")

    # Degrés de liberté de la Student : estimés sur la PREMIÈRE fenêtre uniquement (pas de look-ahead)
    df_t = vm.estimate_t_df(port.iloc[:WINDOW])
    print(f"\nDegrés de liberté Student estimés sur la 1re fenêtre : {df_t:.2f}")

    # ----------------------------------------------------------------------- #
    # 3. VaR / ES à la dernière date (fenêtre = WINDOW derniers jours)
    # ----------------------------------------------------------------------- #
    last_ret, last_lret, last_port = ret.iloc[-WINDOW:], lret.iloc[-WINDOW:], port.iloc[-WINDOW:]
    res = {m: {} for m in METHODS}
    for a in ALPHAS:
        res["Historique"][a] = vm.historical_var_es(last_port.to_numpy(), a)
        res["Paramétrique"][a] = vm.parametric_var_es(last_ret, WEIGHTS, a)
    mc_n = vm.monte_carlo_var_es(last_lret, WEIGHTS, ALPHAS, N_SIMS, "normal", seed=SEED)
    mc_t = vm.monte_carlo_var_es(last_lret, WEIGHTS, ALPHAS, N_SIMS, "t", df=df_t, seed=SEED)
    for a in ALPHAS:
        res["Monte Carlo (normale)"][a], res["Monte Carlo (Student)"][a] = mc_n[a], mc_t[a]

    table = []
    for m in METHODS:
        row = {"Méthode": m}
        for a in ALPHAS:
            v, e = res[m][a]
            row[f"VaR {a:.0%} (%)"] = round(100 * v, 3)
            row[f"VaR {a:.0%} (€)"] = round(NOTIONAL * v)
            row[f"ES {a:.0%} (€)"] = round(NOTIONAL * e)
        row["VaR 99% 10j (€)"] = round(NOTIONAL * res[m][0.99][0] * np.sqrt(10))
        table.append(row)
    var_table = pd.DataFrame(table).set_index("Méthode")
    var_table.to_csv(TAB / "var_summary.csv", encoding="utf-8")
    print(f"\n== VaR 1 jour au {prices.index[-1].date()} (portefeuille {NOTIONAL:,} €, fenêtre {WINDOW} j) ==")
    print(var_table.to_string())

    # ----------------------------------------------------------------------- #
    # 4. Convergence Monte Carlo (VaR 99 %, loi normale)
    # ----------------------------------------------------------------------- #
    sizes = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
    conv = {n: [vm.monte_carlo_var_es(last_lret, WEIGHTS, (0.99,), n, "normal", seed=s)[0.99][0]
                for s in range(40)] for n in sizes}
    conv_df = pd.DataFrame({n: pd.Series(v) for n, v in conv.items()}) * 100
    conv_df.describe(percentiles=[.05, .5, .95]).T[["5%", "50%", "95%"]].round(3).to_csv(
        TAB / "mc_convergence.csv", encoding="utf-8", index_label="n_simulations")

    # ----------------------------------------------------------------------- #
    # 5. VaR glissante + backtesting
    # ----------------------------------------------------------------------- #
    roll = {m: {} for m in METHODS}
    for a in ALPHAS:
        roll["Historique"][a] = vm.rolling_historical(port, WINDOW, a)
        roll["Paramétrique"][a] = vm.rolling_parametric(port, WINDOW, a)
    sh_n = vm.draw_standard_shocks(N_SIMS_ROLL, prices.shape[1], "normal", seed=SEED)
    sh_t = vm.draw_standard_shocks(N_SIMS_ROLL, prices.shape[1], "t", df=df_t, seed=SEED)
    rmc_n = vm.rolling_monte_carlo(lret, WEIGHTS, WINDOW, ALPHAS, sh_n)
    rmc_t = vm.rolling_monte_carlo(lret, WEIGHTS, WINDOW, ALPHAS, sh_t)
    for a in ALPHAS:
        roll["Monte Carlo (normale)"][a], roll["Monte Carlo (Student)"][a] = rmc_n[a], rmc_t[a]

    bt_rows = []
    for m in METHODS:
        for a in ALPHAS:
            bt_rows.append({"Méthode": m, "Niveau": f"{a:.0%}", **bt.backtest_summary(port, roll[m][a], a)})
    bt_table = pd.DataFrame(bt_rows).set_index(["Méthode", "Niveau"])
    bt_table.to_csv(TAB / "backtest_summary.csv", encoding="utf-8")
    print(f"\n== Backtesting (fenêtre glissante {WINDOW} j) ==\n", bt_table.to_string())
    pd.DataFrame({f"{m} {a:.0%}": roll[m][a] for m in METHODS for a in ALPHAS}).dropna().round(6).to_csv(
        TAB / "rolling_var.csv", encoding="utf-8", index_label="Date")

    # ----------------------------------------------------------------------- #
    # 6. Graphiques
    # ----------------------------------------------------------------------- #
    stress = [("2018-10-01", 25), ("2022-02-14", 35)] if simulated else []    # épisodes de stress simulés
    stress_bands = [(pd.Timestamp(s), pd.Timestamp(s) + pd.offsets.BDay(n)) for s, n in stress]

    # Fig. 1 - valeur du portefeuille et rendements
    value = 100 * (1 + port).cumprod()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for ax in (a1, a2):
        for x0, x1 in stress_bands:
            ax.axvspan(x0, x1, color="#f0f0f0", zorder=0)
    a1.plot(value.index, value, color=DATA_C, lw=1.6)
    suffix = " simulé" if simulated else ""
    a1.set_title(f"Valeur du portefeuille{suffix} (base 100) et rendements journaliers")
    a1.set_ylabel("Valeur (base 100)")
    for x0, _ in stress_bands:
        a1.text(x0, a1.get_ylim()[1] * 0.97, " stress simulé", color=MUTED, va="top", fontsize=8.5)
    a2.plot(port.index, port * 100, color=DATA_C, lw=0.7)
    a2.set_ylabel("Rendement (%)")
    save(fig, "fig1_portefeuille.png")

    # Fig. 2 - distribution (échelle log) + QQ-plot
    h_var = vm.historical_var_es(port.to_numpy(), 0.99)[0] * 100
    p_var = vm.parametric_var_es(ret, WEIGHTS, 0.99)[0] * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    p100 = port * 100
    a1.hist(p100, bins=80, density=True, color="#c9c9c9", zorder=2)
    xs = np.linspace(p100.min(), p100.max(), 600)
    a1.plot(xs, stats.norm.pdf(xs, p100.mean(), p100.std()), color=INK, lw=1.6, zorder=3)
    a1.set_yscale("log"); a1.set_ylim(5e-4, 1.2); a1.set_xlim(-15, 9.5)
    a1.yaxis.set_major_formatter(FR_AXIS)
    for v, m, y in [(h_var, "Historique", 0.93), (p_var, "Paramétrique", 0.80)]:
        a1.axvline(-v, color=COLORS[m], lw=1.8, ls=(0, (6, 4)), zorder=4)
        a1.text(-v - 0.3, y, f"VaR 99 % {m.lower()} : {fr(v)} %", color=INK, ha="right", va="top",
                fontsize=8.5, transform=a1.get_xaxis_transform())
    a1.text(2.6, 0.045, "loi normale\najustée", color=INK, fontsize=8.5)
    a1.set_title("Distribution des rendements (échelle log)")
    a1.set_xlabel("Rendement journalier (%)"); a1.set_ylabel("Densité (échelle log)")
    (osm, osr), (slope, icpt, _) = stats.probplot(p100, dist="norm")
    a2.scatter(osm, osr, s=7, color=DATA_C, alpha=0.7, linewidths=0, zorder=3)
    a2.plot(osm, slope * osm + icpt, color=INK, lw=1.4, zorder=4)
    a2.set_title("QQ-plot vs loi normale")
    a2.set_xlabel("Quantiles théoriques (normale)"); a2.set_ylabel("Quantiles observés (%)")
    a2.text(0.04, 0.95, "queues plus épaisses\nque la normale", transform=a2.transAxes,
            va="top", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig2_distribution.png")

    # Fig. 3 - comparaison des VaR
    fig, ax = plt.subplots(figsize=(9, 4.3))
    bw, x0 = 0.19, np.arange(len(ALPHAS))
    for i, m in enumerate(METHODS):
        vals = [NOTIONAL * res[m][a][0] / 1000 for a in ALPHAS]
        pos = x0 + (i - 1.5) * (bw + 0.02)
        ax.bar(pos, vals, width=bw, color=COLORS[m], label=m, zorder=3)
        for p_, v_ in zip(pos, vals):
            ax.text(p_, v_ + 0.4, fr(v_, 1), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x0, [f"VaR {a:.0%} à 1 jour" for a in ALPHAS], fontsize=10)
    ax.set_ylabel("Perte potentielle (k€) sur 1 000 000 €")
    ax.yaxis.set_major_formatter(FR_AXIS)
    ax.set_title(f"VaR à 1 jour selon la méthode - au {prices.index[-1]:%d/%m/%Y}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save(fig, "fig3_comparaison_var.png")

    # Fig. 4 - VaR glissante 99 % et exceptions cumulées
    shown = ["Historique", "Paramétrique", "Monte Carlo (Student)"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.15, 1]})
    a1.plot(port.index, port * 100, color="#bdbdbd", lw=0.6, zorder=2)
    for m in shown:
        s_ = -roll[m][0.99] * 100
        a1.plot(s_.index, s_, color=COLORS[m], lw=1.8, zorder=3, label=m)
    a1.set_ylim(-7, 4.5)
    a1.set_ylabel("Rendement / -VaR 99 % (%)")
    a1.set_title("Rendements réalisés (gris) et seuils -VaR 99 % à 1 jour (échelle tronquée à -7 %)")
    a1.legend(loc="upper left", ncol=3, fontsize=8.5)
    hits_all = bt.exceptions(port, roll["Historique"][0.99])
    for m in shown:
        hits = bt.exceptions(port, roll[m][0.99]).cumsum()
        a2.plot(hits.index, hits, color=COLORS[m], lw=1.8, zorder=3,
                label=f"{m} : {hits.iloc[-1]} exceptions")
    expected = pd.Series(np.arange(1, len(hits_all) + 1) * 0.01, index=hits_all.index)
    a2.plot(expected.index, expected, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2,
            label=f"Attendu (1 %) : {expected.iloc[-1]:.0f} exceptions")
    a2.set_xlim(hits_all.index[0], hits_all.index[-1])
    a2.legend(loc="upper left", fontsize=8.5)
    a2.set_ylabel("Exceptions cumulées (VaR 99 %)")
    a2.set_title("Nombre cumulé d'exceptions : un modèle bien calibré suit la ligne pointillée")
    fig.tight_layout()
    save(fig, "fig4_backtest.png")

    # Fig. 5 - convergence Monte Carlo
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    q = conv_df.quantile([.05, .5, .95]).T
    c = COLORS["Monte Carlo (normale)"]
    ax.fill_between(q.index, q[.05], q[.95], color=c, alpha=0.18, lw=0, zorder=2)
    ax.plot(q.index, q[.5], color=c, lw=2, marker="o", ms=5, mfc=c, mec="white", mew=1.5, zorder=3)
    ref = res["Paramétrique"][0.99][0] * 100
    ax.axhline(ref, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2)
    ax.text(sizes[0], ref + 0.02, f"VaR paramétrique analytique : {fr(ref)} %",
            color=INK, fontsize=8.5, va="bottom")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(THOUSANDS); ax.yaxis.set_major_formatter(FR_AXIS)
    ax.set_xlabel("Nombre de simulations (échelle log)")
    ax.set_ylabel("VaR 99 % à 1 jour (%)")
    ax.set_title("Convergence de la VaR Monte Carlo (médiane et intervalle 5-95 % sur 40 tirages)")
    save(fig, "fig5_convergence_mc.png")

    # Fig. 6 - corrélations
    cmap = LinearSegmentedColormap.from_list("bleu", ["#cce3fd", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(corr.values, cmap=cmap, vmin=0, vmax=1)
    names = [c_.replace("SIM_", "") for c_ in corr.columns]
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right"); ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.values[i, j]
            ax.text(j, i, fr(v), ha="center", va="center", fontsize=9, color="white" if v > 0.5 else INK)
    ax.set_title("Corrélation des rendements journaliers")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    save(fig, "fig6_correlations.png")
    print("\nTableaux  ->", TAB, "\nGraphiques ->", FIG)


if __name__ == "__main__":
    main()
