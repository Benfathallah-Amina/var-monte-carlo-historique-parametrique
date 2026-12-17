# Value at Risk d'un portefeuille actions : méthodes historique, paramétrique et Monte Carlo

Projet Python de **gestion des risques de marché** : calcul de la VaR (Value at Risk) et de l'Expected Shortfall (ES) d'un portefeuille de 5 actions par trois méthodes, puis **validation par backtesting** (tests de Kupiec et de Christoffersen, feu tricolore de Bâle).

> **Note sur les données.** Les prix de `data/prices.csv` sont **simulés** (graine fixe, reproductible) : corrélations, queues épaisses (Student à 5 ddl), volatilité stochastique (GARCH) et deux épisodes de stress. Ce choix rend le projet autonome et rejouable à l'identique ; il signifie aussi que les chiffres ci-dessous illustrent la **méthodologie**, pas le marché réel. Pour utiliser de vraies données, voir [Reproduire](#reproduire).

## Objectifs

1. Implémenter de zéro les trois méthodes classiques de VaR (historique, paramétrique, Monte Carlo) et l'Expected Shortfall.
2. Comparer leurs résultats et comprendre **pourquoi** elles diffèrent (queues épaisses, hypothèse de normalité, taille de fenêtre).
3. Valider les modèles par un **backtesting** glissant sur plus de 2 100 jours, avec les tests statistiques utilisés en pratique réglementaire.

## Méthodes

Notation : `R_p` rendement journalier du portefeuille, `α` niveau de confiance, `w` poids, `Σ` matrice de covariance. La VaR est exprimée comme une **perte positive**.

| Méthode | Principe | Formule |
|---|---|---|
| Historique | quantile empirique des 500 derniers rendements du portefeuille | `VaR = −Q_(1−α)(R_p)` ; `ES` = perte moyenne au-delà |
| Paramétrique | `R_p ~ N(μ_p, σ_p²)`, `σ_p² = wᵀΣw` | `VaR = z_α·σ_p − μ_p` ; `ES = σ_p·φ(z_α)/(1−α) − μ_p` |
| Monte Carlo | simulation de rendements log multivariés `x = μ + Lε` (`L` = Cholesky de `Σ`), réévaluation `R_p = Σ wᵢ(eˣⁱ − 1)` | quantile et moyenne de queue des pertes simulées (200 000 tirages) |
| Monte Carlo (Student) | même chose avec `ε` de Student multivariée (ddl estimés sur la 1re fenêtre) | idem, queues plus épaisses |

Paramètres : portefeuille de **1 000 000 €**, poids 30/25/20/15/10 %, fenêtre d'estimation **500 jours ouvrés**, horizon **1 jour** (10 jours par la règle de la racine du temps, à titre indicatif), niveaux **95 %** et **99 %**.

## Résultats

### VaR et ES à 1 jour au 31/12/2024 (portefeuille de 1 000 000 €)

| Méthode | VaR 95 % | ES 95 % | VaR 99 % | ES 99 % | VaR 99 % à 10 j (√10) |
|---|---:|---:|---:|---:|---:|
| Historique | 19 380 € | 29 147 € | 32 115 € | 47 321 € | 101 557 € |
| Paramétrique | 21 815 € | 27 513 € | 31 107 € | 35 728 € | 98 370 € |
| Monte Carlo (normale) | 21 762 € | 27 315 € | 30 776 € | 35 383 € | 97 321 € |
| Monte Carlo (Student) | 20 472 € | 29 475 € | 34 200 € | 45 496 € | 108 151 € |

![Comparaison des VaR](results/figures/fig3_comparaison_var.png)

### Backtesting (fenêtre glissante de 500 jours, 2 107 jours testés)

| Méthode | Niveau | Exceptions observées / attendues | Taux | Kupiec (p) | Christoffersen indép. (p) |
|---|---|---:|---:|---:|---:|
| Historique | 95% | 107 / 105 | 5,08 % | 0,869 | 0,025 |
| Historique | 99% | 33 / 21 | 1,57 % | 0,016 | 0,108 |
| Paramétrique | 95% | 89 / 105 | 4,22 % | 0,093 | 0,044 |
| Paramétrique | 99% | 36 / 21 | 1,71 % | 0,003 | 0,152 |
| Monte Carlo (normale) | 95% | 88 / 105 | 4,18 % | 0,075 | 0,039 |
| Monte Carlo (normale) | 99% | 35 / 21 | 1,66 % | 0,005 | 0,136 |
| Monte Carlo (Student) | 95% | 96 / 105 | 4,56 % | 0,343 | 0,100 |
| Monte Carlo (Student) | 99% | 21 / 21 | 1,00 % | 0,988 | 0,205 |

![Backtesting](results/figures/fig4_backtest.png)

## Interprétation

* **Les rendements ne sont pas normaux.** Kurtosis en excès du portefeuille : 10,4, asymétrie : -0,57 ; le pire jour (-13,9 %) vaut 11,5 écarts-types, un événement « impossible » sous une loi normale (voir `fig2_distribution.png`).
* **À 99 %, la normale sous-estime le risque de queue.** La VaR 99 % paramétrique (31 107 €) est proche de l'historique (32 115 €), mais l'ES 99 % paramétrique (35 728 €) est inférieure de 24 % à l'ES historique (47 321 €) : la normale ne « voit » pas l'ampleur des pertes au-delà de la VaR.
* **À 95 %, c'est l'inverse.** Avec des queues épaisses, la distribution est plus concentrée au centre : la VaR 95 % paramétrique (21 815 €) dépasse l'historique (19 380 €). Le backtest le confirme (4,22 % d'exceptions au lieu de 5 %).
* **Backtest à 99 % : trois modèles sur quatre sont rejetés par le test de Kupiec** (historique 1,57 %, paramétrique 1,71 %, Monte Carlo normal 1,66 % d'exceptions pour 1 % attendu). Le Monte Carlo Student obtient 21 exceptions pour 21 attendues. **Attention** : les données simulées sont générées avec des innovations de Student, donc ce modèle est correctement spécifié *par construction* ; sur données réelles, l'avantage n'est pas garanti.
* **Les exceptions arrivent en grappes** : le test d'indépendance de Christoffersen rejette à 95 % l'historique (p = 0,025), le paramétrique (p = 0,044) et le Monte Carlo normal (p = 0,039). Cela suggère qu'une VaR calculée sur une fenêtre fixe réagit lentement aux changements de régime de volatilité. À 99 %, aucun rejet (p > 0,10), mais les exceptions sont peu nombreuses et le test a une faible puissance.
* **Le feu tricolore dépend de la période.** Sur les 250 derniers jours, les quatre modèles sont en zone verte ; sur la pire fenêtre de 250 jours, l'historique (10 exceptions), le paramétrique (12) et le Monte Carlo normal (12) tombent en zone rouge, le Monte Carlo Student (9) en zone jaune.
* **Monte Carlo : l'erreur d'échantillonnage décroît en 1/√N.** À 100 simulations la VaR 99 % varie entre 2,19 % et 3,32 % (intervalle 5-95 %), à 100 000 entre 3,05 % et 3,10 %. Sur un portefeuille linéaire, le Monte Carlo normal retrouve la VaR paramétrique (à l'écart près dû à la réévaluation exponentielle) ; son intérêt réel apparaît avec des produits non linéaires (options).

## Limites et pistes d'amélioration

* Données simulées (voir note) : relancer sur de vraies données (`src/download_real_data.py`).
* Poids constants et portefeuille linéaire (actions uniquement) : pas d'options ni de produits de taux.
* VaR **inconditionnelle** sur fenêtre fixe : essayer une volatilité EWMA ou GARCH, la *filtered historical simulation*, ou une VaR par théorie des valeurs extrêmes.
* Horizon à 10 jours par la règle de la racine du temps (valable seulement sous hypothèses fortes) : simuler les trajectoires sur 10 jours.
* Backtest de l'ES (test d'Acerbi-Székely) et VaR stressée.

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── data/
│   └── prices.csv               # prix journaliers (simulés par défaut)
├── src/
│   ├── generate_data.py         # génération des prix simulés (graine fixe)
│   ├── download_real_data.py    # option : vraies données via Yahoo Finance
│   ├── var_models.py            # VaR / ES : historique, paramétrique, Monte Carlo
│   ├── backtesting.py           # Kupiec, Christoffersen, feu tricolore de Bâle
│   └── run_analysis.py          # pipeline complet : calculs, tableaux, graphiques
├── tests/
│   └── test_var.py              # tests de cohérence
└── results/
    ├── tables/                  # CSV : VaR, backtest, statistiques descriptives...
    └── figures/                 # graphiques PNG
```

## Reproduire

```bash
git clone https://github.com/<votre-identifiant>/var-monte-carlo-historique-parametrique.git
cd var-monte-carlo-historique-parametrique
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py      # (re)génère data/prices.csv (simulé)
python src/run_analysis.py       # calcule la VaR, le backtest, les tableaux et les graphiques
python tests/test_var.py         # tests de cohérence
```

**Avec de vraies données** : `pip install yfinance`, puis `python src/download_real_data.py` (remplace `data/prices.csv`) et relancer `python src/run_analysis.py`. Les chiffres de ce README correspondent au jeu simulé : à remplacer par ceux de votre exécution.

## Auteure

Amina Benfathallah : ingénieure en modélisation mathématique et aide à la décision, Master 2 Mathématiques appliquées à l'ingénierie financière (CY Cergy Paris Université).

Licence MIT.
