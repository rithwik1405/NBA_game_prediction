# Can a Model Beat the Vegas Line?

Predicting NBA game winners using only pregame team data, and comparing the results against the Vegas point spread.

Sportsbooks lose money when their lines are wrong, so the closing spread is one of the best public predictions available. This project tests how close a model built on public team stats can get to it, and whether any gap can be turned into a profitable betting strategy.

**Summary:** a regularized logistic regression picked **68.8%** of winners in the held-out 2025–26 season. That beat every simple baseline but still fell short of Vegas (**69.8%**). None of the betting strategies made money.

![Streamlit game explorer](figures/app_screenshot.png)

## Questions

- **H1:** A model using pregame team features will beat simple baselines (home team, better record, Elo).
- **H2:** The model will not consistently beat the Vegas spread, because betting markets are mostly efficient.
- **Q1:** Which factors matter most?
- **Q2:** Does Vegas misprice situations such as back-to-backs?
- **Q3:** Has home-court advantage declined?

## Data

| Source | What | Coverage |
|---|---|---|
| [nba_api](https://github.com/swar/nba_api) (official NBA stats) | Team game logs | 2014–15 to 2025–26 regular seasons, 14,429 games |
| Kaggle NBA historical betting odds | Closing point spread and total | Same seasons |

The odds file has no moneyline after January 2023, so every comparison against Vegas uses the **point spread**, converted to a home-team win probability. Scores come from the official NBA data. Every game matched between the two sources, and only 6 had slightly different scores, all with the same winner.

**Split:** training and validation use 2014–15 through 2024–25. The **2025–26 season (1,225 games) is the test set** and was scored once, at the end.

## Features

Every feature uses only games played *before* the game being predicted, so no future information leaks in:

- **Strength:** Elo ratings (FiveThirtyEight-style) and the Elo win probability
- **Recent form:** net, offensive and defensive rating over the last 5 and 10 games and the season; win %; streak
- **Schedule:** rest days, back-to-backs, games in the last 7 days, and travel distance

Most features are home-minus-away differences. The 10 neutral-site games are left out as prediction targets.

## Results

### Model selection (validation on 2023–24 and 2024–25, each trained on earlier seasons)

| Model | Accuracy | Log loss |
|---|---|---|
| Vegas spread | 69.0% | 0.581 |
| **Logistic regression** (C = 1.0, older seasons down-weighted) | **66.4%** | **0.604** |
| Random forest | 66.4% | 0.611 |
| Gradient boosting | 66.2% | 0.613 |
| Elo | 64.7% | 0.624 |

Models were compared by log loss. Logistic regression did best, so it became the final model.

### Final test: 2025–26 season

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| Vegas spread | 69.8% | 0.570 | 0.194 |
| **Logistic regression (final)** | **68.8%** | **0.593** | **0.203** |
| Elo | 67.6% | 0.606 | 0.209 |
| Better record | 67.4% | – | – |
| Always pick home team | 55.4% | 0.688 | 0.247 |

Both hypotheses held. The model beat every baseline (H1), and Vegas was still more accurate and better calibrated (H2). In the 176 games where the model and Vegas picked different winners, Vegas was right 53.4% of the time. In games with no back-to-back, the model was slightly ahead (70.8% vs 69.9%). It fell clearly behind when a team was on a back-to-back, and in January (59.7% vs 66.2%). Those are the games where knowing which players will sit matters most.

![Accuracy by month](figures/13_test_accuracy_by_month.png)

### What drives predictions (Q1)

The SHAP values below are exact, because the model is linear. The Elo gap matters far more than anything else, followed by win % and net rating. Back-to-backs are the most important schedule factor.

![SHAP importance](figures/15_shap_importance.png)

### Does Vegas misprice back-to-backs? (Q2)

No. In every rest situation, the spread's error averaged under 1 point, and no difference was statistically significant (all p > 0.05).

### Home-court advantage (Q3)

The home team won 58.4% of games before COVID and about 55% since.

![Home court by season](figures/02_home_court_by_season.png)

### Betting simulation

Each strategy started with $1,000 and bet against the spread at standard −110 odds, where breaking even takes a 52.4% win rate:

| Strategy | Bets | Win rate | Final bankroll |
|---|---|---|---|
| Flat $10, every game | 1,215 | 48.6% | $133 |
| Flat $10, only when model and Vegas differ by 3+ points | 480 | 52.3% | $992 |
| Quarter Kelly | 1,010 | 48.5% | $53 |

Quarter Kelly climbed to about $1,800 by early January and then collapsed, because it bet bigger on edges that weren't real. In 10,000 simulated coin-flip seasons, 83% did at least as well as the model, so there is no evidence of betting skill.

![Bankroll](figures/14_bankroll.png)

## Limitations

- **No player information.** The model can't see injuries or rest decisions, and that likely explains most of the gap with Vegas. The clearest example came on the last day of the season: the model gave Boston a 76.7% chance against Orlando, while the spread gave Boston 16.4%, most likely because Boston was expected to rest its starters.
- Vegas probabilities come from converting the spread, because the moneyline is missing after 2023.
- One test season is a small sample for judging betting results.
- Travel distances use approximate arena locations.

**Future work:** add injury and lineup data, compare against opening lines instead of closing lines, and test across more seasons.

## Repository layout

```
collect_games.py          # pulls team game logs from nba_api -> data/raw, data/processed
data_cleaning.ipynb       # merges odds, checks scores, builds games_with_odds.csv
feat_engr.ipynb           # pregame features (Elo, form, rest, travel) -> features.csv
eda.ipynb                 # exploratory analysis, figures 01–09
modeling.ipynb            # model selection on validation seasons, figures 10–11
final_evaluation.ipynb    # one-time test on 2025–26, betting sim, SHAP, figures 12–15
app.py                    # Streamlit explorer for the test season
data/processed/           # cleaned data, features, predictions, results
models/final_model.joblib # trained logistic regression
figures/                  # all saved plots
```

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

To browse the results right away, run the app. It only needs the files already in `data/processed/`:

```bash
streamlit run app.py
```

To rebuild everything from scratch:

1. `python collect_games.py` downloads the NBA game logs. Seasons already saved in `data/raw/` are skipped.
2. Download the Kaggle NBA historical betting odds dataset and save it as `data/raw/nba_2008-2026.csv`. It isn't included in this repo.
3. Run the notebooks in this order: `data_cleaning` → `feat_engr` → `eda` → `modeling` → `final_evaluation`.

## References

- FiveThirtyEight, *How Our NBA Predictions Work*.
- Loeffelholz, B., Bednar, E., and Bauer, K. W. (2009). Predicting NBA Games Using Neural Networks. *Journal of Quantitative Analysis in Sports*, 5(1).
- [nba_api](https://github.com/swar/nba_api)
- NBA historical betting odds dataset, Kaggle.
