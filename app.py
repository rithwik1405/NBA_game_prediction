"""
NBA vs Vegas: 2025-26 season explorer
Run from the project folder:  streamlit run app.py
Needs the files saved by final_evaluation.ipynb in data/processed/
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non GUI backend; avoids macOS crashes when Streamlit draws plots
import matplotlib.pyplot as plt
import streamlit as st

DATA = Path("data/processed")

st.set_page_config(page_title="Can a Model Beat the Vegas Line?", page_icon="🏀", layout="wide")


@st.cache_data
def load():
    preds = pd.read_csv(DATA / "test_predictions.csv", parse_dates=["GAME_DATE"])
    bank = pd.read_csv(DATA / "bankroll_paths.csv", parse_dates=["date"])
    results = pd.read_csv(DATA / "test_results.csv", index_col=0)
    betting = pd.read_csv(DATA / "betting_summary.csv", index_col=0)
    return preds, bank, results, betting


preds, bank, results, betting = load()
shap_cols = [c for c in preds.columns if c.startswith("SHAP_")]

FEATURE_NAMES = {
    "ELO_PROB_HOME": "Elo win probability", "DIFF_ELO": "Elo rating gap",
    "DIFF_NET_RTG_L5": "Net rating gap, last 5", "DIFF_NET_RTG_L10": "Net rating gap, last 10",
    "DIFF_NET_RTG_SZN": "Net rating gap, season", "DIFF_ORTG_L10": "Offense gap, last 10",
    "DIFF_DRTG_L10": "Defense gap, last 10", "DIFF_WIN_PCT_L10": "Win % gap, last 10",
    "DIFF_WIN_PCT_SZN": "Win % gap, season", "DIFF_STREAK": "Streak gap",
    "DIFF_REST_DAYS": "Rest gap", "DIFF_B2B": "Back to back gap", "DIFF_GAMES_LAST_7": "Games in last 7 days gap",
    "DIFF_TRAVEL_MILES": "Travel gap", "DIFF_TRAVEL_LAST_7": "Recent travel gap",
    "HOME_B2B": "Home on back to back", "AWAY_B2B": "Away on back to back",
    "HOME_REST_DAYS": "Home rest days", "AWAY_REST_DAYS": "Away rest days",
    "AWAY_TRAVEL_MILES": "Away travel miles", "HOME_GP": "Games played", "IS_BUBBLE": "Bubble game",
}

st.title("🏀 Can a Model Beat the Vegas Line?")
st.caption("Predicting every game of the 2025 to 2026 NBA regular season with only pregame data, "
           "and comparing against the Vegas point spread.")

tab_game, tab_season = st.tabs(["Game explorer", "Season results"])

# ---------------- Game explorer ----------------
with tab_game:
    left, right = st.columns([1, 2])
    with left:
        teams = sorted(set(preds["HOME_TEAM"]) | set(preds["AWAY_TEAM"]))
        team = st.selectbox("Team", ["All teams"] + teams)
        pool = preds if team == "All teams" else preds[(preds["HOME_TEAM"] == team) | (preds["AWAY_TEAM"] == team)]
        dates = sorted(pool["GAME_DATE"].dt.date.unique())
        day = st.selectbox("Date", dates, index=len(dates) - 1)
        games = pool[pool["GAME_DATE"].dt.date == day].copy()
        games["label"] = games["AWAY_TEAM"] + " at " + games["HOME_TEAM"]
        choice = st.selectbox("Game", games["label"].tolist())
        g = games[games["label"] == choice].iloc[0]

    with right:
        home, away = g["HOME_TEAM"], g["AWAY_TEAM"]
        st.subheader(f"{away} at {home}, {g['GAME_DATE'].date()}")

        c1, c2, c3 = st.columns(3)
        c1.metric(f"My model: {home} win chance", f"{g['P_MODEL']:.0%}")
        if g["HAS_SPREAD"]:
            c2.metric(f"Vegas: {home} win chance", f"{g['P_VEGAS']:.0%}",
                      help="The point spread converted to a win probability")
            line = g["HOME_SPREAD"]
            c3.metric("Vegas spread", f"{home} {line:+.1f}" if line != 0 else "Pick'em")
        else:
            c2.metric("Vegas", "No line")

        winner = home if g["HOME_WIN"] == 1 else away
        score = f"{int(g['PTS_HOME'])} to {int(g['PTS_AWAY'])}" if g["HOME_WIN"] == 1 else f"{int(g['PTS_AWAY'])} to {int(g['PTS_HOME'])}"
        model_pick = home if g["P_MODEL"] > 0.5 else away
        st.markdown(f"**Result:** {winner} won {score}.  "
                    f"**My model picked {model_pick}** {'✅' if model_pick == winner else '❌'}")
        if g["HAS_SPREAD"]:
            vegas_pick = home if g["P_VEGAS"] > 0.5 else away
            st.markdown(f"**Vegas favored {vegas_pick}** {'✅' if vegas_pick == winner else '❌'}  |  "
                        f"Predicted margin: model {home} {g['PRED_MARGIN']:+.1f}, Vegas {home} {g['VEGAS_EXP_MARGIN']:+.1f}, "
                        f"actual {home} {g['HOME_MARGIN']:+.0f}")

        rest = []
        for side, t in [("HOME", home), ("AWAY", away)]:
            if g[f"{side}_B2B"] == 1:
                rest.append(f"{t} on the second night of a back to back")
        if rest:
            st.info("Schedule: " + "; ".join(rest))

        st.markdown("**Why the model leaned this way** (SHAP values: positive helps the home team)")
        contrib = g[shap_cols].astype(float)
        contrib.index = [FEATURE_NAMES.get(c.replace("SHAP_", ""), c.replace("SHAP_", "")) for c in shap_cols]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.barh(top.index, top.values, color=np.where(top.values > 0, "#3b6ea5", "#d1495b"))
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel(f"Pushes toward {home} (right) or {away} (left), log odds")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ---------------- Season results ----------------
with tab_season:
    st.subheader("How the model did on all 2025 to 2026 games")
    show = results.copy()
    show["accuracy"] = (show["accuracy"] * 100).round(1).astype(str) + "%"
    st.dataframe(show[["games", "accuracy", "log_loss", "brier"]], width="stretch")
    st.caption("Lower log loss and Brier score are better. 'Better record' only makes picks, so only its accuracy is meaningful.")

    st.subheader("Accuracy by month")
    p = preds[preds["HAS_SPREAD"]].copy()
    p["Month"] = p["GAME_DATE"].dt.to_period("M").dt.to_timestamp()
    p["My model"] = (p["P_MODEL"] > 0.5) == (p["HOME_WIN"] == 1)
    p["Vegas"] = (p["P_VEGAS"] > 0.5) == (p["HOME_WIN"] == 1)
    st.line_chart(p.groupby("Month")[["My model", "Vegas"]].mean() * 100)

    st.subheader("Betting against the spread")
    st.caption("Starting bankroll $1,000, all bets at standard −110 odds, so the break even win rate is 52.4%.")
    st.line_chart(bank.set_index("date"))
    bet = betting.copy()
    bet["win_rate"] = (bet["win_rate"] * 100).round(1).astype(str) + "%"
    st.dataframe(bet, width="stretch")