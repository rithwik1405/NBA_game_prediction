'''
This file is for pulling NBA season game logs from the NBA stats API.
'''

import time
import pandas as pd
from pathlib import Path

from nba_api.stats.endpoints import leaguegamelog

RAW= Path("data/raw")
PROC=Path("data/processed")

RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True) 

SEASONS = ["2014-15", "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
           "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

def pull_season(season, retries=3):
    """Download one season of team game logs, or load it if already saved."""
    out = RAW / f"gamelog_{season}.csv"
    if out.exists():
        print(f"{season}: loaded from disk")
        return pd.read_csv(out)
 
    for attempt in range(1, retries + 1):
        try:
            df = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="T",
                timeout=60,
            ).get_data_frames()[0]
            df["SEASON"] = season
            df.to_csv(out, index=False)
            print(f"{season}: downloaded {len(df)} rows")
            time.sleep(1.5)  
            return df
        except Exception as e:
            print(f"{season}: attempt {attempt} failed ({e}), retrying...")
            time.sleep(5 * attempt)
 
    raise RuntimeError(f"Could not download {season}")
 
 
def to_games(team_games):
    """Turn two rows per game (one per team) into one row per game."""
    tg = team_games.copy()
    tg["IS_HOME"] = tg["MATCHUP"].str.contains("vs.", regex=False)
 
    keep = ["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "PTS"]
    home = tg[tg["IS_HOME"]][keep]
    away = tg[~tg["IS_HOME"]][["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS"]]
 
    games = home.merge(away, on="GAME_ID", suffixes=("_HOME", "_AWAY"))
    games = games.rename(columns={
        "TEAM_ABBREVIATION_HOME": "HOME_TEAM",
        "TEAM_ABBREVIATION_AWAY": "AWAY_TEAM",
    })
    games["HOME_MARGIN"] = games["PTS_HOME"] - games["PTS_AWAY"]
    games["HOME_WIN"] = (games["HOME_MARGIN"] > 0).astype(int)
    return games.sort_values("GAME_DATE").reset_index(drop=True)
 
 
def sanity_checks(team_games, games):
    print("\n=== Sanity checks ===")
    rows_per_game = team_games.groupby("GAME_ID").size()
    print("Games without exactly 2 team rows:", (rows_per_game != 2).sum())
    print("Duplicate GAME_IDs in games table:", games["GAME_ID"].duplicated().sum())
    print("Missing values in games table:", int(games.isna().sum().sum()))
    print("Ties (should be 0):", (games["HOME_MARGIN"] == 0).sum())
 
    print("\nGames per season (expect about 1230; 2019-20 and 2020-21 are shorter):")
    print(games.groupby("SEASON").size().to_string())
 
    print(f"\nTotal games: {len(games)}")
    print(f"Home win rate overall: {games['HOME_WIN'].mean():.3f}")
    print(f"Date range: {games['GAME_DATE'].min()} to {games['GAME_DATE'].max()}")
 
 
if __name__ == "__main__":
    team_games = pd.concat([pull_season(s) for s in SEASONS], ignore_index=True)
    team_games["GAME_DATE"] = pd.to_datetime(team_games["GAME_DATE"])
    team_games.to_csv(PROC / "team_games.csv", index=False)
 
    games = to_games(team_games)
    games.to_csv(PROC / "games.csv", index=False)
 
    sanity_checks(team_games, games)
    print("\nSaved data/processed/team_games.csv and data/processed/games.csv")
 