import pandas as pd
import numpy as np

def add_result(df: pd.DataFrame) -> pd.DataFrame:
    res = np.sign(df['FTHG'] - df['FTAG'])  # 1=home win, 0=draw, -1=away win
    out = df.copy()
    out['result'] = res.replace({-1:-1, 0:0, 1:1})
    return out

def compute_team_form(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    # Build home view
    home = df[['Date','HomeTeam','AwayTeam','FTHG','FTAG','result']].copy()
    home['Team'] = home['HomeTeam']; home['GF'] = home['FTHG']; home['GA'] = home['FTAG']; home['is_home'] = 1
    # Build away view
    away = df[['Date','HomeTeam','AwayTeam','FTHG','FTAG','result']].copy()
    away['Team'] = away['AwayTeam']; away['GF'] = away['FTAG']; away['GA'] = away['FTHG']; away['is_home'] = 0

    logs = pd.concat([home, away], ignore_index=True).sort_values(['Team','Date']).reset_index(drop=True)

    # Rolling per team
    logs['win_flag'] = (logs['GF'] > logs['GA']).astype(int)
    logs['draw_flag'] = (logs['GF'] == logs['GA']).astype(int)

    for col in ['GF','GA','win_flag']:
        logs[f'roll_{col}'] = logs.groupby('Team')[col].rolling(k, min_periods=1).mean().reset_index(level=0, drop=True)

    # Use only prior info (shift by 1)
    for col in ['roll_GF','roll_GA','roll_win_flag']:
        logs[col] = logs.groupby('Team')[col].shift(1)

    # Merge back
    feat_home = logs[logs['is_home']==1][['Date','HomeTeam','roll_GF','roll_GA','roll_win_flag']].rename(
        columns={'roll_GF':'home_roll_gf','roll_GA':'home_roll_ga','roll_win_flag':'home_roll_winrate'})
    feat_away = logs[logs['is_home']==0][['Date','AwayTeam','roll_GF','roll_GA','roll_win_flag']].rename(
        columns={'roll_GF':'away_roll_gf','roll_GA':'away_roll_ga','roll_win_flag':'away_roll_winrate'})

    out = df.merge(feat_home, on=['Date','HomeTeam'], how='left').merge(feat_away, on=['Date','AwayTeam'], how='left')
    out = out.fillna(out.median(numeric_only=True))
    return out

def build_features(df: pd.DataFrame):
    df = add_result(df)
    df = compute_team_form(df, k=5)
    X = df[['home_roll_gf','home_roll_ga','home_roll_winrate','away_roll_gf','away_roll_ga','away_roll_winrate']].copy()
    y = df['result']
    return X, y, df
