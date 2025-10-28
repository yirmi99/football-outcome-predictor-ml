import pandas as pd

def load_matches(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rename = {
        'HomeTeam':'HomeTeam',
        'AwayTeam':'AwayTeam',
        'FTHG':'FTHG',
        'FTAG':'FTAG',
        'Date':'Date',
    }
    df = df.rename(columns=rename)
    needed = ['HomeTeam','AwayTeam','FTHG','FTAG']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.sort_values('Date')
    return df.reset_index(drop=True)
