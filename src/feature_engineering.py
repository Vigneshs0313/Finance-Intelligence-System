"""Every feature uses only data known at the close of day t."""
import numpy as np
import pandas as pd

def build_features(df: pd.DataFrame):
    close = df["Close"]
    ret = close.pct_change()
    x = pd.DataFrame(index=df.index)
    x["return_1d"] = ret                                        # latest momentum
    for n in (1, 5, 10, 20):
        x[f"close_vs_lag_{n}"] = close / close.shift(n) - 1     # move over n days
    for n in (5, 10, 20, 50):
        x[f"close_vs_ma_{n}"] = close / close.rolling(n).mean() - 1  # distance from trend
    x["volatility_20d"] = ret.rolling(20).std()                 # recent risk
    x["volume_change"] = df["Volume"].pct_change()              # change in activity
    x["range_pct"] = (df["High"] - df["Low"]) / close           # intraday spread
    x = x.replace([np.inf, -np.inf], np.nan)
    y = close.shift(-1) / close - 1                             # next trading day's return
    return x, y
