"""Quality checks and cleaning. Real price moves are never removed."""
import pandas as pd

PRICES = ["Open", "High", "Low", "Close"]

def clean(raw: pd.DataFrame):
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in PRICES + ["Adj Close", "Volume"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    summary = {"Original rows": len(df), "Missing values": int(df.isna().sum().sum()),
               "Duplicate dates": int(df["Date"].duplicated().sum())}
    df = df.dropna(subset=["Date", *PRICES, "Volume"]).drop_duplicates("Date").sort_values("Date")
    ok = (df[PRICES] > 0).all(axis=1) & (df["Volume"] >= 0)
    summary["Rows with non-positive price or negative volume"] = int((~ok).sum())
    df = df[ok].reset_index(drop=True)
    bad = (df["High"] < df[["Open", "Close", "Low"]].max(axis=1) - 0.01) | \
          (df["Low"] > df[["Open", "Close"]].min(axis=1) + 0.01)
    summary["Inconsistent OHLC rows (kept, review)"] = int(bad.sum())
    summary["Zero-volume rows (kept, review)"] = int((df["Volume"] == 0).sum())
    summary["Daily moves above 7% (kept, review)"] = int((df["Close"].pct_change().abs() > 0.07).sum())
    summary["Final rows"] = len(df)
    return df, summary
