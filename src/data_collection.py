"""Phase 1: download daily NSE stock data from Yahoo Finance using yfinance."""
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume"]
ORDER = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _end_date() -> pd.Timestamp:
    """yfinance's end date is exclusive. Include today only after 16:00 IST,
    so that a half-finished trading day is never saved as a closing price."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.normalize().tz_localize(None)
    return today + timedelta(days=1) if now.hour >= 16 else today


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Flatten columns, clean dates and sort. Does not fill or invent values."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Keep the level holding the price names, whichever position it is in
        level = next(i for i in range(df.columns.nlevels)
                     if "Close" in df.columns.get_level_values(i))
        df.columns = df.columns.get_level_values(level)
    df.columns = [str(c).strip().title() for c in df.columns]
    df.index.name = "Date"
    df = df.reset_index()

    dates = pd.to_datetime(df["Date"])
    if dates.dt.tz is not None:
        # Keep the Indian calendar date, then drop the timezone
        dates = dates.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["Date"] = dates.dt.normalize()

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Download is missing columns: {missing}")
    return df[[c for c in ORDER if c in df.columns]].sort_values("Date").reset_index(drop=True)


def fetch_stock_data(ticker: str, years: int = 5, retries: int = 3) -> pd.DataFrame:
    """Download `years` of daily data for one ticker, e.g. 'TCS.NS'."""
    end = _end_date()
    start = end - pd.DateOffset(years=years)
    last_error = "empty response"
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                              end=end.strftime("%Y-%m-%d"), interval="1d",
                              auto_adjust=False, progress=False)
            if raw is not None and not raw.empty:
                df = normalize(raw)
                if df["Close"].notna().any():
                    return df
                last_error = "all closing prices are empty"
        except Exception as exc:  # network and Yahoo errors vary in type
            last_error = repr(exc)
        print(f"Attempt {attempt}/{retries} failed: {last_error}")
        if attempt < retries:
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {ticker}: {last_error}")


def report(df: pd.DataFrame) -> None:
    """Print the checks needed to verify Phase 1."""
    print("\nFIRST 5 ROWS\n", df.head().to_string(index=False))
    print("\nLAST 5 ROWS\n", df.tail().to_string(index=False))
    print("\nSHAPE:", df.shape)
    print("\nCOLUMN INFORMATION")
    df.info()
    print("\nMISSING VALUES\n", df.isna().sum().to_string())
    print("\nDUPLICATE DATES:", int(df["Date"].duplicated().sum()))
    weekdays = pd.bdate_range(df["Date"].min(), df["Date"].max())
    gaps = weekdays.difference(pd.DatetimeIndex(df["Date"]))
    print(f"\nWEEKDAYS WITHOUT DATA: {len(gaps)} (NSE holidays or gaps in Yahoo's data)")
    print([d.strftime("%Y-%m-%d") for d in gaps])
    print("\nRANGE:", df["Date"].min().date(), "to", df["Date"].max().date())
    jumps = df.loc[df["Close"].pct_change(fill_method=None).abs() > 0.07, ["Date", "Close"]]
    print("\nDAILY MOVES ABOVE 7% (inspect in Phase 2, do not delete)")
    print(jumps.to_string(index=False) if len(jumps) else "None")


def save(df: pd.DataFrame, path: str = "data/raw/stock_data.csv") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows to {out}")
    return out


if __name__ == "__main__":
    data = fetch_stock_data("RELIANCE.NS")
    report(data)
    save(data)
