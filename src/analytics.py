"""Statistics, insights, saved charts and the PDF report."""
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

def period_returns(df, freq):
    last = df.set_index("Date")["Close"].resample(freq).last()
    prev = last.shift(1)
    prev.iloc[0] = df["Close"].iloc[0]   # first period starts at the first close
    return (last / prev - 1) * 100

def statistics(df):
    d = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    d["Daily return %"] = df["Close"].pct_change() * 100
    t = d.describe().T.rename(columns={"50%": "median"})
    t["variance"] = d.var()
    return t.round(3)

def insights(df):
    c, r = df["Close"], df["Close"].pct_change().dropna()
    hi, lo = df.loc[df["High"].idxmax()], df.loc[df["Low"].idxmin()]
    m, y = period_returns(df, "ME"), period_returns(df, "YE")
    return [
        f"Price return from {df.Date.iloc[0]:%d %b %Y} to {df.Date.iloc[-1]:%d %b %Y}: {(c.iloc[-1]/c.iloc[0]-1)*100:.1f}% (dividends excluded).",
        f"Highest price ₹{hi.High:,.2f} on {hi.Date:%d %b %Y}; lowest ₹{lo.Low:,.2f} on {lo.Date:%d %b %Y}.",
        f"Average daily volume: {df.Volume.mean():,.0f} shares.",
        f"Annualised volatility: {r.std()*np.sqrt(252)*100:.1f}%. Largest daily rise {r.max()*100:.1f}%, largest fall {r.min()*100:.1f}%.",
        f"Positive months: {(m > 0).sum()} of {len(m)}. Best {m.max():.1f}% ({m.idxmax():%b %Y}), worst {m.min():.1f}% ({m.idxmin():%b %Y}).",
        "Yearly returns (first and last years are partial): " + ", ".join(f"{i.year}: {v:.1f}%" for i, v in y.items()) + ".",
    ]

LIMITS = ["Uses only past price and volume; news, earnings and market-wide events are ignored.",
          "Corporate actions such as demergers can appear as artificial price moves.",
          "A high R² on price levels mostly reflects that tomorrow's price is close to today's.",
          "Estimates are experimental and are not investment advice."]

def model_summary(b):
    s = b["scores"][b["best"]]
    verdict = "beat" if b["beats_baseline"] else "did not beat"
    return (f"{b['best']} had the lowest validation error among the ML models and {verdict} the previous-close "
            f"baseline in validation. Test MAE ₹{s['MAE']:.2f}, RMSE ₹{s['RMSE']:.2f}, R² {s['R2']:.3f}.")

def save_charts(df, b, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    s = df.set_index("Date"); r = s["Close"].pct_change() * 100; figs = []
    def fig(name, title, ylabel, draw):
        f, ax = plt.subplots(figsize=(11, 5)); draw(ax)
        ax.set_title(f"{b['ticker']}: {title}"); ax.set_ylabel(ylabel); f.tight_layout()
        f.savefig(folder / f"{b['ticker']}_{name}.png", dpi=120); figs.append(f)
    def lines(data):
        return lambda ax: data.plot(ax=ax)
    fig("price", "close and moving averages", "₹", lines(pd.DataFrame(
        {"Close": s.Close, **{f"MA{n}": s.Close.rolling(n).mean() for n in (20, 50, 200)}})))
    fig("ohlc", "open, high, low, close (last 120 days)", "₹", lines(s[["Open", "High", "Low", "Close"]].tail(120)))
    fig("volume", "trading volume", "Shares", lines(s.Volume))
    fig("returns", "daily returns", "%", lines(r))
    fig("distribution", "daily return distribution", "Days", lambda ax: sns.histplot(r.dropna(), bins=60, ax=ax))
    fig("volatility", "20-day annualised volatility", "%", lines(r.rolling(20).std() * np.sqrt(252)))
    fig("correlation", "correlation (price and volume changes)", "", lambda ax: sns.heatmap(
        s[["Open", "High", "Low", "Close", "Volume"]].pct_change().corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax))
    for freq, name, fmt in (("ME", "monthly", "%b %y"), ("YE", "yearly", "%Y")):
        p = period_returns(df, freq); p.index = p.index.strftime(fmt)
        fig(name, f"{name} returns", "%", lambda ax: p.plot.bar(ax=ax))
    t = pd.DataFrame(b["test"]).set_index("Date")
    fig("predictions", "actual and predicted close (test period)", "₹", lines(t[["Actual", b["best"]]]))
    fig("errors", "prediction errors", "Days", lambda ax: sns.histplot(t["Actual"] - t[b["best"]], bins=40, ax=ax))
    fig("models", "test RMSE by model", "₹", lambda ax: pd.DataFrame(b["scores"]).T["RMSE"].plot.bar(ax=ax, rot=0))
    tree = "Random Forest"
    fig("importance", f"{tree} feature importance", "Share", lambda ax: pd.Series(b["importance"][tree]).sort_values().plot.barh(ax=ax))
    return figs

def pdf_report(df, quality, b, path, charts, shots="screenshots"):
    figs = save_charts(df, b, charts)
    def page(pdf, title, lines):
        f = plt.figure(figsize=(8.27, 11.69)); f.text(.08, .95, title, size=15, weight="bold"); y = .91
        for line in lines:
            for part in textwrap.wrap(line.replace("₹", "Rs "), 88) or [""]:
                f.text(.08, y, part, size=10); y -= .019
            y -= .008
        pdf.savefig(f); plt.close(f)
    with PdfPages(path) as pdf:
        page(pdf, f"Finance Intelligence: {b['ticker']}", [
            "Introduction: this project analyses daily NSE stock data and tests machine learning forecasts.",
            "Problem: investors need a clear view of price behaviour and an honest test of whether it can be predicted.",
            "Objectives: analyse history, measure risk, compare models with a baseline and present results in a dashboard.",
            f"Dataset: Yahoo Finance through yfinance, {len(df)} daily rows, {df.Date.min():%d %b %Y} to {df.Date.max():%d %b %Y}.",
            "Cleaning: " + "; ".join(f"{k}: {v}" for k, v in quality.items()) + "."])
        page(pdf, "Method", [
            "Features (known at day t): returns over 1, 5, 10 and 20 days; distance from 5, 10, 20 and 50-day averages; volatility; volume change; high-low range.",
            "Target: next trading day's close, modelled as a return and converted back to a price.",
            "Models: Linear Regression, Decision Tree, Random Forest, compared with a previous-close baseline.",
            "Validation: 5-fold walk-forward on the first 80% of rows; final scores on the last 20%.", model_summary(b)])
        page(pdf, "Statistics and findings", insights(df) + [f"{i}: mean {r['mean']:,.2f}, median {r['median']:,.2f}, min {r['min']:,.2f}, Q1 {r['25%']:,.2f}, Q3 {r['75%']:,.2f}, max {r['max']:,.2f}, std {r['std']:,.2f}, variance {r['variance']:,.2f}" for i, r in statistics(df).iterrows()])
        page(pdf, "Model comparison", [f"{n}: validation RMSE {s['CV RMSE']:.2f}; test MAE {s['MAE']:.2f}, RMSE {s['RMSE']:.2f}, R² {s['R2']:.3f}" for n, s in b["scores"].items()])
        for f in figs:
            pdf.savefig(f); plt.close(f)
        for img in sorted(Path(shots).glob("*.[pj][np]g")):
            f, ax = plt.subplots(figsize=(11, 7)); ax.imshow(plt.imread(img)); ax.set_title(f"Dashboard: {img.stem}"); ax.axis("off")
            pdf.savefig(f); plt.close(f)
        page(pdf, "Conclusion, limitations and future scope", [model_summary(b), *LIMITS,
             "Future scope: add index and sector data, news sentiment, and periodic retraining."])
