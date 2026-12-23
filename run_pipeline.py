"""Download, clean, train and report. Run: python run_pipeline.py"""
import json
from importlib.metadata import version
import pandas as pd
from src import analytics, data_collection, model_training, preprocessing

TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]
done = []
for t in TICKERS:
    try:
        raw = data_collection.fetch_stock_data(t)
        data_collection.save(raw, f"data/raw/{'stock_data' if t == TICKERS[0] else t}.csv")
        df, quality = preprocessing.clean(raw)
        if len(df) < 300:
            raise ValueError(f"only {len(df)} rows")
        df.to_csv(f"data/processed/{t}.csv", index=False)
        bundle = model_training.train(df, t)
        model_training.save(bundle, f"models/{t}.joblib")
        json.dump({k: bundle[k] for k in ("best", "scores", "features", "trained_to", "sklearn", "beats_baseline")} | {"quality": quality},
                  open(f"models/{t}.json", "w"), indent=2)
        if t == TICKERS[0]:
            analytics.pdf_report(df, quality, bundle, "reports/final_project_report.pdf", "visualizations")
        print(t, quality, pd.DataFrame(bundle["scores"]).T.round(3), analytics.model_summary(bundle), sep="\n")
        done.append(t)
    except Exception as e:
        print(f"FAILED {t}: {e!r}")

pk = ["streamlit", "pandas", "numpy", "scikit-learn", "joblib", "plotly", "matplotlib", "seaborn", "yfinance"]
lines = []
for p in pk:
    try:
        lines.append(f"{p}=={version(p)}\n")
    except Exception:
        lines.append(p + "\n")
open("requirements.txt", "w").write("".join(lines))
print("\nTrained:", done)
