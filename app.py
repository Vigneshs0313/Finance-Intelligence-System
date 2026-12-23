from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src import analytics
from src.feature_engineering import build_features

st.set_page_config(page_title="Finance Intelligence", layout="wide")
ROOT = Path(__file__).parent

@st.cache_data
def load_data(t, stamp):
    return pd.read_csv(ROOT / f"data/processed/{t}.csv", parse_dates=["Date"])

@st.cache_resource
def load_model(t, stamp):
    return joblib.load(ROOT / f"models/{t}.joblib")

def show(fig, title, y=""):
    fig.update_layout(title=title, yaxis_title=y, template="plotly_dark", legend_title_text="",
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig)

tickers = sorted(p.stem for p in (ROOT / "data/processed").glob("*.csv"))
st.sidebar.title("Finance Intelligence")
if not tickers:
    st.error("No data found. Run `python run_pipeline.py` first."); st.stop()
t = st.sidebar.selectbox("Stock", tickers, index=tickers.index("RELIANCE.NS") if "RELIANCE.NS" in tickers else 0)
page = st.sidebar.radio("Page", ["Market overview", "Market analytics", "Prediction", "Model performance", "Insights and report"])
full = load_data(t, (ROOT / f"data/processed/{t}.csv").stat().st_mtime)
if len(full) < 2:
    st.error("This dataset is empty. Run the pipeline again."); st.stop()
mp = ROOT / f"models/{t}.joblib"
bundle = None
if mp.exists():
    try:
        bundle = load_model(t, mp.stat().st_mtime)
    except Exception as e:
        st.sidebar.error(f"Model could not be loaded: {e}")
st.title(f"{t.replace('.NS', '')}: {page.lower()}")
st.caption(f"NSE ticker {t}. Historical data up to {full.Date.max():%d %b %Y}, not live.")

df = full
if page in ("Market overview", "Market analytics"):
    lo, hi = full.Date.min().date(), full.Date.max().date()
    pick = st.sidebar.date_input("Date range", (lo, hi), lo, hi)
    if len(pick) == 2:
        df = full[full.Date.dt.date.between(*pick)]
    if len(df) < 2:
        st.warning("Choose a range with at least two trading days."); st.stop()

if page == "Market overview":
    last, prev = full.iloc[-1], full.iloc[-2]
    change = last.Close - prev.Close
    a, b, c = st.columns(3)
    a.metric("Latest close", f"₹{last.Close:,.2f}", f"{change:+.2f} ({change / prev.Close:+.2%})")
    b.metric("Previous close", f"₹{prev.Close:,.2f}")
    c.metric("Volume", f"{last.Volume:,.0f}")
    show(px.line(df, x="Date", y="Close"), "Closing price", "₹")

elif page == "Market analytics":
    s = df.set_index("Date"); r = s.Close.pct_change() * 100
    tabs = st.tabs(["Price", "Volume", "Returns and risk", "Periods", "Correlation"])
    with tabs[0]:
        ma = st.multiselect("Moving averages (days)", [20, 50, 200], [20, 50])
        d = full.set_index("Date").Close
        lines = pd.DataFrame({"Close": d, **{f"MA{n}": d.rolling(n).mean() for n in ma}}).loc[s.index]
        show(px.line(lines), "Trend: moving averages smooth daily noise", "₹")
        show(go.Figure(go.Candlestick(x=s.index, open=s.Open, high=s.High, low=s.Low, close=s.Close)), "Open, high, low, close", "₹")
    with tabs[1]:
        show(px.bar(s, y="Volume"), "Shares traded per day", "Shares")
        st.write(f"Average {s.Volume.mean():,.0f}; busiest day {s.Volume.idxmax():%d %b %Y} ({s.Volume.max():,.0f}).")
    with tabs[2]:
        show(px.line(r), "Daily returns", "%")
        show(px.histogram(r.dropna(), nbins=60), "Spread of daily returns", "Days")
        show(px.line(r.rolling(20).std() * np.sqrt(252)), "20-day annualised volatility", "%")
        st.write(f"Mean daily return {r.mean():.3f}%, standard deviation {r.std():.2f}%.")
    with tabs[3]:
        for freq, name, fmt in (("ME", "Monthly", "%b %Y"), ("YE", "Yearly", "%Y")):
            p = analytics.period_returns(df, freq)
            show(px.bar(x=p.index.strftime(fmt), y=p.values), f"{name} returns (edge periods may be partial)", "%")
            st.write(f"{(p > 0).sum()} of {len(p)} periods were positive.")
    with tabs[4]:
        show(px.imshow(s[["Open", "High", "Low", "Close", "Volume"]].pct_change().corr(), text_auto=".2f",
                       zmin=-1, zmax=1, color_continuous_scale="RdBu_r"), "Correlation of daily changes")
        st.write("Values near 1 move together; near 0 show little linear relationship. Correlation is not causation.")
    st.dataframe(analytics.statistics(df))

elif page in ("Prediction", "Model performance"):
    if bundle is None:
        st.info(f"No trained model for {t}. Run the pipeline for this stock."); st.stop()
    test = pd.DataFrame(bundle["test"])
    names = list(bundle["models"])
    name = st.selectbox("Model", names, index=names.index(bundle["best"]))
    if page == "Prediction":
        x, _ = build_features(full)
        row = x[bundle["features"]].iloc[[-1]]
        if row.isna().any(axis=None) or str(full.Date.max().date()) != bundle["trained_to"]:
            st.error("Data and model do not match. Run the pipeline again."); st.stop()
        ret = float(bundle["models"][name].predict(row)[0]); last = full.Close.iloc[-1]
        a, b, c = st.columns(3)
        a.metric("Latest actual close", f"₹{last:,.2f}")
        b.metric("Estimate for next trading day", f"₹{last * (1 + ret):,.2f}")
        c.metric("Estimated change", f"{ret:+.2%}")
        st.warning(f"Experimental statistical estimate, not a guaranteed price or investment advice. "
                   f"Typical test error (MAE): ₹{bundle['scores'][name]['MAE']:.2f}.")
    else:
        st.dataframe(pd.DataFrame(bundle["scores"]).T.round(3))
        st.write(analytics.model_summary(bundle))
        st.markdown("**MAE** is the average miss in rupees. **RMSE** penalises large misses more. **R²** shows how much "
                    "price variation is explained; it looks high for prices even when a model adds little.\n\n"
                    "Models are chosen by 5-fold walk-forward validation on the first 80% of dates, then scored on the last 20%.")
    show(px.line(test, x="Date", y=["Actual", name]), "Actual and predicted close (test period)", "₹")
    if page == "Model performance":
        err = test.Actual - test[name]
        show(px.scatter(x=test.Date, y=err), "Errors over time (actual minus predicted)", "₹")
        show(px.histogram(x=err, nbins=40), "Error distribution", "Days")
        if name in bundle["importance"]:
            show(px.bar(pd.Series(bundle["importance"][name]).sort_values(), orientation="h"), "Feature importance")
        else:
            st.info("Feature importance is shown for the tree models.")

else:
    for line in analytics.insights(full):
        st.markdown(f"- {line}")
    if bundle:
        st.subheader("Model result"); st.write(analytics.model_summary(bundle))
    st.subheader("Limitations")
    for line in analytics.LIMITS:
        st.markdown(f"- {line}")
    st.subheader("Conclusion")
    st.write("Use this dashboard to understand past behaviour and risk. Treat the forecasts as a modelling experiment.")
    st.download_button("Download data (CSV)", full.to_csv(index=False), f"{t}.csv", "text/csv")
    pdf = ROOT / "reports/final_project_report.pdf"
    if pdf.exists() and t == "RELIANCE.NS":
        st.download_button("Download report (PDF)", pdf.read_bytes(), pdf.name, "application/pdf")
