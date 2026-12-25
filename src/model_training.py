"""Select by walk-forward validation on the first 80%; score once on the last 20%."""
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from .feature_engineering import build_features

BASE = "Baseline (previous close)"

def make_models():
    return {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
            "Decision Tree": DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=5,
                                                   min_samples_leaf=10, random_state=42)}

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def train(df, ticker):
    x, y = build_features(df)
    keep = x.notna().all(axis=1) & y.notna()
    X, y, close = x[keep], y[keep], df.loc[keep, "Close"]
    actual = close * (1 + y)                    # next day's closing price
    cut = int(len(X) * 0.8)
    folds = list(TimeSeriesSplit(n_splits=5).split(X.iloc[:cut]))
    scores = {BASE: {"CV RMSE": np.mean([rmse(actual.iloc[v], close.iloc[v]) for _, v in folds])}}
    preds, fitted = {BASE: close.iloc[cut:].to_numpy()}, {}
    for name, model in make_models().items():
        cv = []
        for tr, va in folds:
            model.fit(X.iloc[tr], y.iloc[tr])
            cv.append(rmse(actual.iloc[va], close.iloc[va] * (1 + model.predict(X.iloc[va]))))
        scores[name] = {"CV RMSE": np.mean(cv)}
        model.fit(X.iloc[:cut], y.iloc[:cut])
        preds[name] = close.iloc[cut:].to_numpy() * (1 + model.predict(X.iloc[cut:]))
        fitted[name] = model
    truth = actual.iloc[cut:]
    for name, p in preds.items():
        scores[name].update({"CV RMSE": float(scores[name]["CV RMSE"]),
                             "MAE": float(mean_absolute_error(truth, p)),
                             "RMSE": rmse(truth, p), "R2": float(r2_score(truth, p))})
    best = min(fitted, key=lambda n: scores[n]["CV RMSE"])
    importance = {n: dict(zip(X.columns, map(float, fitted[n].feature_importances_)))
                  for n in ("Decision Tree", "Random Forest")}
    test = {"Date": df["Date"].shift(-1)[keep].iloc[cut:].to_numpy(),
            "Actual": truth.to_numpy(), **preds}
    # Test metrics come from the 80% fit; forecasting models are then refit on all rows
    for model in fitted.values():
        model.fit(X, y)
    return {"ticker": ticker, "models": fitted, "best": best, "scores": scores,
            "features": list(X.columns), "importance": importance, "test": test,
            "beats_baseline": scores[best]["CV RMSE"] < scores[BASE]["CV RMSE"],
            "trained_to": str(df["Date"].max().date()), "sklearn": sklearn.__version__}

def save(bundle, path):
    joblib.dump(bundle, path, compress=3)
