# Finance Intelligence & Stock Market Analytics and Prediction System

## Overview
A Streamlit dashboard that analyses five years of daily NSE stock data and tests next-day closing price forecasts.

## Problem statement and objectives
Show how a stock has behaved (trend, volume, risk, correlations) and test honestly whether machine learning beats a simple previous-close baseline.

## Features
Market overview, analytics, prediction, model performance, insights with CSV and PDF downloads. Six stocks, one model per stock.

## Technologies
Python, Pandas, NumPy, yfinance, scikit-learn, Plotly, Matplotlib, Seaborn, Joblib, Streamlit.

## Data source
Yahoo Finance through yfinance.

## Architecture
`data_collection` → `preprocessing` → `feature_engineering` → `model_training` → `analytics` / `app.py`

## Install and run
    pip install -r requirements.txt
    python run_pipeline.py
    streamlit run app.py

## Methodology
Features use only data known at day t. Models predict the next-day return, converted to a price. Linear Regression, Decision Tree and Random Forest are compared using 5-fold walk-forward validation on the first 80% of rows and tested on the last 20%. Forecasting models are then refit on all rows.

## Results
Add the table printed by `run_pipeline.py`.

## Screenshots
Add images from `screenshots/`.

## Deployment URL
Add after deployment.

## Limitations
Price and volume only; corporate actions can distort returns; not investment advice.

## Future improvements
Index and sector data, news sentiment, scheduled retraining.
