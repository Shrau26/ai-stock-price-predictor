"""
train_model.py — Stock Price Predictor: Model Training Script
Trains Linear Regression, Random Forest, and LSTM models on historical stock data.
"""

import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import joblib
import json
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ─── Config ───────────────────────────────────────────────────────────────────
DEFAULT_TICKER   = "AAPL"
START_DATE       = "2018-01-01"
END_DATE         = "2024-12-31"
LOOKBACK         = 60          # days of history for LSTM sequences
MODELS_DIR       = "models"
DATA_DIR         = "data"

# ─── Helpers ──────────────────────────────────────────────────────────────────

def fetch_data(ticker: str = DEFAULT_TICKER,
               start: str  = START_DATE,
               end: str    = END_DATE) -> pd.DataFrame:
    print(f"\n[1/5] Fetching data for {ticker} …")
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'.")
    df.dropna(inplace=True)
    # Flatten MultiIndex columns that yfinance sometimes returns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.to_csv(f"{DATA_DIR}/{ticker}_raw.csv")
    print(f"    Fetched {len(df)} rows  ({df.index[0].date()} → {df.index[-1].date()})")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MA_10"]  = df["Close"].rolling(10).mean()
    df["MA_20"]  = df["Close"].rolling(20).mean()
    df["MA_50"]  = df["Close"].rolling(50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"]   = df["EMA_12"] - df["EMA_26"]

    delta    = df["Close"].diff()
    gain     = delta.clip(lower=0).rolling(14).mean()
    loss     = (-delta.clip(upper=0)).rolling(14).mean()
    rs       = gain / (loss + 1e-9)
    df["RSI"]  = 100 - (100 / (1 + rs))

    df["Volatility"] = df["Close"].rolling(10).std()
    df["Return_1d"]  = df["Close"].pct_change(1)
    df["Return_5d"]  = df["Close"].pct_change(5)
    df.dropna(inplace=True)
    return df


def prepare_ml_data(df: pd.DataFrame):
    """Prepare feature matrix for LR / RF models."""
    feature_cols = [
        "Open", "High", "Low", "Volume",
        "MA_10", "MA_20", "MA_50",
        "EMA_12", "EMA_26", "MACD",
        "RSI", "Volatility", "Return_1d", "Return_5d",
    ]
    X = df[feature_cols].values
    y = df["Close"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = df.index[split:]
    return X_train, X_test, y_train, y_test, dates_test, feature_cols


def prepare_lstm_data(df: pd.DataFrame, lookback: int = LOOKBACK):
    """Build overlapping sequences for the LSTM."""
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["Close"]].values)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback : i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = df.index[lookback + split :]

    X_train = X_train.reshape(-1, lookback, 1)
    X_test  = X_test.reshape(-1, lookback, 1)
    return X_train, X_test, y_train, y_test, scaler, dates_test


def evaluate(y_true, y_pred, name: str) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    print(f"    {name:20s}  RMSE={rmse:.4f}  MAE={mae:.4f}  MAPE={mape:.2f}%")
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "MAPE": round(mape, 4)}

# ─── Model trainers ───────────────────────────────────────────────────────────

def train_linear_regression(X_train, y_train, X_test, y_test, dates_test):
    print("\n[3/5] Training Linear Regression …")
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = evaluate(y_test, preds, "Linear Regression")
    joblib.dump(model, f"{MODELS_DIR}/linear_regression.pkl")
    return preds, metrics


def train_random_forest(X_train, y_train, X_test, y_test, dates_test):
    print("\n[4/5] Training Random Forest …")
    model = RandomForestRegressor(n_estimators=200, max_depth=10,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = evaluate(y_test, preds, "Random Forest")
    joblib.dump(model, f"{MODELS_DIR}/random_forest.pkl")
    return preds, metrics


def build_lstm():
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_lstm(X_train, y_train, X_test, y_test, scaler, dates_test):
    print("\n[5/5] Training LSTM …")
    model = build_lstm()
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=60, batch_size=32,
        validation_split=0.1,
        callbacks=[es], verbose=0,
    )
    preds_scaled = model.predict(X_test, verbose=0).flatten()
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    metrics = evaluate(actual, preds, "LSTM")
    model.save(f"{MODELS_DIR}/lstm_model.keras")
    joblib.dump(scaler, f"{MODELS_DIR}/lstm_scaler.pkl")
    return preds, actual, metrics

# ─── Main ─────────────────────────────────────────────────────────────────────

def train(ticker: str = DEFAULT_TICKER):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    # 1 – Fetch
    raw_df = fetch_data(ticker)

    # 2 – Features
    print("\n[2/5] Engineering features …")
    df = add_features(raw_df)
    df.to_csv(f"{DATA_DIR}/{ticker}_features.csv")
    print(f"    Feature rows: {len(df)}")

    # 3 – ML data
    X_tr, X_te, y_tr, y_te, dates_te, feature_cols = prepare_ml_data(df)

    # 4 – Train models
    lr_preds, lr_metrics   = train_linear_regression(X_tr, y_tr, X_te, y_te, dates_te)
    rf_preds, rf_metrics   = train_random_forest(X_tr, y_tr, X_te, y_te, dates_te)

    # 5 – LSTM
    X_tr_l, X_te_l, y_tr_l, y_te_l, scaler, dates_te_l = prepare_lstm_data(df)
    lstm_preds, lstm_actual, lstm_metrics = train_lstm(
        X_tr_l, y_tr_l, X_te_l, y_te_l, scaler, dates_te_l
    )

    # 6 – Save predictions & metadata
    pd.DataFrame({
        "Date":    dates_te,
        "Actual":  y_te,
        "LR_Pred": lr_preds,
        "RF_Pred": rf_preds,
    }).set_index("Date").to_csv(f"{DATA_DIR}/{ticker}_ml_predictions.csv")

    pd.DataFrame({
        "Date":        dates_te_l,
        "Actual":      lstm_actual,
        "LSTM_Pred":   lstm_preds,
    }).set_index("Date").to_csv(f"{DATA_DIR}/{ticker}_lstm_predictions.csv")

    metrics_all = {
        "ticker": ticker,
        "LinearRegression": lr_metrics,
        "RandomForest":     rf_metrics,
        "LSTM":             lstm_metrics,
    }
    with open(f"{MODELS_DIR}/metrics_{ticker}.json", "w") as f:
        json.dump(metrics_all, f, indent=2)

    # Save feature column list for app.py
    joblib.dump(feature_cols, f"{MODELS_DIR}/feature_cols.pkl")

    print(f"\n✅ Training complete. All artefacts saved to ./{MODELS_DIR}/")
    return metrics_all


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TICKER
    results = train(ticker)
    print("\nModel Comparison Summary:")
    print(json.dumps(results, indent=2))
