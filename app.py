"""
app.py — Stock Price Predictor Dashboard (Streamlit)
"""

import os, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
import joblib

# Lazy TF import so the app can start even if TF isn't installed yet
try:
    from tensorflow.keras.models import load_model as keras_load
    TF_OK = True
except Exception:
    TF_OK = False

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    color: #f1f5f9;
}
.metric-card h2 { font-size: 2rem; margin: 0; color: #38bdf8; }
.metric-card p  { margin: 0; font-size: 0.85rem; color: #94a3b8; }

.badge {
    display: inline-block;
    background: #0ea5e9;
    color: white;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 6px;
}
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Stock Predictor")
    st.markdown("---")

    ticker = st.text_input("Stock Ticker", value="AAPL",
                           placeholder="e.g. AAPL, TSLA, INFY").upper().strip()

    model_choice = st.selectbox(
        "Prediction Model",
        ["Linear Regression", "Random Forest", "LSTM Neural Network"],
    )

    st.markdown("---")
    st.markdown("**Date Range**")
    start_date = st.date_input("From", value=pd.to_datetime("2020-01-01"))
    end_date   = st.date_input("To",   value=pd.to_datetime("2024-12-31"))

    run_btn = st.button("🚀 Run Prediction", use_container_width=True)

    st.markdown("---")
    st.caption("Data: Yahoo Finance · Models trained with scikit-learn & TensorFlow")

# ─── Utilities ────────────────────────────────────────────────────────────────

MODELS_DIR = "models"
DATA_DIR   = "data"
LOOKBACK   = 60

def add_features(df):
    df = df.copy()
    df["MA_10"]  = df["Close"].rolling(10).mean()
    df["MA_20"]  = df["Close"].rolling(20).mean()
    df["MA_50"]  = df["Close"].rolling(50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"]   = df["EMA_12"] - df["EMA_26"]
    delta  = df["Close"].diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / (loss + 1e-9)
    df["RSI"]        = 100 - (100 / (1 + rs))
    df["Volatility"] = df["Close"].rolling(10).std()
    df["Return_1d"]  = df["Close"].pct_change(1)
    df["Return_5d"]  = df["Close"].pct_change(5)
    df.dropna(inplace=True)
    return df


@st.cache_data(show_spinner=False)
def fetch_data(ticker, start, end):
    df = yf.download(ticker, start=str(start), end=str(end), progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df


def load_metrics(ticker):
    path = f"{MODELS_DIR}/metrics_{ticker}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def run_lr_prediction(df):
    path = f"{MODELS_DIR}/linear_regression.pkl"
    if not os.path.exists(path):
        return None, None, "Model not found. Run `python train_model.py` first."
    model = joblib.load(path)
    feature_cols = joblib.load(f"{MODELS_DIR}/feature_cols.pkl")
    split = int(len(df) * 0.8)
    X     = df[feature_cols].values
    X_te  = X[split:]
    y_te  = df["Close"].values[split:]
    preds = model.predict(X_te)
    return df.index[split:], y_te, preds, None


def run_rf_prediction(df):
    path = f"{MODELS_DIR}/random_forest.pkl"
    if not os.path.exists(path):
        return None, None, None, "Model not found. Run `python train_model.py` first."
    model = joblib.load(path)
    feature_cols = joblib.load(f"{MODELS_DIR}/feature_cols.pkl")
    split = int(len(df) * 0.8)
    X     = df[feature_cols].values
    X_te  = X[split:]
    y_te  = df["Close"].values[split:]
    preds = model.predict(X_te)
    return df.index[split:], y_te, preds, None


def run_lstm_prediction(df):
    if not TF_OK:
        return None, None, None, "TensorFlow not available."
    path_m = f"{MODELS_DIR}/lstm_model.keras"
    path_s = f"{MODELS_DIR}/lstm_scaler.pkl"
    if not os.path.exists(path_m):
        return None, None, None, "Model not found. Run `python train_model.py` first."
    model  = keras_load(path_m, compile=False)
    scaler = joblib.load(path_s)
    scaled = scaler.transform(df[["Close"]].values)
    X, y_idx = [], []
    for i in range(LOOKBACK, len(scaled)):
        X.append(scaled[i - LOOKBACK : i, 0])
        y_idx.append(i)
    X = np.array(X).reshape(-1, LOOKBACK, 1)
    preds_s = model.predict(X, verbose=0).flatten()
    preds   = scaler.inverse_transform(preds_s.reshape(-1, 1)).flatten()
    split   = int(len(X) * 0.8)
    dates   = df.index[np.array(y_idx)[split:]]
    actual  = df["Close"].values[np.array(y_idx)[split:]]
    return dates, actual, preds[split:], None


# ─── Main display ─────────────────────────────────────────────────────────────

st.title("📈 Stock Price Predictor")
st.caption("Powered by Yahoo Finance · Linear Regression · Random Forest · LSTM")

if not run_btn:
    # Landing state
    st.markdown("""
    ### Welcome!
    1. Enter a **stock ticker** in the sidebar (e.g. `AAPL`, `TSLA`, `INFY`, `GOOGL`)
    2. Choose a **prediction model**
    3. Click **🚀 Run Prediction**

    > **Note:** Make sure you have run `python train_model.py` at least once to train the models.
    """)
    st.stop()

# ── Fetch data ─────────────────────────────────────────────────────────────────
with st.spinner(f"Fetching data for {ticker} …"):
    raw_df = fetch_data(ticker, start_date, end_date)

if raw_df.empty:
    st.error(f"No data found for **{ticker}**. Check the ticker symbol.")
    st.stop()

df = add_features(raw_df)

# ── Company info strip ─────────────────────────────────────────────────────────
info_obj = yf.Ticker(ticker)
info     = info_obj.info if info_obj else {}

company  = info.get("longName", ticker)
sector   = info.get("sector", "—")
last     = float(df["Close"].iloc[-1])
prev     = float(df["Close"].iloc[-2])
chg      = last - prev
pct_chg  = chg / prev * 100

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class='metric-card'>
        <h2>${last:,.2f}</h2><p>{company} · Last Close</p></div>""",
        unsafe_allow_html=True)
with col2:
    color = "#22c55e" if chg >= 0 else "#ef4444"
    arrow = "▲" if chg >= 0 else "▼"
    st.markdown(f"""<div class='metric-card'>
        <h2 style='color:{color}'>{arrow} {abs(pct_chg):.2f}%</h2>
        <p>1-Day Change</p></div>""", unsafe_allow_html=True)
with col3:
    vol = info.get("regularMarketVolume") or int(df["Volume"].iloc[-1])
    st.markdown(f"""<div class='metric-card'>
        <h2>{vol:,}</h2><p>Volume</p></div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class='metric-card'>
        <h2>{sector}</h2><p>Sector</p></div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Tab layout ───────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Historical Trends",
    "🔮 Prediction vs Actual",
    "📐 Moving Averages",
    "🏆 Model Metrics",
])

# ── Tab 1: Historical ──────────────────────────────────────────────────────────
with tab1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3],
                        subplot_titles=("Close Price", "Volume"))
    fig.add_trace(go.Candlestick(
        x=raw_df.index,
        open=raw_df["Open"], high=raw_df["High"],
        low=raw_df["Low"],   close=raw_df["Close"],
        name="OHLC",
        increasing_line_color="#22c55e",
        decreasing_line_color="#ef4444",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=raw_df.index, y=raw_df["Volume"],
        name="Volume",
        marker_color="#38bdf8",
        opacity=0.6,
    ), row=2, col=1)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        xaxis_rangeslider_visible=False,
        height=550,
        title=f"{ticker} — Historical OHLC + Volume",
    )
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 2: Predictions ─────────────────────────────────────────────────────────
with tab2:
    model_map = {
        "Linear Regression":    run_lr_prediction,
        "Random Forest":        run_rf_prediction,
        "LSTM Neural Network":  run_lstm_prediction,
    }
    fn = model_map[model_choice]
    with st.spinner(f"Running {model_choice} …"):
        result = fn(df)

    dates, actual, preds, err = result
    if err:
        st.warning(err)
    else:
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        rmse = np.sqrt(mean_squared_error(actual, preds))
        mae  = mean_absolute_error(actual, preds)
        mape = np.mean(np.abs((actual - preds) / (actual + 1e-9))) * 100

        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE", f"{rmse:.4f}")
        m2.metric("MAE",  f"{mae:.4f}")
        m3.metric("MAPE", f"{mape:.2f}%")

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=dates, y=actual,
                                  name="Actual", line=dict(color="#38bdf8", width=2)))
        fig2.add_trace(go.Scatter(x=dates, y=preds,
                                  name="Predicted",
                                  line=dict(color="#f59e0b", width=2, dash="dot")))
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            title=f"{ticker} — {model_choice}: Predicted vs Actual",
            height=460,
            yaxis_title="Price (USD)",
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Future forecast (30 days simple extrapolation)
        st.markdown("#### 🔭 30-Day Forecast (trend extrapolation)")
        future_dates = pd.date_range(dates[-1], periods=31, freq="B")[1:]
        trend = np.polyfit(np.arange(len(preds[-30:])), preds[-30:], 1)
        future_vals = np.polyval(trend, np.arange(30, 60))

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=dates[-60:], y=actual[-60:],
                                  name="Recent Actual", line=dict(color="#38bdf8")))
        fig3.add_trace(go.Scatter(x=dates[-60:], y=preds[-60:],
                                  name="Model Output", line=dict(color="#f59e0b", dash="dot")))
        fig3.add_trace(go.Scatter(x=future_dates, y=future_vals,
                                  name="30-Day Forecast",
                                  line=dict(color="#a78bfa", dash="dash"),
                                  fill="tozeroy", fillcolor="rgba(167,139,250,0.07)"))
        fig3.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            height=400,
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Table
        with st.expander("📋 View Forecast Table"):
            forecast_df = pd.DataFrame({
                "Date": future_dates.strftime("%Y-%m-%d"),
                "Forecast Price": [f"${v:.2f}" for v in future_vals],
            })
            st.dataframe(forecast_df, use_container_width=True)

# ── Tab 3: Moving Averages ─────────────────────────────────────────────────────
with tab3:
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=df.index, y=df["Close"],
                               name="Close", line=dict(color="#38bdf8", width=1.5)))
    fig4.add_trace(go.Scatter(x=df.index, y=df["MA_10"],
                               name="MA 10", line=dict(color="#22c55e", width=1.5)))
    fig4.add_trace(go.Scatter(x=df.index, y=df["MA_20"],
                               name="MA 20", line=dict(color="#f59e0b", width=1.5)))
    fig4.add_trace(go.Scatter(x=df.index, y=df["MA_50"],
                               name="MA 50", line=dict(color="#ef4444", width=1.5)))
    fig4.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        title=f"{ticker} — Moving Averages (10 / 20 / 50 days)",
        height=440,
    )
    st.plotly_chart(fig4, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(x=df.index, y=df["RSI"],
                                   name="RSI", line=dict(color="#a78bfa")))
        fig5.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="Overbought")
        fig5.add_hline(y=30, line_dash="dash", line_color="#22c55e", annotation_text="Oversold")
        fig5.update_layout(template="plotly_dark", paper_bgcolor="#0f172a",
                           plot_bgcolor="#0f172a", title="RSI (14)", height=300)
        st.plotly_chart(fig5, use_container_width=True)
    with c2:
        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(x=df.index, y=df["MACD"],
                                   name="MACD", line=dict(color="#38bdf8")))
        fig6.add_hline(y=0, line_color="#94a3b8")
        fig6.update_layout(template="plotly_dark", paper_bgcolor="#0f172a",
                           plot_bgcolor="#0f172a", title="MACD", height=300)
        st.plotly_chart(fig6, use_container_width=True)

# ── Tab 4: Model metrics ───────────────────────────────────────────────────────
with tab4:
    metrics = load_metrics(ticker)
    if metrics is None:
        st.info(f"No saved metrics for **{ticker}**. Run `python train_model.py {ticker}` to generate them.")
    else:
        st.markdown(f"#### Saved Training Metrics for **{ticker}**")
        rows = []
        for m_name in ["LinearRegression", "RandomForest", "LSTM"]:
            if m_name in metrics:
                d = metrics[m_name]
                rows.append({"Model": m_name, **d})
        mdf = pd.DataFrame(rows)
        st.dataframe(mdf, use_container_width=True)

        fig7 = px.bar(mdf.melt(id_vars="Model", value_vars=["RMSE","MAE","MAPE"]),
                      x="Model", y="value", color="variable", barmode="group",
                      template="plotly_dark",
                      title="Model Comparison — RMSE / MAE / MAPE",
                      color_discrete_sequence=["#38bdf8","#f59e0b","#a78bfa"])
        fig7.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", height=380)
        st.plotly_chart(fig7, use_container_width=True)

        # Best model
        best = mdf.loc[mdf["RMSE"].idxmin(), "Model"]
        st.success(f"🏆 Best model by RMSE: **{best}**")

    st.markdown("---")
    st.markdown("#### 📊 Raw Data Preview")
    st.dataframe(raw_df.tail(20).round(4), use_container_width=True)
