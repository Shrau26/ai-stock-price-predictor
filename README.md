# 📈 Stock Price Predictor

A production-ready machine learning system for predicting stock prices using historical data from Yahoo Finance. Features a live Streamlit dashboard with candlestick charts, moving averages, RSI/MACD indicators, and multi-model comparison.

---

## 🧠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Data | Yahoo Finance (`yfinance`) |
| Data processing | Pandas, NumPy |
| ML Models | scikit-learn (Linear Regression, Random Forest) |
| Deep Learning | TensorFlow / Keras (LSTM) |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |

---

## 📁 Project Structure

```
Stock_Price_Predictor/
├── app.py               ← Streamlit dashboard
├── train_model.py       ← Model training script
├── requirements.txt     ← Python dependencies
├── README.md
├── data/                ← Raw + feature CSV files (auto-created)
├── models/              ← Saved model files (auto-created)
└── notebooks/
    └── EDA.ipynb        ← Exploratory analysis notebook
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models
```bash
# Default ticker: AAPL
python train_model.py

# Custom ticker
python train_model.py TSLA
```

Training output:
```
[1/5] Fetching data for AAPL …
    Fetched 1762 rows  (2018-01-02 → 2024-12-31)
[2/5] Engineering features …
[3/5] Training Linear Regression …
    Linear Regression     RMSE=7.2341  MAE=5.1023  MAPE=2.45%
[4/5] Training Random Forest …
    Random Forest         RMSE=4.8812  MAE=3.2201  MAPE=1.53%
[5/5] Training LSTM …
    LSTM                  RMSE=5.1234  MAE=3.7892  MAPE=1.87%
✅ Training complete. All artefacts saved to ./models/
```

### 3. Launch the dashboard
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🔮 Features

- **Live data fetch** for any ticker via Yahoo Finance
- **Candlestick chart** with volume overlay
- **Three ML models**: Linear Regression, Random Forest, LSTM Neural Network
- **30-day forecast** based on model output trend
- **Technical indicators**: MA10/20/50, EMA, MACD, RSI, Volatility
- **Evaluation metrics**: RMSE, MAE, MAPE per model
- **Model comparison bar chart**

---

## 📊 Models Explained

### Linear Regression
Predicts closing price from engineered features (moving averages, RSI, returns). Fast and interpretable baseline.

### Random Forest
Ensemble of 200 decision trees. Captures non-linear relationships. Typically outperforms Linear Regression on stock data.

### LSTM Neural Network
Long Short-Term Memory recurrent network using 60-day lookback windows. Best at capturing temporal dependencies in price sequences.

---

## 🔧 Configuration

Edit `train_model.py` to adjust:
```python
DEFAULT_TICKER = "AAPL"    # Default stock
START_DATE     = "2018-01-01"
END_DATE       = "2024-12-31"
LOOKBACK       = 60         # LSTM sequence length
```

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Stock price predictions are inherently uncertain. Do **not** use these predictions for real financial decisions.

---

## 🛣️ Future Improvements

- [ ] Sentiment analysis from financial news
- [ ] Transformer / Attention-based model
- [ ] Multi-stock portfolio view
- [ ] Real-time streaming prices
- [ ] Backtesting engine
- [ ] Dockerized deployment
