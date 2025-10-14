import re
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import yfinance as yf
import time
import subprocess
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings

# ✅ Gemini SDK
from google import genai
from google.genai import types

warnings.filterwarnings('ignore')

# ==================== CONFIG ====================

AVAILABLE_STOCKS = {
    # US Stocks
    "AAPL": {"name": "Apple Inc."},
    "MSFT": {"name": "Microsoft Corporation"},
    "GOOGL": {"name": "Alphabet Inc."},
    "AMZN": {"name": "Amazon.com Inc."},
    "TSLA": {"name": "Tesla Inc."},

    # NSE Stocks
    "RELIANCE.NS": {"name": "Reliance Industries"},
    "INFY.NS": {"name": "Infosys"},
    "TCS.NS": {"name": "Tata Consultancy Services"},
    "HDFCBANK.NS": {"name": "HDFC Bank"},
    "ICICIBANK.NS": {"name": "ICICI Bank"},
    "SBIN.NS": {"name": "State Bank of India"},
    "AXISBANK.NS": {"name": "Axis Bank"},
    "WIPRO.NS": {"name": "Wipro"},
    "BAJFINANCE.NS": {"name": "Bajaj Finance"},
    "HINDUNILVR.NS": {"name": "Hindustan Unilever"},
    "KOTAKBANK.NS": {"name": "Kotak Mahindra Bank"},
    "LT.NS": {"name": "Larsen & Toubro"},
    "ITC.NS": {"name": "ITC Limited"}
}

FINNHUB_API_KEY = st.secrets.get("FINNHUB_API_KEY")
FINNHUB_URL = "https://finnhub.io/api/v1/quote"

# ==================== STYLING ====================

def apply_theme():
    """Apply consistent Streamlit theme."""
    st.markdown("""
    <style>
        .stApp > header {visibility: hidden;}
        .stApp > footer {visibility: hidden;}
        #MainMenu {visibility: hidden;}
        .stApp {
            background-color: #f8fafc;
            color: #334155;
        }
        .metric-card {
            background-color: #ffffff;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
            margin-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)

# ==================== VALIDATION ====================

def is_valid_email(email: str) -> bool:
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_registration(username: str, email: str, password: str, confirm_password: str):
    if not all([username, email, password, confirm_password]):
        return False, "Please fill in all fields"
    if len(username) < 3:
        return False, "Username must be at least 3 characters long"
    if not is_valid_email(email):
        return False, "Please enter a valid email address"
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    if password != confirm_password:
        return False, "Passwords do not match"
    return True, "Valid"

# ==================== DATA FUNCTIONS ====================

def fetch_yf_data(symbol, period="1y", retries=3):
    """Fetch stock data from Yahoo Finance."""
    for attempt in range(retries):
        try:
            df = yf.download(symbol, period=period, interval="1d", progress=False, threads=False)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
                return df
        except Exception as e:
            print(f"Attempt {attempt+1} failed for {symbol}: {e}")
        if attempt < retries - 1:
            time.sleep(0.5)
    return pd.DataFrame()

def create_realistic_stock_data(symbol, period="1y", live_price=None):
    """Fetch and prepare stock data with indicators."""
    df = fetch_yf_data(symbol, period)
    if df.empty:
        return None, "Error"

    df.reset_index(inplace=True)
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df, "Yahoo Finance"

# ==================== ML FUNCTIONS ====================

def create_ml_models(stock_data):
    """Train ML models for forecasting."""
    try:
        recent_data = stock_data.tail(100)
        features, targets = [], []

        for i in range(20, len(recent_data)):
            price_window = recent_data["Close"].iloc[i-20:i].values
            feature_row = [
                np.mean(price_window),
                np.std(price_window),
                price_window[-1],
                (price_window[-1] - price_window[0]) / price_window[0],
                recent_data["Volume"].iloc[i-1] / 1e6,
                recent_data["RSI"].iloc[i-1] if not pd.isna(recent_data["RSI"].iloc[i-1]) else 50.0,
                recent_data["MA_20"].iloc[i-1] if not pd.isna(recent_data["MA_20"].iloc[i-1]) else np.mean(price_window)
            ]
            features.append(feature_row)
            targets.append(recent_data["Close"].iloc[i])

        if len(features) < 30:
            return None

        X, y = np.array(features), np.array(targets)
        split = int(len(X) * 0.7)
        X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

        models = {}
        for name, model in {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42),
            "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42)
        }.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            models[name] = {
                "model": model,
                "mae": mean_absolute_error(y_test, pred),
                "accuracy": max(0, min(1, r2_score(y_test, pred))) * 100
            }
        return models
    except Exception as e:
        st.error(f"Model training error: {e}")
        return None

# ==================== FORECASTING ====================

def generate_realistic_predictions(models, stock_data, forecast_days=30):
    """Generate realistic stock price predictions."""
    try:
        if not models:
            return None, None

        best_model_name = max(models.keys(), key=lambda k: models[k]["accuracy"])
        best_model = models[best_model_name]["model"]

        current_price = float(stock_data["Close"].iloc[-1])
        recent_returns = stock_data["Close"].pct_change().tail(30).dropna()
        daily_vol = recent_returns.std()

        recent_data = stock_data.tail(100)
        features = []
        for i in range(20, len(recent_data)):
            price_window = recent_data["Close"].iloc[i-20:i].values
            feature_row = [
                np.mean(price_window),
                np.std(price_window),
                price_window[-1],
                (price_window[-1] - price_window[0]) / price_window[0],
                recent_data["Volume"].iloc[i-1] / 1e6,
                recent_data["RSI"].iloc[i-1] if not pd.isna(recent_data["RSI"].iloc[i-1]) else 50.0,
                recent_data["MA_20"].iloc[i-1] if not pd.isna(recent_data["MA_20"].iloc[i-1]) else np.mean(price_window)
            ]
            features.append(feature_row)

        last_features = np.array(features[-1]).reshape(1, -1)
        predictions, pred_dates = [], []
        current_pred_price = current_price
        max_daily_change = min(0.05, daily_vol * 2)

        for day in range(1, forecast_days + 1):
            raw_pred = best_model.predict(last_features)[0]
            raw_change = (raw_pred - current_pred_price) / current_pred_price
            constrained_change = np.clip(raw_change, -max_daily_change, max_daily_change)
            noise = np.random.normal(0, daily_vol * 0.3)
            constrained_change += noise
            new_price = current_pred_price * (1 + constrained_change)
            new_price = np.clip(new_price, current_price * 0.8, current_price * 1.2)
            predictions.append(new_price)

            future_date = datetime.now() + timedelta(days=day)
            while future_date.weekday() >= 5:
                future_date += timedelta(days=1)
            pred_dates.append(future_date)

            current_pred_price = new_price
            last_features[0][2] = new_price

        return predictions, pred_dates
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

# ==================== CURRENCY DETECTION ====================

def _currency_for_symbol(symbol):
    """Infer currency code & symbol from ticker suffix."""
    s = symbol.upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return "INR", "₹"
    if s.endswith(".L"):
        return "GBP", "£"
    if s.endswith(".TO"):
        return "CAD", "C$"
    if s.endswith(".HK"):
        return "HKD", "HK$"
    if s.endswith(".T"):
        return "JPY", "¥"
    if s.endswith(".SS") or s.endswith(".SZ"):
        return "CNY", "¥"
    return "USD", "$"

# ==================== AI ASSISTANT ====================

def ask_ai(prompt, model_choice="gemini-2.0-flash"):
    """
    AI Assistant — fetches real-time data for any stock using Yahoo Finance (with Finnhub fallback),
    supports global tickers, and provides Gemini-based analysis in a clean, professional format.
    """

    def get_stock_data(symbol):
        """Fetch live data using Yahoo Finance or Finnhub."""
        curr_code, curr_symbol = _currency_for_symbol(symbol)
        try:
            # ✅ Try Finnhub first
            if FINNHUB_API_KEY:
                r = requests.get(FINNHUB_URL, params={"symbol": symbol, "token": FINNHUB_API_KEY}, timeout=10)
                if r.status_code == 200 and "c" in r.json() and r.json()["c"] > 0:
                    d = r.json()
                    return f"{symbol}: {curr_symbol}{d['c']:.2f} {curr_code}, High {curr_symbol}{d['h']:.2f}, Low {curr_symbol}{d['l']:.2f}"

            # ✅ Fallback to Yahoo Finance
            df = yf.download(symbol, period="1mo", interval="1d", progress=False)
            if not df.empty:
                c = float(df["Close"].iloc[-1])
                ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
                ma50 = float(df["Close"].rolling(50).mean().iloc[-1])
                delta = df["Close"].diff()
                gain = (delta.where(delta > 0, 0)).rolling(14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                rs = gain / loss
                rsi = float(100 - (100 / (1 + rs.iloc[-1])))
                return f"{symbol}: Price {curr_symbol}{c:.2f} {curr_code}, RSI {rsi:.2f}, MA20 {curr_symbol}{ma20:.2f}, MA50 {curr_symbol}{ma50:.2f}"
        except Exception as e:
            print(f"⚠️ Error fetching {symbol}: {e}")
        return f"{symbol}: ⚠️ Data unavailable."

    try:
        # Extract potential names and tickers
        words = re.findall(r"[A-Za-z0-9.&\\s]{2,25}", prompt)
        resolved = set()

        for name in words:
            query = name.strip().upper()
            if not query:
                continue

            # Try direct ticker
            df = yf.download(query, period="1mo", interval="1d", progress=False)
            if not df.empty:
                resolved.add(query)
                continue

            # Try NSE suffix
            df = yf.download(query + ".NS", period="1mo", interval="1d", progress=False)
            if not df.empty:
                resolved.add(query + ".NS")

        if not resolved:
            resolved.add("AAPL")

        summaries = [get_stock_data(sym) for sym in resolved]
        stock_context = "\n".join(summaries)

        # ✅ Refined Gemini prompt for clarity + structured formatting
        full_prompt = f"""
You are a **professional financial analyst**.
Analyze the user's stock-related question using the live data provided below.

🧠 **Guidelines for Response:**
- Be confident, factual, and structured.
- Use clean Markdown formatting (headings, bold values, bullet points).
- Start with a brief **summary paragraph**.
- Then present analysis for each stock under clear headings.
- Finish with a concise **final comparison or recommendation**.
- Avoid unnecessary parentheses or “slight difference” notes.

### 📊 Live Market Data
{stock_context}

### 💬 User Query
{prompt}
"""

        # ✅ Gemini Integration
        if model_choice.startswith("gemini"):
            api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not api_key:
                return "⚠️ Missing GEMINI_API_KEY. Add it in .streamlit/secrets.toml."

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.35,
                    system_instruction="Respond professionally with structured Markdown formatting using the provided data."
                )
            )

            clean_text = response.text.strip()
            clean_text = re.sub(r'\*{3,}', '**', clean_text)
            clean_text = re.sub(r'\([^)]*slight[^)]*\)', '', clean_text, flags=re.IGNORECASE)
            clean_text = re.sub(r'_{1,}', '', clean_text)
            clean_text = re.sub(r'\n{3,}', '\n\n', clean_text)

            return f"💬 **AI Assistant Response**\n\n{clean_text}"

        # ✅ Ollama fallback
        result = subprocess.run(
            ["ollama", "run", model_choice],
            input=full_prompt,
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip()

    except Exception as e:
        return f"⚠️ AI Assistant error: {e}"

print("✅ utils.py loaded successfully — AI, live stock data, and forecasting fully operational!")
