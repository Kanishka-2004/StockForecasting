import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from utils import apply_theme, create_ml_models, generate_realistic_predictions, ask_ai

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI Forecast",
    page_icon="🔮",
    layout="wide"
)

# Currency helper (moved locally here to avoid import error)
def _currency_for_symbol(symbol: str):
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


def main():
    # --- Authentication Check ---
    if not st.session_state.get('logged_in', False):
        st.error("Please login to access this page")
        if st.button("Go to Login", key="forecast_login_btn"):
            st.switch_page("pages/Login.py")
        return

    if 'forecast_data' not in st.session_state:
        st.error("No stock data available. Please select a stock first.")
        if st.button("Select Stock", key="forecast_select_btn"):
            st.switch_page("pages/Stock_Selection.py")
        return

    # --- Apply Theme ---
    apply_theme()

    # --- Page Header ---
    ticker = st.session_state.forecast_ticker
    company = st.session_state.get('forecast_company', 'Unknown Company')
    stock_data = st.session_state.forecast_data

    try:
        current_price = float(stock_data['Close'].iloc[-1])
    except Exception:
        current_price = np.nan

    st.markdown(f"""
        <div style="text-align:center;margin-bottom:1rem;">
            <h1 style="color:#1e293b;font-weight:700;">🔮 AI Stock Forecast</h1>
            <p style="color:#64748b;font-size:1.1rem;">{ticker} - {company}</p>
        </div>
    """, unsafe_allow_html=True)

    # --- Detect correct currency ---
    curr_code, curr_symbol = _currency_for_symbol(ticker)

    if not np.isnan(current_price):
        st.info(f"📊 Current Price: **{curr_symbol}{current_price:.2f} {curr_code}** | Data Points: **{len(stock_data)} days**")
    else:
        st.warning("⚠️ Current price unavailable")

    # -------------------- FORECAST SETTINGS --------------------
    st.markdown("---")
    st.subheader("⚙️ Forecast Settings")
    col1, col2, col3 = st.columns([2, 2, 2])

    with col1:
        forecast_days = st.selectbox(
            "Forecast Horizon",
            options=[7, 14, 30, 60],
            index=2,
            format_func=lambda x: f"{x} trading days",
        )

    with col2:
        specific_date = st.date_input(
            "Target Date Prediction",
            value=datetime.now() + timedelta(days=30),
            min_value=datetime.now() + timedelta(days=1),
            max_value=datetime.now() + timedelta(days=90),
        )

    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_button = st.button("🚀 Generate AI Forecast", type="primary", use_container_width=True)

    # -------------------- FORECAST GENERATION --------------------
    if generate_button or st.session_state.get('forecast_generated', False):
        if generate_button:
            st.session_state.forecast_generated = True

        with st.spinner("🤖 Training machine learning models..."):
            models = create_ml_models(stock_data)
            if not models:
                st.error("❌ Not enough historical data to train models.")
                return

            predictions, pred_dates = generate_realistic_predictions(models, stock_data, forecast_days)
            if not predictions:
                st.error("❌ Failed to generate predictions. Please try again.")
                return

        # Save in session
        st.session_state.predictions = predictions
        st.session_state.pred_dates = pred_dates
        st.session_state.trained_models = models

        # -------------------- FORECAST RESULTS --------------------
        latest_price = float(stock_data['Close'].iloc[-1])
        final_prediction = float(predictions[-1])

        days_ahead = (specific_date - datetime.now().date()).days
        if days_ahead <= len(predictions):
            specific_prediction = float(predictions[days_ahead - 1])
        else:
            daily_trend = (predictions[-1] - predictions[0]) / max(len(predictions), 1)
            specific_prediction = float(predictions[-1] + (daily_trend * (days_ahead - len(predictions)) * 0.5))

        st.success("✅ AI models trained successfully!")

        # -------------------- METRICS --------------------
        st.markdown("## 📊 Forecast Summary")
        col1, col2, col3, col4 = st.columns(4)
        forecast_change = ((final_prediction - latest_price) / latest_price) * 100 if latest_price > 0 else 0
        specific_change = ((specific_prediction - latest_price) / latest_price) * 100 if latest_price > 0 else 0
        best_model = max(models, key=lambda k: models[k]['accuracy'])

        # ✅ Correct currency applied here
        col1.metric("Current Price", f"{curr_symbol}{latest_price:.2f} {curr_code}")
        col2.metric(f"{forecast_days}-Day Forecast", f"{curr_symbol}{final_prediction:.2f} {curr_code}", f"{forecast_change:+.1f}%")
        col3.metric(f"Target {specific_date}", f"{curr_symbol}{specific_prediction:.2f} {curr_code}", f"{specific_change:+.1f}%")
        col4.metric("Best Model", best_model, f"{models[best_model]['accuracy']:.1f}% R²")

        # -------------------- FORECAST CHART --------------------
        st.markdown("---")
        st.subheader("📈 Forecast Chart")
        hist = stock_data[['Date', 'Close']].copy()
        hist['Date'] = pd.to_datetime(hist['Date'])
        forecast_df = pd.DataFrame({"Date": pd.to_datetime(pred_dates), "AI Forecast": predictions})

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(hist['Date'], hist['Close'], label="Historical Price", color="blue")
        ax.plot(forecast_df['Date'], forecast_df['AI Forecast'], label="AI Forecast", color="orange")
        ax.set_title(f"{ticker} Stock Forecast", fontsize=16, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Price ({curr_code})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        # -------------------- TECHNICAL INDICATORS --------------------
        st.markdown("### 📊 Technical Indicators")
        fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        ax1.plot(hist['Date'], hist['Close'], label="Close Price", color="blue")
        ax1.plot(hist['Date'], stock_data['MA_20'], label="20-Day MA", color="green", linestyle="--")
        ax1.plot(hist['Date'], stock_data['MA_50'], label="50-Day MA", color="red", linestyle="--")
        ax1.set_title("Price with Moving Averages")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(hist['Date'], stock_data['RSI'], label="RSI", color="purple")
        ax2.axhline(70, color="red", linestyle="--", alpha=0.7)
        ax2.axhline(30, color="green", linestyle="--", alpha=0.7)
        ax2.set_title("Relative Strength Index (RSI)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        st.pyplot(fig2)

        # -------------------- AI ASSISTANT --------------------
        st.markdown("---")
        st.subheader("🤖 Ask AI Assistant")

        ai_model = st.selectbox(
            "Choose AI Model:",
            options=[
                "gemini-2.0-flash (Google API + Web Fetch)",
                "gemma:2b (Local via Ollama)",
                "mistral (Local via Ollama)"
            ],
            index=0,
            help="Gemini uses live data; Ollama runs locally without the internet."
        )

        user_q = st.text_area(
            "Ask about this forecast, stock, or any market topic:",
            placeholder="e.g., Compare MSFT and TATA Power, or What's the crypto trend today?"
        )

        if st.button("Ask AI", use_container_width=True):
            if user_q.strip():
                with st.spinner("💭 AI Assistant thinking..."):
                    context = f"""
                    You are a financial AI assistant.
                    Analyze and explain this forecast clearly.
                    Stock: {ticker} ({company})
                    Current Price: {curr_symbol}{latest_price:.2f} {curr_code}
                    Forecast Change: {forecast_change:+.1f}% over {forecast_days} days.
                    RSI: {stock_data['RSI'].iloc[-1]:.2f}
                    MA20: {curr_symbol}{stock_data['MA_20'].iloc[-1]:.2f}, MA50: {curr_symbol}{stock_data['MA_50'].iloc[-1]:.2f}.
                    User Question: {user_q}
                    """
                    model_map = {
                        "gemini-2.0-flash (Google API + Web Fetch)": "gemini-2.0-flash",
                        "gemma:2b (Local via Ollama)": "gemma:2b",
                        "mistral (Local via Ollama)": "mistral"
                    }
                    selected_model = model_map[ai_model]
                    response = ask_ai(context, model_choice=selected_model)
                st.markdown("### 💬 AI Assistant Response")
                st.write(response)
            else:
                st.warning("Please enter a question before asking.")
    else:
        # -------------------- INITIAL VIEW --------------------
        st.info("📋 Configure forecast settings and click **Generate AI Forecast**")
        latest_date = stock_data['Date'].iloc[-1] if 'Date' in stock_data.columns else "N/A"
        col1, col2, col3 = st.columns(3)
        col1.metric("Stock Symbol", ticker, help=company)
        try:
            col2.metric("Current Price", f"{curr_symbol}{float(current_price):.2f} {curr_code}", help=f"As of {latest_date}")
        except Exception:
            col2.metric("Current Price", "N/A")
        if len(stock_data) >= 30:
            try:
                month_perf = ((float(current_price) - float(stock_data['Close'].iloc[-30])) / float(stock_data['Close'].iloc[-30])) * 100
                col3.metric("30-Day Return", f"{month_perf:+.1f}%")
            except Exception:
                col3.metric("30-Day Return", "N/A")
        else:
            col3.metric("Data Points", f"{len(stock_data)} days")


# -------------------- MAIN ENTRY --------------------
if __name__ == "__main__":
    main()
