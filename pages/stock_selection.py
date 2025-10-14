import streamlit as st
import pandas as pd
import yfinance as yf
from utils import apply_theme, AVAILABLE_STOCKS, create_realistic_stock_data, _currency_for_symbol

# Page configuration
st.set_page_config(
    page_title="Stock Selection",
    page_icon="📊",
    layout="wide"
)

def validate_ticker(ticker):
    """Check if ticker is valid using yfinance."""
    try:
        info = yf.Ticker(ticker).info
        return info and "shortName" in info
    except Exception:
        return False

def main():
    # ✅ Check if user is logged in
    if not st.session_state.get('logged_in', False):
        st.error("Please login to access this page")
        if st.button("Go to Login", key="login_redirect_btn"):
            st.switch_page("pages/Login.py")
        return

    # ✅ Apply theme
    apply_theme()

    # ✅ Page header
    st.markdown("# 📊 Stock Analysis & AI Forecasting")
    st.markdown("**Analyze any stock — from Indian to Global — using AI forecasting and live data.**")

    if 'username' in st.session_state:
        st.markdown(f"Welcome back, **{st.session_state.username}**!")

    st.markdown("---")

    # Initialize session state
    if 'step' not in st.session_state:
        st.session_state.step = 1
    if 'selected_stock' not in st.session_state:
        st.session_state.selected_stock = None

    current_step = st.session_state.get('step', 1)

    # Step indicators
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"### {'✅' if current_step > 1 else '1️⃣'} Step 1: Select Stock")
    with col2:
        st.markdown(f"### {'✅' if current_step > 2 else '2️⃣'} Step 2: Load Data")
    with col3:
        st.markdown(f"### {'✅' if current_step > 3 else '3️⃣'} Step 3: AI Forecast")

    st.markdown("---")

    # ======================
    # STEP 1: STOCK SELECTION
    # ======================
    if current_step == 1:
        st.markdown("## 🎯 Step 1: Choose or Search for Your Stock")

        option = st.radio(
            "How would you like to select a stock?",
            ["📋 Choose from List", "🔎 Search by Ticker or Name"],
            horizontal=True
        )

        selected_symbol = None
        company_name = "Unknown"

        # ✅ Choose from predefined list
        if option == "📋 Choose from List":
            selected_symbol = st.selectbox(
                "Available Stocks:",
                options=list(AVAILABLE_STOCKS.keys()),
                format_func=lambda x: f"{x} - {AVAILABLE_STOCKS[x]['name']}"
            )
            company_name = AVAILABLE_STOCKS[selected_symbol]['name']

            if st.button("➡️ Continue with Selected Stock", key="select_stock_list_btn"):
                st.session_state.selected_stock = selected_symbol
                st.session_state.selected_company = company_name
                st.session_state.step = 2
                st.rerun()

        # ✅ Search manually by ticker
        else:
            user_ticker = st.text_input(
                "Enter any valid stock ticker (e.g., NVDA, TATAPOWER.NS, BTC-USD, INFY.NS):"
            ).upper().strip()

            if st.button("✅ Validate Ticker", key="validate_btn"):
                with st.spinner("Validating ticker..."):
                    if validate_ticker(user_ticker):
                        info = yf.Ticker(user_ticker).info
                        company_name = info.get("shortName", user_ticker)
                        st.session_state.valid_ticker = user_ticker
                        st.session_state.valid_company = company_name
                        st.success(f"✅ Found: {company_name}")
                    else:
                        st.session_state.valid_ticker = None
                        st.session_state.valid_company = None
                        st.error("❌ Invalid or unknown ticker symbol. Please check again.")

            if st.session_state.get("valid_ticker") and st.button("➡️ Continue with Selected Stock", key="select_stock_search_btn"):
                st.session_state.selected_stock = st.session_state.valid_ticker
                st.session_state.selected_company = st.session_state.valid_company
                st.session_state.step = 2
                st.rerun()

    # ======================
    # STEP 2: DATA LOADING
    # ======================
    elif current_step == 2:
        selected_stock = st.session_state.selected_stock
        company_name = st.session_state.get('selected_company', 'Unknown Company')

        st.markdown(f"## 📊 Step 2: Load Data for {selected_stock}")
        st.markdown(f"**Company:** {company_name}")

        col1, col2 = st.columns(2)
        with col1:
            time_periods = {
                "1mo": "1 Month (30 days)",
                "3mo": "3 Months (90 days)",
                "6mo": "6 Months (180 days)",
                "1y": "1 Year (365 days)"
            }
            selected_period = st.selectbox(
                "Historical Period:",
                options=list(time_periods.keys()),
                format_func=lambda x: time_periods[x],
                index=3
            )

        with col2:
            st.info("📊 Data includes **Open, High, Low, Close, Volume, RSI, and Moving Averages.**")

        if st.button("🚀 Load Market Data", type="primary", use_container_width=True):
            with st.spinner(f"Fetching market data for {selected_stock}..."):
                stock_data, data_source = create_realistic_stock_data(selected_stock, selected_period)

                if stock_data is not None and not stock_data.empty:
                    st.session_state.stock_data = stock_data
                    st.session_state.selected_period = selected_period
                    st.session_state.data_source = data_source
                    st.session_state.step = 3
                    st.session_state.forecast_company = company_name
                    st.session_state.forecast_ticker = selected_stock
                    st.success(f"✅ Loaded {len(stock_data)} days of data successfully.")
                    st.rerun()
                else:
                    st.error("❌ Failed to fetch data. Please check the ticker or try again.")

        if st.button("⬅️ Change Stock"):
            for key in ["selected_stock", "selected_company", "valid_ticker", "valid_company"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.step = 1
            st.rerun()

    # ======================
    # STEP 3: PREVIEW & FORECAST
    # ======================
    elif current_step == 3:
        selected_stock = st.session_state.selected_stock
        stock_data = st.session_state.stock_data
        company_name = st.session_state.get('selected_company', 'Unknown Company')
        data_source = st.session_state.get('data_source', 'Unknown')

        st.markdown(f"## 📈 Step 3: Review {company_name} ({selected_stock}) Data")
        st.info(f"📡 **Data Source:** {data_source}")

        st.subheader("📋 Last 10 Rows of Data")
        st.dataframe(stock_data.tail(10), use_container_width=True)

        if st.button("🔮 Proceed to AI Forecast", type="primary", use_container_width=True):
            st.session_state.forecast_data = stock_data
            st.switch_page("pages/Forecast.py")

        if st.button("🔄 Start Over", use_container_width=True):
            for key in ['step', 'selected_stock', 'stock_data', 'selected_period', 'data_source', 'valid_ticker', 'valid_company']:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.step = 1
            st.rerun()

if __name__ == "__main__":
    main()
