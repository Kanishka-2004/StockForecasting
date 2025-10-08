import streamlit as st
import pandas as pd
from utils import apply_theme, AVAILABLE_STOCKS, get_live_price_finnhub, create_realistic_stock_data

# Page configuration
st.set_page_config(
    page_title="Stock Selection",
    page_icon="📊",
    layout="wide"
)

def main():
    # Check if user is logged in
    if not st.session_state.get('logged_in', False):
        st.error("Please login to access this page")
        if st.button("Go to Login", key="login_redirect_btn"):
            st.switch_page("pages/Login.py")
        return
    
    # Apply theme
    apply_theme()
    
    # Page header
    st.markdown("# 📊 Stock Analysis & AI Forecasting")
    st.markdown("**Professional stock analysis with live market prices and AI predictions**")
    
    # User welcome
    if 'username' in st.session_state:
        st.markdown(f"Welcome back, **{st.session_state.username}**!")
    
    # Progress indicator
    st.markdown("---")
    
    # Initialize session state
    if 'step' not in st.session_state:
        st.session_state.step = 1
    
    if 'selected_stock' not in st.session_state:
        st.session_state.selected_stock = None
        
    # Step-by-step process
    current_step = st.session_state.get('step', 1)
    
    # Step indicators
    col1, col2, col3 = st.columns(3)
    with col1:
        status1 = "✅" if current_step > 1 else "1️⃣" if current_step == 1 else "⭕"
        st.markdown(f"### {status1} Step 1: Select Stock")
    with col2:
        status2 = "✅" if current_step > 2 else "2️⃣" if current_step == 2 else "⭕"
        st.markdown(f"### {status2} Step 2: Load Data")
    with col3:
        status3 = "✅" if current_step > 3 else "3️⃣" if current_step == 3 else "⭕"
        st.markdown(f"### {status3} Step 3: AI Forecast")
    
    st.markdown("---")
    
    # STEP 1: Stock Selection
    if current_step == 1:
        st.markdown("## 🎯 Step 1: Choose Your Stock")
        st.markdown("Select a stock to analyze with current market prices:")
        
        # Stock dropdown instead of cards
        selected_symbol = st.selectbox(
            "Available Stocks:",
            options=list(AVAILABLE_STOCKS.keys()),
            format_func=lambda x: f"{x} - {AVAILABLE_STOCKS[x]['name']}"
        )
        
        if st.button("➡️ Continue with Selected Stock", key="select_stock_btn"):
            st.session_state.selected_stock = selected_symbol
            st.session_state.step = 2
            st.rerun()
    
    # STEP 2: Data Loading
    elif current_step == 2:
        selected_stock = st.session_state.selected_stock
        stock_info = AVAILABLE_STOCKS[selected_stock]
        
        st.markdown(f"## 📊 Step 2: Load Data for {selected_stock}")
        st.markdown(f"**Company:** {stock_info['name']}")
        
        # Configuration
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
                index=3,  # Default 1 year
                key="period_selector"
            )
        
        with col2:
            st.info("📊 Data will include **Open, High, Low, Close, Volume** with technical indicators")
        
        # Load data button
        if st.button("🚀 Load Market Data", type="primary", use_container_width=True, key="load_data_main"):
            with st.spinner(f"Fetching professional dataset for {selected_stock}..."):
                stock_data, data_source = create_realistic_stock_data(selected_stock, selected_period)
                
                if stock_data is not None and not stock_data.empty:
                    # Store in session
                    st.session_state.stock_data = stock_data
                    st.session_state.selected_period = selected_period
                    st.session_state.data_source = data_source
                    st.session_state.step = 3
                    
                    latest_price = float(stock_data['Close'].iloc[-1])  # ✅ FIXED
                    st.success(f"✅ Loaded {len(stock_data)} days of data ending at ${latest_price:.2f}")
                    st.info(f"📡 **Source:** {data_source}")
                    st.rerun()
                else:
                    st.error("❌ Failed to fetch dataset. Please try again or choose another stock.")
        
        # Back button
        if st.button("⬅️ Change Stock", key="back_to_selection"):
            st.session_state.step = 1
            st.session_state.selected_stock = None
            st.rerun()
    
    # STEP 3: Data Analysis & Forecasting
    elif current_step == 3:
        selected_stock = st.session_state.selected_stock
        stock_data = st.session_state.stock_data
        selected_period = st.session_state.selected_period
        data_source = st.session_state.get('data_source', 'Unknown')
        
        st.markdown(f"## 📈 Step 3: Analyze {selected_stock} Data")
        st.info(f"📡 **Data Source:** {data_source}")
        
        # Preview of dataset
        st.subheader("📋 Cleaned Market Data (last 10 rows)")
        st.dataframe(stock_data.tail(10), use_container_width=True)
        
        # Proceed to Forecast
        if st.button("🔮 Generate AI Forecast", type="primary", use_container_width=True, key="go_forecast_btn"):
            st.session_state.forecast_data = stock_data
            st.session_state.forecast_ticker = selected_stock
            st.session_state.forecast_period = selected_period
            st.session_state.forecast_company = AVAILABLE_STOCKS[selected_stock]['name']
            st.switch_page("pages/Forecast.py")
        
        # Restart analysis
        if st.button("🔄 Start Over", use_container_width=True, key="restart_analysis"):
            for key in ['step', 'selected_stock', 'stock_data', 'selected_period', 'data_source']:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.step = 1
            st.rerun()

if __name__ == "__main__":
    main()
