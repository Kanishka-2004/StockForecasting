import streamlit as st
from utils import apply_theme

# Page configuration
st.set_page_config(
    page_title="Home - Stock Forecaster",
    page_icon="📈",
    layout="centered"
)

def main():
    # Apply global theme
    apply_theme()

    # --- Header / Hero Section ---
    st.title("📈 Stock Forecaster")
    st.subheader("AI-powered stock analysis and forecasting")

    st.markdown(
        "Welcome to **Stock Forecaster** – a simple platform where you can "
        "analyze live stock data, perform technical analysis, and generate AI-driven forecasts."
    )

    st.markdown("---")

    # --- Navigation buttons ---
    st.markdown("### 🚀 Get Started")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🔐 Login"):
            st.switch_page("pages/Login.py")
    with col2:
        if st.button("📝 Register"):
            st.switch_page("pages/Register.py")
    with col3:
        if st.button("📊 Dashboard"):
            st.switch_page("pages/stock_selection.py")

    # --- Features Section ---
    st.markdown("---")
    st.markdown("### ✨ Key Features")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📊 **Real-Time Data**\n\nGet live stock prices and market data.")
    with col2:
        st.info("🤖 **AI Forecasting**\n\nGenerate predictions using ML models.")
    with col3:
        st.info("📈 **Technical Analysis**\n\nIndicators like RSI and Moving Averages.")

    # --- Footer ---
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:gray;'>Built with Streamlit • Data via Finnhub/YFinance</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
