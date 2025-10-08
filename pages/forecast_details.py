import streamlit as st
import pandas as pd
from utils import apply_theme

# Page configuration
st.set_page_config(
    page_title="Detailed Analysis",
    page_icon="📊",
    layout="wide"
)

def main():
    # Check login and forecast data
    if not st.session_state.get('logged_in', False):
        st.error("Please login to access this page")
        if st.button("Go to Login", key="details_login_btn"):
            st.switch_page("pages/Login.py")
        return
    
    if 'predictions' not in st.session_state or 'trained_models' not in st.session_state:
        st.error("No forecast analysis available. Please generate a forecast first.")
        if st.button("Go to Forecast", key="go_forecast_btn"):
            st.switch_page("pages/Forecast.py")
        return
    
    # Apply theme
    apply_theme()
    
    # Get session data
    stock_data = st.session_state.forecast_data
    ticker = st.session_state.forecast_ticker
    company = st.session_state.get('forecast_company', 'Unknown Company')
    predictions = st.session_state.predictions
    pred_dates = st.session_state.pred_dates
    trained_models = st.session_state.trained_models

    # --- Page Header ---
    st.markdown(
        f"""
        <div style="text-align: center; margin-bottom: 1rem;">
            <h1 style="color:#1e293b; font-weight:700;">📊 Detailed Forecast Analysis</h1>
            <p style="color:#64748b; font-size:1.1rem;">{ticker} - {company}</p>
        </div>
        """, unsafe_allow_html=True
    )
    
    # --- Executive Summary ---
    current_price = stock_data['Close'].iloc[-1]
    final_prediction = predictions[-1] if predictions else current_price
    price_change = final_prediction - current_price
    price_change_pct = (price_change / current_price) * 100 if current_price > 0 else 0
    best_model = max(trained_models, key=lambda k: trained_models[k]['accuracy'])
    best_accuracy = trained_models[best_model]['accuracy']

    st.markdown("---")
    st.subheader("💼 Executive Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${current_price:.2f}")
    col2.metric("AI Prediction", f"${final_prediction:.2f}", f"{price_change_pct:+.1f}%")
    col3.metric("Expected Change", f"${price_change:+.2f}", f"{len(predictions)} days")
    col4.metric("Best Model", best_model, f"{best_accuracy:.1f}% R²")

    # --- Price Forecast Visualization ---
    st.markdown("---")
    st.subheader("📈 Price Forecast Visualization")
    if predictions and pred_dates:
        hist = stock_data[['Date','Close']].copy()
        hist['Date'] = pd.to_datetime(hist['Date'])
        forecast_df = pd.DataFrame({"Date": pd.to_datetime(pred_dates), "AI Forecast": predictions})

        # Ensure unique index before merging
        hist = hist.drop_duplicates(subset="Date").set_index("Date")
        forecast_df = forecast_df.drop_duplicates(subset="Date").set_index("Date")

        chart_data = pd.concat([hist[['Close']], forecast_df], axis=1)
        st.line_chart(chart_data, height=450)

    # --- Model Comparison ---
    st.markdown("---")
    st.subheader("🤖 Model Comparison")
    model_comparison = []
    for model_name, data in trained_models.items():
        reason = "Good balance of accuracy and low error." if model_name == best_model else (
            "High interpretability, but less accurate." if "Linear" in model_name else
            "Handles complexity but prone to overfitting." if "Decision" in model_name else
            "Strong performance on non-linear data." if "Random" in model_name else
            "General model performance."
        )
        model_comparison.append({
            "Model": model_name,
            "Accuracy (R²)": f"{data['accuracy']:.1f}%",
            "MAE": f"${data['mae']:.2f}",
            "Why": reason
        })
    comp_df = pd.DataFrame(model_comparison)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    # --- Best Model Justification ---
    st.markdown("---")
    st.subheader("🏆 Why This Model Was Chosen")
    st.info(f"The best performing model is **{best_model}** with an accuracy of **{best_accuracy:.1f}%**. "
            f"It was selected because it provides the most reliable forecasts compared to alternatives. "
            f"Other models were considered, but this model achieved the best balance of predictive accuracy and error control.")

    # --- Forecast Timeline ---
    st.markdown("---")
    st.subheader("📅 Forecast Timeline")
    if predictions and pred_dates:
        timeline_data = []
        for i, (d, p) in enumerate(zip(pred_dates, predictions)):
            timeline_data.append({
                "Day": i+1,
                "Date": d.strftime("%Y-%m-%d (%a)"),
                "Predicted Price": f"${p:.2f}",
                "Change vs Current": f"{((p-current_price)/current_price)*100:+.1f}%"
            })
        timeline_df = pd.DataFrame(timeline_data)
        st.dataframe(timeline_df, width="stretch", hide_index=True)

    # --- Insights ---
    st.markdown("---")
    st.subheader("🔍 Key Insights")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Lowest Prediction", f"${min(predictions):.2f}")
        st.metric("Highest Prediction", f"${max(predictions):.2f}")
        st.metric("Range", f"${(max(predictions)-min(predictions)):.2f}")
    with col2:
        if abs(price_change_pct) < 2:
            trend, color, icon = "Stable", "#64748b", "➡️"
        elif price_change_pct > 2:
            trend, color, icon = "Bullish", "#22c55e", "📈"
        else:
            trend, color, icon = "Bearish", "#ef4444", "📉"
        st.markdown(
            f"""
            <div style="padding:1.5rem; background:{color}20; border-radius:10px; text-align:center;">
                <h3 style="color:{color}; margin:0;">{icon} {trend} Trend</h3>
                <p style="color:{color}; margin:0;">{price_change_pct:+.1f}% expected change</p>
            </div>
            """, unsafe_allow_html=True
        )

    # --- Recommendations ---
    st.markdown("---")
    st.subheader("💡 Investment Guidance")
    recs = []
    if abs(price_change_pct) < 2: recs.append("📊 Stable outlook — suitable for conservative portfolios.")
    elif price_change_pct > 5: recs.append("📈 Growth potential — watch for entry opportunities.")
    elif price_change_pct < -5: recs.append("📉 Declining trend — consider risk management strategies.")
    else: recs.append("⚖️ Moderate movement — normal market behavior expected.")
    if best_accuracy > 50: recs.append("✅ Good model confidence — predictions are relatively reliable.")
    else: recs.append("⚠️ Limited confidence — use predictions with additional analysis.")
    recs.append("📈 General advice — diversify and monitor market conditions.")
    for r in recs: st.markdown(r)

    # --- Actions ---
    st.markdown("---")
    st.subheader("📁 Actions")
    col1, col2, col3 = st.columns(3)
    with col1:
        export_data = pd.DataFrame({
            "Date":[d.strftime("%Y-%m-%d") for d in pred_dates],
            "Predicted Price": predictions
        })
        st.download_button("📥 Export Forecast", export_data.to_csv(index=False),
                           file_name=f"{ticker}_forecast_details.csv", mime="text/csv")
    with col2:
        if st.button("🔮 Back to Forecast", use_container_width=True):
            st.switch_page("pages/Forecast.py")
    with col3:
        if st.button("📊 New Analysis", use_container_width=True):
            for k in ['forecast_data','forecast_ticker','forecast_generated','predictions','pred_dates','trained_models']:
                if k in st.session_state: del st.session_state[k]
            st.switch_page("pages/Stock_Selection.py")

if __name__ == "__main__":
    main()
