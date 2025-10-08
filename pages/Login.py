import streamlit as st
from utils import apply_theme

# Page configuration
st.set_page_config(
    page_title="Login - Stock Forecaster",
    page_icon="🔐",
    layout="centered"
)

def main():
    # Apply global theme (from utils.py)
    apply_theme()

    # --- Page Header ---
    st.title("🔐 Login")
    st.write("Welcome back! Please sign in to continue.")

    # --- Session initialization ---
    if "users" not in st.session_state:
        st.session_state["users"] = {}   # to be filled by Register page
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = ""

    # --- Login Form ---
    if not st.session_state["logged_in"]:
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            remember_me = st.checkbox("Remember me")
            
            submitted = st.form_submit_button("Sign In")

            if submitted:
                if username and password:
                    if username in st.session_state["users"] and st.session_state["users"][username] == password:
                        st.success(f"Welcome, {username}! 🎉")
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = username
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
                else:
                    st.warning("⚠️ Please fill in both fields")
    
    # --- Success Screen ---
    else:
        st.success(f"✅ Logged in as **{st.session_state['username']}**")
        st.info("You can now access the stock forecasting dashboard.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📊 Go to Dashboard"):
                st.switch_page("pages/stock_selection.py")
        with col2:
            if st.button("🏠 Back to Home"):
                st.switch_page("Home.py")

        st.markdown("---")
        if st.button("🔄 Logout"):
            st.session_state["logged_in"] = False
            st.session_state["username"] = ""
            st.rerun()

    # --- Register Link ---
    if not st.session_state["logged_in"]:
        st.markdown(
            """<p style="text-align: center;">
            Don't have an account? <a href="/Register" target="_self">Register here</a>
            </p>""",
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()
