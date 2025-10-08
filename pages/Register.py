import streamlit as st
from utils import apply_theme, validate_registration

# Page configuration
st.set_page_config(
    page_title="Register - Stock Forecaster",
    page_icon="📝",
    layout="centered"
)

def main():
    # Apply theme
    apply_theme()

    # --- Page Header ---
    st.title("📝 Register")
    st.write("Create an account to start forecasting stocks.")

    # --- Session initialization ---
    if "users" not in st.session_state:
        st.session_state["users"] = {}
    if "registration_success" not in st.session_state:
        st.session_state["registration_success"] = False

    # --- Registration Form ---
    if not st.session_state["registration_success"]:
        with st.form("register_form", clear_on_submit=False):
            col1, col2 = st.columns(2)
            with col1:
                first_name = st.text_input("First Name")
            with col2:
                last_name = st.text_input("Last Name")

            username = st.text_input("Username", placeholder="Choose a username (min 3 chars)")
            email = st.text_input("Email Address", placeholder="your.email@example.com")
            password = st.text_input("Password", type="password", placeholder="At least 6 characters")
            confirm_password = st.text_input("Confirm Password", type="password")

            submitted = st.form_submit_button("Create Account")

            if submitted:
                if not first_name or not last_name:
                    st.error("⚠️ Please provide both first and last name")
                else:
                    is_valid, message = validate_registration(username, email, password, confirm_password)
                    if is_valid:
                        # Save user in session_state
                        st.session_state["users"][username] = password
                        st.session_state["registration_success"] = True
                        st.session_state["user_data"] = {
                            "first_name": first_name,
                            "last_name": last_name,
                            "email": email
                        }
                        st.success(f"🎉 Account created for {first_name} {last_name}")
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")

    # --- Success Screen ---
    else:
        user = st.session_state.get("user_data", {})
        st.success("✅ Registration completed successfully!")
        st.markdown(f"### Welcome, {user.get('first_name', '')} {user.get('last_name', '')} 🎉")
        st.info("You can now log in and access the stock forecasting dashboard.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🚀 Login Now"):
                st.switch_page("pages/Login.py")
        with col2:
            if st.button("🏠 Back to Home"):
                st.switch_page("Home.py")

        st.markdown("---")
        if st.button("📝 Register Another Account"):
            st.session_state["registration_success"] = False
            st.rerun()

    # --- Navigation ---
    if not st.session_state["registration_success"]:
        st.markdown(
            """<p style="text-align: center;">
            Already have an account? <a href="/Login" target="_self">Login here</a>
            </p>""",
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()
