"""
app.py — Hugging Face Spaces entry point
Predictive Hospitality Engine: Hotel Booking Cancellation Predictor

Self-contained Streamlit app — loads the ML model directly in-process.
No FastAPI backend needed for deployment.

Hosted on: https://huggingface.co/spaces/<your-username>/hotel-booking-prediction
"""

import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Predictive Hospitality Engine",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# MODEL LOADING (cached — loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the trained model from the models/ directory."""
    model_path = os.path.join(os.path.dirname(__file__), "models", "best_model.pkl")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

model = load_model()

# ---------------------------------------------------------------------------
# IN-PROCESS PREDICTION (replaces the FastAPI /predict call)
# ---------------------------------------------------------------------------
def predict(input_data: dict) -> dict:
    """Run prediction directly in-process — no HTTP call needed."""
    if model is None:
        raise RuntimeError("Model file not found at models/best_model.pkl")
    df = pd.DataFrame([input_data])
    prediction  = model.predict(df)
    probability = model.predict_proba(df)[:, 1]
    result = "Canceled" if prediction[0] == 1 else "Not Canceled"
    return {
        "prediction": result,
        "cancellation_probability": round(float(probability[0]), 4),
    }

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "action_taken" not in st.session_state:
    st.session_state.action_taken = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# Dark mode toggle (CSS pins it into the navbar)
toggle_label = "🌙" if st.session_state.dark_mode else "☀️"
st.toggle(toggle_label, key="dark_mode")

# ---------------------------------------------------------------------------
# THEME VARIABLES
# ---------------------------------------------------------------------------
if st.session_state.dark_mode:
    bg_color     = "#111827"
    card_bg      = "#1f2937"
    text_main    = "#f9fafb"
    text_muted   = "#9ca3af"
    border_color = "#374151"
    input_bg     = "#374151"
    nav_bg       = "#1f2937"
else:
    bg_color     = "#f4f5f8"
    card_bg      = "#ffffff"
    text_main    = "#111827"
    text_muted   = "#6b7280"
    border_color = "#e5e7eb"
    input_bg     = "#ffffff"
    nav_bg       = "#ffffff"

brand_blue = "#0052FF"

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    .stApp {{
        background-color: {bg_color};
    }}
    .block-container {{
        padding-top: 4rem !important;
        padding-bottom: 2rem !important;
    }}
    div[data-testid="stCheckbox"], div[data-testid="stToggle"] {{
        position: fixed !important;
        top: 16px !important;
        right: 40px !important;
        z-index: 9999999 !important;
    }}
    div[data-testid="stCheckbox"] p, div[data-testid="stToggle"] p {{
        color: {brand_blue} !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: {input_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 8px !important;
    }}
    div[data-testid="stExpander"] summary p {{
        color: {text_main} !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stExpander"] summary svg {{
        fill: {text_main} !important;
        color: {text_main} !important;
    }}
    header {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    div[data-testid="stForm"] {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 40px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.03);
    }}
    label > div > p {{
        font-size: 11px !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: {text_muted};
        font-weight: 600;
        margin-bottom: 4px;
    }}
    div[data-baseweb="select"] > div, input[type="number"], div[data-baseweb="input"] > div {{
        border-radius: 8px !important;
        border: 1px solid {border_color} !important;
        background-color: {input_bg} !important;
        color: {text_main} !important;
        -webkit-text-fill-color: {text_main} !important;
    }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] div, div[data-baseweb="popover"] div {{
        color: {text_main} !important;
    }}
    ul[role="listbox"] {{
        background-color: {input_bg} !important;
        border: 1px solid {border_color} !important;
    }}
    li[role="option"] {{
        color: {text_main} !important;
    }}
    div[data-testid="stFormSubmitButton"] > button {{
        background-color: {brand_blue} !important;
        color: white !important;
        border-radius: 30px !important;
        padding: 12px 30px !important;
        font-size: 18px !important;
        font-weight: 600 !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(0, 82, 255, 0.3) !important;
        width: 100% !important;
        height: 54px !important;
        transition: all 0.2s ease !important;
    }}
    div[data-testid="stFormSubmitButton"] > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 82, 255, 0.4) !important;
    }}
    div[data-testid="stFormSubmitButton"] > button p {{
        font-size: 18px !important;
        font-weight: 600 !important;
    }}
    .section-header {{
        color: {brand_blue};
        font-size: 18px;
        font-weight: 600;
        border-bottom: 2px solid {border_color};
        padding-bottom: 10px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .custom-navbar {{
        position: fixed;
        top: 0; left: 0; right: 0;
        height: 64px;
        background-color: {nav_bg};
        border-bottom: 1px solid {border_color};
        display: flex;
        align-items: center;
        padding: 0 40px;
        z-index: 999999;
    }}
    .page-title {{
        text-align: center;
        font-size: 32px;
        font-weight: 700;
        color: {text_main};
        margin-top: 0; margin-bottom: 8px;
    }}
    .page-subtitle {{
        text-align: center;
        font-size: 16px;
        color: {text_muted};
        margin-bottom: 40px;
    }}
    .custom-footer {{
        background-color: {nav_bg};
        border-top: 1px solid {border_color};
        padding: 20px 40px;
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: {text_muted};
        margin-top: 60px;
        font-weight: 500;
    }}
    div[data-testid="stButton"] > button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        transition: all 0.2s ease !important;
    }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# NAVBAR
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="custom-navbar">
    <div style="color: {brand_blue}; font-weight: 700; font-size: 20px; letter-spacing: -0.5px;">
        🏨 Predictive Hospitality Engine
    </div>
</div>
""", unsafe_allow_html=True)

# Model not found warning
if model is None:
    st.error("⚠️ **Model not found.** Please ensure `models/best_model.pkl` is present in the Space repository.")
    st.stop()

# ---------------------------------------------------------------------------
# PAGE TITLES
# ---------------------------------------------------------------------------
st.markdown("<div class='page-title'>New Booking Analysis</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Input reservation parameters to predict cancellation probability and optimize revenue strategy.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# FORM
# ---------------------------------------------------------------------------
spacer_left, main_col, spacer_right = st.columns([1, 8, 1])

with main_col:
    with st.form("prediction_form", clear_on_submit=False):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown("<div class='section-header'>🏢 Hotel & Timing</div>", unsafe_allow_html=True)
            hotel     = st.selectbox("HOTEL TYPE", ["Resort Hotel", "City Hotel"])
            lead_time = st.number_input("LEAD TIME (DAYS)", min_value=0, max_value=750, value=45)

        with col2:
            st.markdown("<div class='section-header'>💵 Financials</div>", unsafe_allow_html=True)
            market_segment = st.selectbox("MARKET SEGMENT", ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups", "Complementary", "Aviation"])
            adr            = st.number_input("AVG DAILY RATE ($)", min_value=0.0, max_value=5000.0, value=150.0)
            deposit_type   = st.selectbox("DEPOSIT POLICY", ["No Deposit", "Refundable", "Non Refund"])

        with col3:
            st.markdown("<div class='section-header'>👤 Guest Profile</div>", unsafe_allow_html=True)
            customer_type          = st.selectbox("CUSTOMER TYPE", ["Transient", "Transient-Party", "Contract", "Group"])
            previous_cancellations = st.number_input("PREVIOUS CANCELLATIONS", min_value=0, max_value=30, value=0)
            total_of_special_requests = st.number_input("SPECIAL REQUESTS", min_value=0, max_value=5, value=0)

        st.markdown("<br>", unsafe_allow_html=True)

        with st.expander("⚙️ Advanced Parameters (Edge Case Tuning)", expanded=False):
            adv_col1, adv_col2, adv_col3 = st.columns(3, gap="large")
            with adv_col1:
                arrival_date_month = st.selectbox("ARRIVAL MONTH",
                    ["January","February","March","April","May","June",
                     "July","August","September","October","November","December"], index=6)
                adults   = st.number_input("ADULTS",   min_value=1, max_value=10, value=2)
                children = st.number_input("CHILDREN", min_value=0, max_value=10, value=0)
            with adv_col2:
                previous_bookings_not_canceled = st.number_input(
                    "PREVIOUS SUCCESSFUL STAYS", min_value=0, max_value=100, value=0,
                    help="Prevents loyal customers from being falsely flagged as high risk.")
                meal = st.selectbox("MEAL PLAN", ["BB","HB","FB","SC","Undefined"],
                    help="BB=Bed & Breakfast · HB=Half Board · FB=Full Board · SC=Self Catering")
                stays_in_weekend_nights = st.number_input("WEEKEND NIGHTS", min_value=0, max_value=20, value=1)
            with adv_col3:
                reserved_room_type = st.selectbox("RESERVED ROOM TYPE",
                    ["A","B","C","D","E","F","G","H","L","P"],
                    help="Room category code as defined by the hotel.")
                stays_in_week_nights = st.number_input("WEEKDAY NIGHTS", min_value=0, max_value=20, value=2)
                country = st.text_input("COUNTRY (ISO-3166)", value="PRT", max_chars=4,
                    help="3-letter ISO country code. e.g. PRT, GBR, USA, DEU").upper().strip()

        st.markdown("<br>", unsafe_allow_html=True)
        submit_col1, submit_col2, submit_col3 = st.columns([1, 1, 1])
        with submit_col2:
            submitted = st.form_submit_button("📊 Analyze Booking Risk")

# ---------------------------------------------------------------------------
# PREDICTION LOGIC (in-process, no HTTP call)
# ---------------------------------------------------------------------------
if submitted:
    st.session_state.action_taken = None

    input_data = {
        "hotel":                          hotel,
        "lead_time":                      lead_time,
        "arrival_date_year":              2016,
        "arrival_date_month":             arrival_date_month,
        "arrival_date_week_number":       27,
        "arrival_date_day_of_month":      1,
        "stays_in_weekend_nights":        stays_in_weekend_nights,
        "stays_in_week_nights":           stays_in_week_nights,
        "adults":                         adults,
        "children":                       float(children),
        "babies":                         0,
        "meal":                           meal,
        "country":                        country if country else "PRT",
        "market_segment":                 market_segment,
        "distribution_channel":           "TA/TO" if "TA" in market_segment else "Direct",
        "is_repeated_guest":              1 if previous_bookings_not_canceled > 0 else 0,
        "previous_cancellations":         previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "reserved_room_type":             reserved_room_type,
        "assigned_room_type":             reserved_room_type,
        "booking_changes":                0,
        "deposit_type":                   deposit_type,
        "days_in_waiting_list":           0,
        "customer_type":                  customer_type,
        "adr":                            adr,
        "required_car_parking_spaces":    0,
        "total_of_special_requests":      total_of_special_requests,
    }

    with st.spinner("Analyzing risk parameters..."):
        try:
            result     = predict(input_data)
            pred_class = result["prediction"]
            prob       = result["cancellation_probability"] * 100
            st.session_state.last_prediction = {
                "pred_class": pred_class,
                "prob":       prob,
                "input_data": input_data,
            }
        except Exception as e:
            st.error(f"❌ Prediction error: {e}")

# ---------------------------------------------------------------------------
# RESULT CARDS + ACTION BUTTONS
# ---------------------------------------------------------------------------
if st.session_state.last_prediction:
    pred       = st.session_state.last_prediction
    pred_class = pred["pred_class"]
    prob       = pred["prob"]
    input_data = pred["input_data"]

    with main_col:
        if pred_class == "Canceled":
            st.markdown(f"""
            <div style="background-color:{card_bg}; padding:40px; border-radius:12px;
                        border-top:6px solid #d32f2f; box-shadow:0 10px 30px rgba(0,0,0,0.08);
                        margin-top:30px; border-left:1px solid {border_color};
                        border-right:1px solid {border_color}; border-bottom:1px solid {border_color};">
               <span style="background-color:#fdecea; color:#d32f2f; padding:6px 14px;
                            border-radius:20px; font-size:13px; font-weight:700;">⚠️ High Risk Detected</span>
               <h1 style="margin:16px 0 8px 0; font-size:42px; color:{text_main}; font-weight:700;">
                   {prob:.0f}% Cancellation Risk
               </h1>
               <p style="color:{text_muted}; font-size:16px; margin:0 0 24px 0;">
                   Driven primarily by <strong>Lead Time</strong> and <strong>Deposit Policy</strong>.
                   Choose a recommended action below.
               </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            act_col1, act_col2, act_col3 = st.columns(3, gap="medium")
            with act_col1:
                if st.button("📄 Require Deposit", key="btn_deposit", use_container_width=True):
                    st.session_state.action_taken = "deposit"
            with act_col2:
                if st.button("✉️ Send Engagement Email", key="btn_email", use_container_width=True):
                    st.session_state.action_taken = "email"
            with act_col3:
                report_text = (
                    f"=== BOOKING RISK REPORT ===\n"
                    f"Prediction   : {pred_class}\n"
                    f"Risk Score   : {prob:.1f}%\n\n"
                    f"--- Input Parameters ---\n"
                    + "\n".join(f"{k}: {v}" for k, v in input_data.items())
                )
                st.download_button("📥 Download Risk Report", data=report_text,
                    file_name="booking_risk_report.txt", mime="text/plain",
                    use_container_width=True, key="btn_download_risk")

            if st.session_state.action_taken == "deposit":
                st.warning("**Action: Require Deposit** — Flag this booking in your PMS to request a "
                           "non-refundable deposit before confirming. This reduces no-show risk significantly.")
            elif st.session_state.action_taken == "email":
                st.info("**Action: Send Engagement Email** — Trigger a personalised pre-arrival email "
                        "campaign offering an upgrade or room preference choice.")

        else:
            st.markdown(f"""
            <div style="background-color:{card_bg}; padding:40px; border-radius:12px;
                        border-top:6px solid #10b981; box-shadow:0 10px 30px rgba(0,0,0,0.08);
                        margin-top:30px; border-left:1px solid {border_color};
                        border-right:1px solid {border_color}; border-bottom:1px solid {border_color};">
               <span style="background-color:#d1fae5; color:#047857; padding:6px 14px;
                            border-radius:20px; font-size:13px; font-weight:700;">✅ Low Risk</span>
               <h1 style="margin:16px 0 8px 0; font-size:42px; color:{text_main}; font-weight:700;">
                   {prob:.0f}% Cancellation Risk
               </h1>
               <p style="color:{text_muted}; font-size:16px; margin:0 0 24px 0;">
                   This booking profile shows strong intent to stay.
               </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            act_col1, act_col2, act_col3 = st.columns(3, gap="medium")
            with act_col1:
                if st.button("🎉 Auto-Confirm Booking", key="btn_confirm", use_container_width=True):
                    st.session_state.action_taken = "confirm"
            with act_col2:
                if st.button("🎁 Send Loyalty Reward", key="btn_loyalty", use_container_width=True):
                    st.session_state.action_taken = "loyalty"
            with act_col3:
                report_text = (
                    f"=== BOOKING RISK REPORT ===\n"
                    f"Prediction   : {pred_class}\n"
                    f"Risk Score   : {prob:.1f}%\n\n"
                    f"--- Input Parameters ---\n"
                    + "\n".join(f"{k}: {v}" for k, v in input_data.items())
                )
                st.download_button("📥 Download Risk Report", data=report_text,
                    file_name="booking_risk_report.txt", mime="text/plain",
                    use_container_width=True, key="btn_download_low")

            if st.session_state.action_taken == "confirm":
                st.success("**Action: Auto-Confirm Booking** — This booking can be confirmed immediately "
                           "without requiring a deposit. Notify the guest with a confirmation email.")
            elif st.session_state.action_taken == "loyalty":
                st.info("**Action: Send Loyalty Reward** — Reward this high-intent guest with a "
                        "complimentary upgrade offer or loyalty points credit.")

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
current_year = datetime.now().year
st.markdown(f"""
<div class="custom-footer">
    <div>© {current_year} Predictive Hospitality Engine | Powered by Advanced AI</div>
    <div style="display:flex; gap:20px;">
        <span>Terms of Service</span>
        <span>Privacy Policy</span>
    </div>
</div>
""", unsafe_allow_html=True)
