import streamlit as st
import requests

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Predictive Hospitality Engine",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# API Endpoint
API_URL = "http://127.0.0.1:8000/predict"

# --- STATE MANAGEMENT ---
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

# Toggle for dark mode (CSS will position it into the navbar)
toggle_label = "🌙" if st.session_state.dark_mode else "☀️"
st.toggle(toggle_label, key="dark_mode")

# --- THEME VARIABLES ---
if st.session_state.dark_mode:
    bg_color = "#111827"
    card_bg = "#1f2937"
    text_main = "#f9fafb"
    text_muted = "#9ca3af"
    border_color = "#374151"
    input_bg = "#374151"
    nav_bg = "#1f2937"
else:
    bg_color = "#f4f5f8"
    card_bg = "#ffffff"
    text_main = "#111827"
    text_muted = "#6b7280"
    border_color = "#e5e7eb"
    input_bg = "#ffffff"
    nav_bg = "#ffffff"

brand_blue = "#0052FF"

# --- CUSTOM CSS ---
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"]  {{
        font-family: 'Inter', sans-serif;
    }}
    
    /* Background color */
    .stApp {{
        background-color: {bg_color};
    }}
    
    /* Reduce massive default Streamlit top padding */
    .block-container {{
        padding-top: 4rem !important;
        padding-bottom: 2rem !important;
    }}
    
    /* Pin Dark Mode toggle into the navbar */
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
    
    /* Fix Expander Visibility */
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
    
    /* Hide default Streamlit header and footer */
    header {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    
    /* Form Container (White Card) */
    div[data-testid="stForm"] {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 40px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.03);
    }}
    
    /* Input Labels */
    label > div > p {{
        font-size: 11px !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: {text_muted};
        font-weight: 600;
        margin-bottom: 4px;
    }}
    
    /* Input Fields */
    div[data-baseweb="select"] > div, input[type="number"], div[data-baseweb="input"] > div {{
        border-radius: 8px !important;
        border: 1px solid {border_color} !important;
        background-color: {input_bg} !important;
        color: {text_main} !important;
        -webkit-text-fill-color: {text_main} !important;
    }}
    /* Force text color for select box dropdown and selected values */
    div[data-baseweb="select"] span, div[data-baseweb="select"] div, div[data-baseweb="popover"] div {{
        color: {text_main} !important;
    }}
    /* Dropdown menu background in dark mode */
    ul[role="listbox"] {{
        background-color: {input_bg} !important;
        border: 1px solid {border_color} !important;
    }}
    li[role="option"] {{
        color: {text_main} !important;
    }}
    
    /* Submit Button styling */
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
        color: white !important;
    }}
    div[data-testid="stFormSubmitButton"] > button p {{
        font-size: 18px !important;
        font-weight: 600 !important;
    }}

    /* Section Headers inside Form */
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
    
    /* Navbar styling */
    .custom-navbar {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 64px;
        background-color: {nav_bg};
        border-bottom: 1px solid {border_color};
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 40px;
        z-index: 999999;
    }}
    
    .nav-links {{
        display: flex;
        gap: 32px;
        font-size: 14px;
        color: {text_muted};
        height: 100%;
    }}
    .nav-item {{
        display: flex;
        align-items: center;
        height: 100%;
        cursor: pointer;
    }}
    .nav-item.active {{
        color: {brand_blue};
        border-bottom: 2px solid {brand_blue};
        font-weight: 500;
    }}
    
    .nav-right {{
        display: flex;
        gap: 20px;
        align-items: center;
        color: {brand_blue};
        font-size: 14px;
    }}
    
    /* Page Titles */
    .page-title {{
        text-align: center;
        font-size: 32px;
        font-weight: 700;
        color: {text_main};
        margin-top: 0px;
        margin-bottom: 8px;
    }}
    .page-subtitle {{
        text-align: center;
        font-size: 16px;
        color: {text_muted};
        margin-bottom: 40px;
    }}
    
    /* Footer */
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
    
</style>
""", unsafe_allow_html=True)

# --- NAVBAR ---
st.markdown(f"""
<div class="custom-navbar">
    <div style="color: {brand_blue}; font-weight: 700; font-size: 20px; letter-spacing: -0.5px;">
        Predictive Hospitality Engine
    </div>

</div>
""", unsafe_allow_html=True)

# --- TITLES ---
st.markdown("<div class='page-title'>New Booking Analysis</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Input reservation parameters to predict cancellation probability and optimize revenue strategy.</div>", unsafe_allow_html=True)

# --- FORM CONTAINER ---
spacer_left, main_col, spacer_right = st.columns([1, 8, 1])

with main_col:
    with st.form("prediction_form", clear_on_submit=False):
        
        col1, col2, col3 = st.columns(3, gap="large")
        
        with col1:
            st.markdown("<div class='section-header'>🏢 Hotel & Timing</div>", unsafe_allow_html=True)
            hotel = st.selectbox("HOTEL TYPE", ["Resort Hotel", "City Hotel"])
            lead_time = st.number_input("LEAD TIME (DAYS)", min_value=0, max_value=750, value=45)
            
        with col2:
            st.markdown("<div class='section-header'>💵 Financials</div>", unsafe_allow_html=True)
            market_segment = st.selectbox("MARKET SEGMENT", ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups", "Complementary", "Aviation"])
            adr = st.number_input("AVG DAILY RATE ($)", min_value=-10.0, max_value=5000.0, value=150.0)
            deposit_type = st.selectbox("DEPOSIT POLICY", ["No Deposit", "Refundable", "Non Refund"])
            
        with col3:
            st.markdown("<div class='section-header'>👤 Guest Profile</div>", unsafe_allow_html=True)
            customer_type = st.selectbox("CUSTOMER TYPE", ["Transient", "Transient-Party", "Contract", "Group"])
            previous_cancellations = st.number_input("PREVIOUS CANCELLATIONS", min_value=0, max_value=30, value=0)
            total_of_special_requests = st.number_input("SPECIAL REQUESTS", min_value=0, max_value=5, value=0)

        st.markdown("<br>", unsafe_allow_html=True)
        
        with st.expander("⚙️ Advanced Parameters (Edge Case Tuning)", expanded=False):
            adv_col1, adv_col2 = st.columns(2, gap="large")
            with adv_col1:
                arrival_date_month = st.selectbox("ARRIVAL MONTH", ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], index=6)
                adults = st.number_input("ADULTS", min_value=1, max_value=10, value=2)
            with adv_col2:
                previous_bookings_not_canceled = st.number_input("PREVIOUS SUCCESSFUL STAYS", min_value=0, max_value=100, value=0, help="Prevents loyal customers from being falsely flagged as high risk if they have a rare cancellation.")
                children = st.number_input("CHILDREN", min_value=0, max_value=10, value=0)
                
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Center the submit button
        submit_col1, submit_col2, submit_col3 = st.columns([1, 1, 1])
        with submit_col2:
            submitted = st.form_submit_button("📊 Analyze Booking Risk")

# --- PREDICTION RESULTS ---
if submitted:
    input_data = {
        "hotel": hotel,
        "lead_time": lead_time,
        "market_segment": market_segment,
        "adr": adr,
        "deposit_type": deposit_type,
        "total_of_special_requests": total_of_special_requests,
        "previous_cancellations": previous_cancellations,
        "customer_type": customer_type,
        
        # Defaults (Some overridden by advanced settings)
        "arrival_date_year": 2016,
        "arrival_date_month": arrival_date_month,
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 1,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": adults,
        "children": float(children),
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "distribution_channel": "TA/TO" if "TA" in market_segment else "Direct",
        "is_repeated_guest": 1 if (previous_cancellations > 0 or previous_bookings_not_canceled > 0) else 0,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "days_in_waiting_list": 0,
        "required_car_parking_spaces": 0
    }
    
    with st.spinner("Analyzing risk parameters..."):
        try:
            response = requests.post(API_URL, json=input_data)
            if response.status_code == 200:
                result = response.json()
                pred_class = result['prediction']
                prob = result['cancellation_probability'] * 100
                
                with main_col:
                    if pred_class == "Canceled":
                        st.markdown(f"""
                        <div style="background-color: {card_bg}; padding: 40px; border-radius: 12px; border-top: 6px solid #d32f2f; box-shadow: 0 10px 30px rgba(0,0,0,0.08); display: flex; justify-content: space-between; align-items: center; margin-top: 30px; border-left: 1px solid {border_color}; border-right: 1px solid {border_color}; border-bottom: 1px solid {border_color};">
                           <div>
                              <span style="background-color: #fdecea; color: #d32f2f; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 700;">⚠️ High Risk Detected</span>
                              <h1 style="margin: 16px 0 8px 0; font-size: 42px; color: {text_main}; font-weight: 700;">{prob:.0f}% Cancellation Risk</h1>
                              <p style="color: {text_muted}; font-size: 16px; margin: 0;">Driven primarily by <strong>Lead Time</strong> and <strong>Deposit Policy</strong>.</p>
                           </div>
                           <div style="display: flex; flex-direction: column; gap: 12px;">
                              <button style="background: {card_bg}; border: 1px solid {border_color}; color: {brand_blue}; padding: 12px 24px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: 0.2s;">
                                 📄 Require Deposit
                              </button>
                              <button style="background: {card_bg}; border: 1px solid {border_color}; color: {brand_blue}; padding: 12px 24px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: 0.2s;">
                                 ✉️ Send Engagement Email
                              </button>
                           </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="background-color: {card_bg}; padding: 40px; border-radius: 12px; border-top: 6px solid #10b981; box-shadow: 0 10px 30px rgba(0,0,0,0.08); display: flex; justify-content: space-between; align-items: center; margin-top: 30px; border-left: 1px solid {border_color}; border-right: 1px solid {border_color}; border-bottom: 1px solid {border_color};">
                           <div>
                              <span style="background-color: #d1fae5; color: #047857; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 700;">✅ Low Risk</span>
                              <h1 style="margin: 16px 0 8px 0; font-size: 42px; color: {text_main}; font-weight: 700;">{prob:.0f}% Cancellation Risk</h1>
                              <p style="color: {text_muted}; font-size: 16px; margin: 0;">This booking profile shows strong intent to stay.</p>
                           </div>
                           <div style="display: flex; flex-direction: column; gap: 12px;">
                              <button style="background: {card_bg}; border: 1px solid {border_color}; color: {brand_blue}; padding: 12px 24px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; display: flex; align-items: center; justify-content: center;">
                                 🎉 Auto-Confirm Booking
                              </button>
                           </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
            else:
                st.error(f"Error from API: {response.status_code} - {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Connection Error: Ensure backend FastAPI server is running at http://127.0.0.1:8000")

# --- FOOTER ---
st.markdown(f"""
<div class="custom-footer">
    <div>© 2024 Predictive Hospitality Engine | Powered by Advanced AI</div>
    <div style="display: flex; gap: 20px;">
        <span style="text-decoration: underline; cursor: pointer;">Terms of Service</span>
        <span style="text-decoration: underline; cursor: pointer;">Privacy Policy</span>
        <span style="text-decoration: underline; cursor: pointer;">Technical Status</span>
    </div>
</div>
""", unsafe_allow_html=True)
