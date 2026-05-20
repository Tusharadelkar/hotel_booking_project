import streamlit as st
import requests
import pandas as pd
import json

# Configuration
st.set_page_config(
    page_title="Hotel Booking Prediction",
    page_icon="🏨",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# API Endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Custom CSS for styling
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-family: 'Arial Black', sans-serif;
        color: #2c3e50;
        margin-top: -20px;
        margin-bottom: 30px;
    }
    .predict-box-canceled {
        background-color: #ffeaea;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        margin-top: 20px;
    }
    .predict-box-not-canceled {
        background-color: #eaffea;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4caf50;
        margin-top: 20px;
    }
    .subheader {
        color: #34495e;
        border-bottom: 2px solid #ecf0f1;
        padding-bottom: 5px;
        margin-bottom: 15px;
        margin-top: 15px;
    }
    div.stButton > button:first-child {
        width: 100%;
        background-color: #2c3e50;
        color: white;
        border-radius: 8px;
        height: 50px;
        font-weight: bold;
        font-size: 18px;
        border: None;
        transition: 0.3s;
    }
    div.stButton > button:first-child:hover {
        background-color: #34495e;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>🏨 Fast Booking Cancellation Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7f8c8d;'>Predict cancellations instantly using the most important risk factors.</p>", unsafe_allow_html=True)

# Main Form Area
with st.form("prediction_form"):
    st.markdown("<h3 class='subheader'>🛎️ Key Booking Details</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        hotel = st.selectbox("Hotel Type", ["Resort Hotel", "City Hotel"])
        lead_time = st.number_input("Lead Time (days booked in advance)", min_value=0, max_value=750, value=30)
        market_segment = st.selectbox("Market Segment", ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups", "Complementary", "Aviation"])
        adr = st.number_input("Average Daily Rate ($)", min_value=-10.0, max_value=5000.0, value=100.0)
        
    with col2:
        deposit_type = st.selectbox("Deposit Policy", ["No Deposit", "Refundable", "Non Refund"])
        total_of_special_requests = st.number_input("Number of Special Requests", min_value=0, max_value=5, value=0)
        previous_cancellations = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=0)
        customer_type = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])

    # Submit button
    submitted = st.form_submit_button("🔍 Predict Cancellation")

if submitted:
    # Prepare data payload (mixing user inputs with sensible defaults for hidden features)
    input_data = {
        # User defined features
        "hotel": hotel,
        "lead_time": lead_time,
        "market_segment": market_segment,
        "adr": adr,
        "deposit_type": deposit_type,
        "total_of_special_requests": total_of_special_requests,
        "previous_cancellations": previous_cancellations,
        "customer_type": customer_type,
        
        # Default hidden features (standard typical booking)
        "arrival_date_year": 2016,
        "arrival_date_month": "July",
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 1,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0.0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "distribution_channel": "TA/TO" if "TA" in market_segment else "Direct",
        "is_repeated_guest": 1 if previous_cancellations > 0 else 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "days_in_waiting_list": 0,
        "required_car_parking_spaces": 0
    }
    
    with st.spinner("Connecting to Prediction API..."):
        try:
            response = requests.post(API_URL, json=input_data)
            if response.status_code == 200:
                result = response.json()
                pred_class = result['prediction']
                prob = result['cancellation_probability'] * 100
                
                # Display custom results
                if pred_class == "Canceled":
                    st.markdown(f"""
                    <div class='predict-box-canceled'>
                        <h2 style='color: #ff4b4b; margin: 0;'>⚠️ High Risk of Cancellation</h2>
                        <p style='font-size: 18px; margin-top: 10px;'>The model predicts that this booking will likely be <strong>Canceled</strong>.</p>
                        <p><strong>Cancellation Probability:</strong> <span style='font-size: 20px; font-weight: bold;'>{prob:.2f}%</span></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='predict-box-not-canceled'>
                        <h2 style='color: #4caf50; margin: 0;'>✅ Booking is Secure</h2>
                        <p style='font-size: 18px; margin-top: 10px; color:#000000;'>The model predicts that this booking will <strong>Not Be Canceled</strong>.</p>
                        <p style='color:#000000;'><strong>Cancellation Probability:</strong> <span style='font-size: 20px; font-weight: bold; color:#000000;'>{prob:.2f}%</span></p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.error(f"Error from API: {response.status_code} - {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Connection Error: Ensure backend FastAPI server is running at http://127.0.0.1:8000")
