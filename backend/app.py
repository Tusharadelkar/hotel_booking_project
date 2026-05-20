from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field
import os

app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API to predict whether a hotel booking will be canceled or not.",
    version="1.0.0"
)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/best_model.pkl")
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Warning: Model not found at {MODEL_PATH}. Error: {e}")

class BookingInput(BaseModel):
    hotel: str = Field(..., example="Resort Hotel")
    lead_time: int = Field(..., example=342)
    arrival_date_year: int = Field(..., example=2015)
    arrival_date_month: str = Field(..., example="July")
    arrival_date_week_number: int = Field(..., example=27)
    arrival_date_day_of_month: int = Field(..., example=1)
    stays_in_weekend_nights: int = Field(..., example=0)
    stays_in_week_nights: int = Field(..., example=0)
    adults: int = Field(..., example=2)
    children: float = Field(..., example=0.0)
    babies: int = Field(..., example=0)
    meal: str = Field(..., example="BB")
    country: str = Field(..., example="PRT")
    market_segment: str = Field(..., example="Direct")
    distribution_channel: str = Field(..., example="Direct")
    is_repeated_guest: int = Field(..., example=0)
    previous_cancellations: int = Field(..., example=0)
    previous_bookings_not_canceled: int = Field(..., example=0)
    reserved_room_type: str = Field(..., example="C")
    assigned_room_type: str = Field(..., example="C")
    booking_changes: int = Field(..., example=3)
    deposit_type: str = Field(..., example="No Deposit")
    days_in_waiting_list: int = Field(..., example=0)
    customer_type: str = Field(..., example="Transient")
    adr: float = Field(..., example=0.0)
    required_car_parking_spaces: int = Field(..., example=0)
    total_of_special_requests: int = Field(..., example=0)

    class Config:
        schema_extra = {
            "example": {
                "hotel": "Resort Hotel",
                "lead_time": 342,
                "arrival_date_month": "July",
                "stays_in_weekend_nights": 0,
                "stays_in_week_nights": 0,
                "adults": 2,
                "children": 0.0,
                "babies": 0,
                "meal": "BB",
                "country": "PRT",
                "market_segment": "Direct",
                "distribution_channel": "Direct",
                "is_repeated_guest": 0,
                "previous_cancellations": 0,
                "previous_bookings_not_canceled": 0,
                "reserved_room_type": "C",
                "assigned_room_type": "C",
                "booking_changes": 3,
                "deposit_type": "No Deposit",
                "days_in_waiting_list": 0,
                "customer_type": "Transient",
                "adr": 0.0,
                "required_car_parking_spaces": 0,
                "total_of_special_requests": 0
            }
        }

@app.get("/")
def home():
    return {"message": "Welcome to Hotel Booking Cancellation Prediction system."}

@app.post("/predict")
def predict_cancellation(booking: BookingInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    try:
        input_data = pd.DataFrame([booking.dict()])
        
        # Predict using the loaded model (pipeline handles preprocessing)
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[:, 1]
        
        result = "Canceled" if prediction[0] == 1 else "Not Canceled"
        
        return {
            "prediction": result,
            "cancellation_probability": round(probability[0], 4)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
