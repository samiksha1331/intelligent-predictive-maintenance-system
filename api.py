
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Intelligent Predictive Maintenance API",
    description="API for predicting industrial machine failures",
    version="1.0.0"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_model.pkl"

model = joblib.load(MODEL_PATH)


# Define input schema
class MachineInput(BaseModel):

    machine_type: Literal["L", "M", "H"]

    air_temp: float = Field(ge=0)
    process_temp: float = Field(ge=0)

    rotational_speed: int = Field(ge=0)
    torque: float = Field(ge=0)
    tool_wear: int = Field(ge=0)


# Health check endpoint
@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction endpoint
@app.post("/predict")
def predict_machine_failure(data: MachineInput):

    input_data = pd.DataFrame([{
        "Type": data.machine_type,
        "Air temperature [K]": data.air_temp,
        "Process temperature [K]": data.process_temp,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear
    }])

    prediction = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    return {
        "prediction": prediction,
        "failure_probability": round(probability, 4),
        "risk_percentage": round(probability * 100, 2),
        "result": (
            "Machine Failure Predicted"
            if prediction == 1
            else "No Machine Failure Predicted"
        )
    }
