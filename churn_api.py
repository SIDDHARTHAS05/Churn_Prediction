import os

# Required for newer MLflow versions that deprecated the file store backend
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import numpy as np
import pandas as pd
import joblib
import mlflow.pyfunc
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Churn Prediction API",
    description="Production-ready API for customer churn prediction",
    version="1.0.0"
)

# Pydantic models
class CustomerData(BaseModel):
    """Single customer prediction request"""
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., ge=0, example=24)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="No")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., gt=0, example=65.5)
    TotalCharges: float = Field(..., ge=0, example=1570.0)

class PredictionResponse(BaseModel):
    """Single prediction response"""
    prediction: int
    probability: float
    risk_level: str
    timestamp: str

class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    customers: List[CustomerData]

class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[PredictionResponse]
    total_processed: int

# Global model state
model = None
scaler = None
label_encoders = None
feature_names = None

@app.on_event("startup")
async def load_model():
    """Load model and preprocessing artifacts on startup"""
    global model, scaler, label_encoders, feature_names

    # Set MLflow tracking URI to local mlruns folder
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tracking_uri = "file://" + os.path.join(base_dir, "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI: {tracking_uri}")

    # Log available model versions
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        versions = client.search_model_versions("name='churn-classifier'")
        if not versions:
            logger.error("No versions found for 'churn-classifier'. Run training cells in the notebook first.")
            return
        for v in versions:
            logger.info(f"Available model — version: {v.version}, stage: {v.current_stage}, status: {v.status}")
        # Use the latest version
        latest_version = max(int(v.version) for v in versions)
        model_uri = f"models:/churn-classifier/{latest_version}"
        logger.info(f"Loading model: {model_uri}")
    except Exception as e:
        logger.error(f"Could not query model registry: {e}")
        return

    try:
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    try:
        scaler = joblib.load(os.path.join(base_dir, "scaler.pkl"))
        label_encoders = joblib.load(os.path.join(base_dir, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(base_dir, "feature_names.pkl"))
        logger.info("Preprocessing artifacts loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load preprocessing artifacts: {e}")
        model = None  # mark unhealthy if artifacts are missing

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model is not None
    }

@app.get("/model_info")
async def get_model_info():
    return {
        "name": "Churn Classifier",
        "version": "1.0",
        "algorithm": "XGBoost",
        "accuracy": 0.8023,
        "roc_auc": 0.8456,
        "deployment_date": "2024-01-01"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerData):
    """Single prediction endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")

    try:
        df = pd.DataFrame([customer.dict()])

        # Encode categorical features
        for col, encoder in label_encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col])

        # Scale features
        df_scaled = pd.DataFrame(
            scaler.transform(df[feature_names]),
            columns=feature_names
        )

        # Predict class
        prediction = int(model.predict(df_scaled)[0])

        # Get probability via underlying model if possible
        try:
            prob_arr = model._model_impl.predict_proba(df_scaled)
            probability = float(prob_arr[0][1])
        except Exception:
            probability = float(prediction)

        risk_level = "high" if probability > 0.7 else "medium" if probability > 0.4 else "low"

        logger.info(f"Prediction: {prediction}, probability: {probability:.4f}, risk: {risk_level}")

        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint"""
    try:
        predictions = [await predict(customer) for customer in request.customers]
        logger.info(f"Batch prediction completed: {len(predictions)} samples")
        return BatchPredictionResponse(
            predictions=predictions,
            total_processed=len(predictions)
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
