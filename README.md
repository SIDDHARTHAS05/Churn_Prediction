# Customer Churn Prediction API

A production-ready REST API for predicting customer churn using XGBoost, served with FastAPI and tracked with MLflow.

---

## Project Structure

```
├── churn_api.py          # FastAPI application
├── Dockerfile            # Container definition
├── docker-compose.yml    # Local deployment config
├── requirements.txt      # Python dependencies
├── .env.template         # Environment variable template
├── scaler.pkl            # Preprocessing: StandardScaler
├── label_encoders.pkl    # Preprocessing: LabelEncoders
├── feature_names.pkl     # Feature column order
└── mlruns/               # MLflow experiment tracking
```

---

## API Endpoints

### GET /health
Returns API status and model availability.
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "model_loaded": true
}
```

### GET /model_info
Returns model metadata.
```json
{
  "name": "Churn Classifier",
  "version": "1.0",
  "algorithm": "XGBoost",
  "accuracy": 0.8023,
  "roc_auc": 0.8456,
  "deployment_date": "2024-01-01"
}
```

### POST /predict
Single customer churn prediction.

**Request:**
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 24,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 65.5,
  "TotalCharges": 1570.0
}
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.87,
  "risk_level": "high",
  "timestamp": "2024-01-01T12:00:00"
}
```

Risk levels: `low` (< 0.4), `medium` (0.4–0.7), `high` (> 0.7)

### POST /predict_batch
Batch predictions for multiple customers.

**Request:**
```json
{
  "customers": [ { ...customer1... }, { ...customer2... } ]
}
```

**Response:**
```json
{
  "predictions": [ { ...prediction1... }, { ...prediction2... } ],
  "total_processed": 2
}
```

---

## Running Locally

### Option 1: Docker (recommended)
```bash
# Build and start
docker-compose up --build

# Stop
docker-compose down
```

### Option 2: Direct
```bash
pip install -r requirements.txt
uvicorn churn_api:app --host 0.0.0.0 --port 8000 --reload
```

---

## Testing

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":24,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":65.5,"TotalCharges":1570.0}'
```

Interactive docs: http://localhost:8000/docs

---

## Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.8023 |
| ROC-AUC   | 0.8456 |
| Precision | ~0.78  |
| Recall    | ~0.65  |

---

## Deployment Checklist

- [x] Model trained and registered in MLflow
- [x] FastAPI endpoints implemented and tested
- [x] Input validation with Pydantic
- [x] Error handling on all endpoints
- [x] Docker container built and running
- [x] Health check endpoint available
- [x] Requirements pinned to exact versions
- [x] Environment variables documented

---

## Monitoring

Key metrics to track in production:
- **Latency**: p50, p99 response times
- **Throughput**: requests per second
- **Error rate**: 4xx/5xx responses
- **Model drift**: monitor feature distributions over time

Logs are written via Python's `logging` module and visible in Docker with:
```bash
docker logs churn-api -f
```
