FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (libomp for XGBoost)
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY churn_api.py .
COPY scaler.pkl .
COPY label_encoders.pkl .
COPY feature_names.pkl .
COPY mlruns ./mlruns

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV MLFLOW_ALLOW_FILE_STORE=true
ENV MLFLOW_TRACKING_URI=file:///app/mlruns

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "churn_api:app", "--host", "0.0.0.0", "--port", "8000"]
