import os
import json
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Initialize FastAPI app
app = FastAPI(
    title="Car Price Prediction API",
    description="API for predicting car prices using machine learning regression models.",
    version="1.0.0"
)

# Define request schema
class CarRequest(BaseModel):
    brand: str = Field(..., description="Brand/Make of the car (e.g., toyota, mazda, audi)")
    horsepower: float = Field(..., description="Engine horsepower", ge=10, le=500)
    enginesize: float = Field(..., description="Engine size in cc/ci", ge=10, le=600)
    curbweight: float = Field(..., description="Curb weight in lbs", ge=500, le=6000)
    highwaympg: float = Field(..., description="Highway miles per gallon", ge=5, le=100)
    citympg: float = Field(default=None, description="City miles per gallon", ge=5, le=100)
    carbody: str = Field(..., description="Car body style (e.g., sedan, hatchback, convertible)")
    fueltype: str = Field(..., description="Fuel type (e.g., gas, diesel)")
    aspiration: str = Field(..., description="Aspiration type (e.g., std, turbo)")
    drivewheel: str = Field(..., description="Drive wheel configuration (e.g., fwd, rwd, 4wd)")

# Global variables for model and metadata
model = None
metadata = None
averages = {}

@app.on_event("startup")
def load_resources():
    global model, metadata, averages
    
    model_path = "models/car_model.joblib"
    metadata_path = "models/metadata.json"
    
    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        print("Warning: Model or Metadata not found. Please run src/train.py first.")
        return
        
    try:
        model = joblib.load(model_path)
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            
        averages = metadata.get("averages", {})
        print("Model and metadata loaded successfully.")
    except Exception as e:
        print(f"Error loading resources: {e}")

@app.get("/api/model-info")
def get_model_info():
    """Returns training details, feature importances, and evaluation metrics of the model (converted to INR)."""
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata not loaded. Train the model first.")
    
    import copy
    inr_metadata = copy.deepcopy(metadata)
    
    # Convert averages price to INR
    if "averages" in inr_metadata and "price" in inr_metadata["averages"]:
        inr_metadata["averages"]["price"] *= 83.0
        
    # Convert best model metrics to INR
    if "metrics" in inr_metadata:
        if "mae" in inr_metadata["metrics"]:
            inr_metadata["metrics"]["mae"] *= 83.0
        if "rmse" in inr_metadata["metrics"]:
            inr_metadata["metrics"]["rmse"] *= 83.0
            
    # Convert all models metrics to INR
    if "all_models" in inr_metadata:
        for model_name, metrics in inr_metadata["all_models"].items():
            if "mae" in metrics:
                metrics["mae"] *= 83.0
            if "rmse" in metrics:
                metrics["rmse"] *= 83.0
                
    return inr_metadata

@app.get("/api/dataset")
def get_dataset():
    """Returns the cleaned dataset for interactive visualization."""
    csv_path = "data/car_prices_cleaned.csv"
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="Cleaned dataset CSV not found. Train the model first.")
        
    try:
        df = pd.read_csv(csv_path)
        # Select key columns to minimize payload size while providing rich data for charts
        display_cols = [
            'brand', 'CarName', 'price', 'enginesize', 'horsepower', 
            'curbweight', 'highwaympg', 'carbody', 'fueltype'
        ]
        # Convert prices to INR
        df['price'] = df['price'] * 83.0
        records = df[display_cols].to_dict(orient="records")
        return {"data": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {e}")

@app.post("/api/predict")
def predict(features: CarRequest):
    """Predicts the car price based on input features using the trained pipeline."""
    global model, averages
    
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded. Please run src/train.py and restart the server."
        )
        
    try:
        # Calculate citympg if not provided (typically ~80% of highwaympg)
        city_mpg_val = features.citympg if features.citympg is not None else round(features.highwaympg * 0.85)
        
        # Build DataFrame with the 12 features expected by the training pipeline
        input_data = pd.DataFrame([{
            'brand': features.brand.lower(),
            'horsepower': features.horsepower,
            'enginesize': features.enginesize,
            'curbweight': features.curbweight,
            'highwaympg': features.highwaympg,
            'citympg': city_mpg_val,
            'carbody': features.carbody.lower(),
            'fueltype': features.fueltype.lower(),
            'aspiration': features.aspiration.lower(),
            'drivewheel': features.drivewheel.lower(),
            'carwidth': averages.get('carwidth', 65.9),
            'carlength': averages.get('carlength', 174.0)
        }])
        
        # Predict price using the pipeline (USD) and convert to INR
        predicted_price_usd = float(model.predict(input_data)[0])
        predicted_price = predicted_price_usd * 83.0
        
        # Get brand average price for context comparison
        brand_avg_usd = averages.get("price", 13276.7) # fallback default
        
        # If dataset is loaded, we can find the actual brand mean
        csv_path = "data/car_prices_cleaned.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                brand_cars = df[df['brand'] == features.brand.lower()]
                if not brand_cars.empty:
                    brand_avg_usd = float(brand_cars['price'].mean())
            except Exception:
                pass
                
        brand_avg = brand_avg_usd * 83.0
                
        return {
            "prediction": predicted_price,
            "brand_average": brand_avg,
            "difference_percent": ((predicted_price - brand_avg) / brand_avg) * 100,
            "input_features": {
                "brand": features.brand,
                "horsepower": features.horsepower,
                "enginesize": features.enginesize,
                "curbweight": features.curbweight,
                "highwaympg": features.highwaympg,
                "citympg": city_mpg_val,
                "carbody": features.carbody,
                "fueltype": features.fueltype,
                "aspiration": features.aspiration,
                "drivewheel": features.drivewheel
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

# Serve frontend static files
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
else:
    print(f"Warning: Static directory '{static_dir}' not found. UI will not be served.")
