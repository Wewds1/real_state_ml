"""FastAPI application for real estate price prediction."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
import numpy as np
import pickle
from pathlib import Path

app = FastAPI(
    title="Real Estate Price Prediction API",
    description="Production API for predicting house prices based on features",
    version="1.0.0"
)

# Add CORS middleware (allow requests from frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
MODEL_PATH = Path(__file__).parent / "random_forest_model.pkl"

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    model = None
    print(f"Warning: Model not found at {MODEL_PATH}")


class PredictionInput(BaseModel):
    """Input schema for prediction requests."""
    year_sold: int
    month_sold: int
    day_sold: int
    day_of_week_sold: int
    is_weekend_sold: int
    bedrooms: int
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: int
    waterfront: int
    grade: int
    sqft_basement: float
    year_built: int
    year_renovated: int
    hoa_fee_monthly: float
    latitude: float
    longitude: float
    dist_to_cbd_miles: float
    transit_score: float
    school_rating_mean: float
    crime_rate_index: float
    has_basement: int = 0
    is_renovated: int = 0
    has_hoa: int = 0
    month_sin: float = 0.0
    month_cos: float = 0.0
    dayofweek_sin: float = 0.0
    dayofweek_cos: float = 0.0
    log_sqft_lot: float = 0.0
    log_dist_to_cbd: float = 0.0
    price_per_sqft: float = 0.0
    bed_to_bath_ratio: float = 0.0
    living_quality_index: float = 0.0
    accessibility_crime_index: float = 0.0
    house_age: int = 0
    house_age_squared: int = 0

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "year_sold": 2024,
                "month_sold": 5,
                "day_sold": 12,
                "day_of_week_sold": 0,
                "is_weekend_sold": 0,
                "bedrooms": 3,
                "bathrooms": 2.0,
                "sqft_living": 2000,
                "sqft_lot": 5000,
                "floors": 2,
                "waterfront": 0,
                "grade": 8,
                "sqft_basement": 500,
                "year_built": 2000,
                "year_renovated": 2010,
                "hoa_fee_monthly": 200,
                "latitude": 47.5,
                "longitude": -122.3,
                "dist_to_cbd_miles": 5,
                "transit_score": 70,
                "school_rating_mean": 8.5,
                "crime_rate_index": 20
            }
        }
    )


class PredictionOutput(BaseModel):
    """Output schema for predictions."""
    predicted_log_price: float
    predicted_price: float
    confidence_interval_lower: float
    confidence_interval_upper: float


@app.get("/")
def read_root():
    """API health check endpoint."""
    return {
        "message": "Real Estate Price Prediction API is running",
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.get("/health")
def health_check():
    """Health check endpoint."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """
    Predict house price based on input features.
    
    **Input:** House features (bedrooms, bathrooms, sqft_living, etc.)
    
    **Output:** Predicted sale price in dollars
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    try:
        # Convert input to feature array (must match training order)
        feature_names = [
            'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront',
            'grade', 'sqft_basement', 'year_built', 'year_renovated', 'hoa_fee_monthly',
            'latitude', 'longitude', 'dist_to_cbd_miles', 'transit_score', 'school_rating_mean',
            'crime_rate_index', 'has_basement', 'is_renovated', 'has_hoa', 'year_sold',
            'month_sold', 'day_sold', 'day_of_week_sold', 'is_weekend_sold', 'month_sin',
            'month_cos', 'dayofweek_sin', 'dayofweek_cos', 'log_sqft_lot', 'log_dist_to_cbd',
            'price_per_sqft', 'bed_to_bath_ratio', 'living_quality_index',
            'accessibility_crime_index', 'house_age', 'house_age_squared'
        ]
        
        features = np.array([[
            input_data.bedrooms,
            input_data.bathrooms,
            input_data.sqft_living,
            input_data.sqft_lot,
            input_data.floors,
            input_data.waterfront,
            input_data.grade,
            input_data.sqft_basement,
            input_data.year_built,
            input_data.year_renovated,
            input_data.hoa_fee_monthly,
            input_data.latitude,
            input_data.longitude,
            input_data.dist_to_cbd_miles,
            input_data.transit_score,
            input_data.school_rating_mean,
            input_data.crime_rate_index,
            input_data.has_basement,
            input_data.is_renovated,
            input_data.has_hoa,
            input_data.year_sold,
            input_data.month_sold,
            input_data.day_sold,
            input_data.day_of_week_sold,
            input_data.is_weekend_sold,
            input_data.month_sin,
            input_data.month_cos,
            input_data.dayofweek_sin,
            input_data.dayofweek_cos,
            input_data.log_sqft_lot,
            input_data.log_dist_to_cbd,
            input_data.price_per_sqft,
            input_data.bed_to_bath_ratio,
            input_data.living_quality_index,
            input_data.accessibility_crime_index,
            input_data.house_age,
            input_data.house_age_squared
        ]])
        
        # Make prediction
        predicted_log_price = model.predict(features)[0]
        predicted_price = np.exp(predicted_log_price) - 1
        
        # Estimate confidence interval (±15%)
        margin = predicted_price * 0.15
        
        return PredictionOutput(
            predicted_log_price=float(predicted_log_price),
            predicted_price=float(predicted_price),
            confidence_interval_lower=float(predicted_price - margin),
            confidence_interval_upper=float(predicted_price + margin)
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.get("/info")
def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model).__name__),
        "description": "Random Forest Regressor trained on real estate features",
        "target_variable": "log(sale_price)",
        "features_count": model.n_features_in_ if hasattr(model, 'n_features_in_') else "Unknown"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7000)
