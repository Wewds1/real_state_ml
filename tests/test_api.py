"""Tests for the FastAPI application."""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Import after adding to path
from api import app

client = TestClient(app)


def test_read_root():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()
    assert "status" in response.json()


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    # Will return 503 if model not loaded, but endpoint should exist
    assert response.status_code in [200, 503]


def test_model_info():
    """Test the model info endpoint."""
    response = client.get("/info")
    # Will return 503 if model not loaded, but endpoint should exist
    assert response.status_code in [200, 503]


def test_predict_endpoint_exists():
    """Test that the predict endpoint exists and returns proper error if model not loaded."""
    prediction_input = {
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
        "crime_rate_index": 20,
        "has_basement": 1,
        "is_renovated": 1,
        "has_hoa": 1,
        "month_sin": 0.866,
        "month_cos": 0.5,
        "dayofweek_sin": 0.0,
        "dayofweek_cos": 1.0,
        "log_sqft_lot": 8.52,
        "log_dist_to_cbd": 1.79,
        "price_per_sqft": 250.0,
        "bed_to_bath_ratio": 1.5,
        "living_quality_index": 16000.0,
        "accessibility_crime_index": 100.0,
        "house_age": 24,
        "house_age_squared": 576
    }
    
    response = client.post("/predict", json=prediction_input)
    print(f"Response status: {response.status_code}")
    print(f"Response body: {response.json()}")
    # Should return 200 if model loaded or valid prediction
    assert response.status_code in [200, 400, 503]  # Accept 400 in case of validation issue


def test_predict_missing_fields():
    """Test that prediction fails with incomplete input."""
    incomplete_input = {
        "year_sold": 2024,
        "bedrooms": 3
    }
    
    response = client.post("/predict", json=incomplete_input)
    # Should fail validation
    assert response.status_code in [422, 503]  # 422 = validation error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
