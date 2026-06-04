"""Tests for data processing pipeline."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from features import (
    clean_condition_column,
    handle_missing_values,
    extract_temporal_features,
    create_log_features
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    return pd.DataFrame({
        'condition': ['good', 'Good', 'GOOD', 'excellent', 'Excellent'],
        'sqft_basement': [1000, np.nan, 500, np.nan, 2000],
        'year_renovated': [2020, np.nan, 2015, np.nan, 2010],
        'hoa_fee_monthly': [100, np.nan, 150, np.nan, 200],
        'neighborhood': ['A', 'A', 'B', 'B', 'A'],
        'school_rating_mean': [8.5, 7.0, np.nan, 8.0, np.nan],
        'transaction_date': ['2024-01-15 10:30:00', '2024-02-20 14:15:00', '2024-03-10 09:45:00', '2024-04-05 16:20:00', '2024-05-12 11:00:00'],
        'year_built': [1990, 1995, 2000, 1985, 2005],
        'sqft_lot': [5000, 3000, 4000, 6000, 3500],
        'dist_to_cbd_miles': [5, 10, 3, 15, 7],
        'sale_price': [500000, 450000, 550000, 400000, 600000]
    })


def test_clean_condition_column(sample_data):
    """Test condition column cleaning."""
    df = clean_condition_column(sample_data.copy())
    assert df['condition'].unique().tolist() == ['Good', 'Excellent']


def test_handle_missing_values(sample_data):
    """Test missing value handling."""
    df = handle_missing_values(sample_data.copy())
    assert df['sqft_basement'].isnull().sum() == 0
    assert df['year_renovated'].isnull().sum() == 0
    assert df['hoa_fee_monthly'].isnull().sum() == 0
    assert 'has_basement' in df.columns
    assert 'is_renovated' in df.columns
    assert 'has_hoa' in df.columns


def test_extract_temporal_features(sample_data):
    """Test temporal feature extraction."""
    df = extract_temporal_features(sample_data.copy())
    assert 'year_sold' in df.columns
    assert 'month_sold' in df.columns
    assert 'day_sold' in df.columns
    assert 'day_of_week_sold' in df.columns
    assert 'is_weekend_sold' in df.columns
    assert 'season_sold' in df.columns


def test_create_log_features(sample_data):
    """Test log feature creation."""
    df = create_log_features(sample_data.copy())
    assert 'log_sqft_lot' in df.columns
    assert 'log_dist_to_cbd' in df.columns
    assert 'log_sale_price' in df.columns
    assert (df['log_sqft_lot'] >= 0).all()
