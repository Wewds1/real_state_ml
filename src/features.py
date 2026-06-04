"""Feature engineering utilities."""
import pandas as pd
import numpy as np
from datetime import datetime


def clean_condition_column(df):
    """Standardize the condition column values."""
    condition_mapping = {
        'poor': 'Poor', 'Poor': 'Poor', 'POOR': 'Poor',
        'fair': 'Fair', 'Fair': 'Fair', 'FAIR': 'Fair',
        'average': 'Average', 'Average': 'Average', 'AVERAGE': 'Average', 'Avg': 'Average', 'avg': 'Average',
        'good': 'Good', 'Good': 'Good', 'GOOD': 'Good', 'good ': 'Good',
        'excellent': 'Excellent', 'Excellent': 'Excellent', 'EXCELLENT': 'Excellent', 'excellent ': 'Excellent'
    }
    df['condition'] = df['condition'].map(condition_mapping)
    return df


def handle_missing_values(df):
    """Handle missing values following domain rules."""
    # sqft_basement
    df['has_basement'] = (~df['sqft_basement'].isna()).astype(int)
    df['sqft_basement'] = df['sqft_basement'].fillna(0)
    
    # year_renovated
    df['is_renovated'] = (~df['year_renovated'].isna()).astype(int)
    df['year_renovated'] = df['year_renovated'].fillna(df['year_built'])
    
    # hoa_fee_monthly
    df['has_hoa'] = (~df['hoa_fee_monthly'].isna()).astype(int)
    df['hoa_fee_monthly'] = df['hoa_fee_monthly'].fillna(0)
    
    # school_rating_mean - impute with neighborhood median
    df['school_rating_mean'] = df['school_rating_mean'].fillna(
        df.groupby('neighborhood')['school_rating_mean'].transform('median')
    )
    
    return df


def extract_temporal_features(df):
    """Extract temporal features from transaction_date."""
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    
    df['year_sold'] = df['transaction_date'].dt.year
    df['month_sold'] = df['transaction_date'].dt.month
    df['day_sold'] = df['transaction_date'].dt.day
    df['day_of_week_sold'] = df['transaction_date'].dt.dayofweek
    df['is_weekend_sold'] = df['day_of_week_sold'].isin([5, 6]).astype(int)
    
    # Season mapping
    season_map = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                  3: 'Spring', 4: 'Spring', 5: 'Spring',
                  6: 'Summer', 7: 'Summer', 8: 'Summer',
                  9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}
    df['season_sold'] = df['month_sold'].map(season_map)
    
    return df


def create_cyclic_features(df):
    """Create sine and cosine features for cyclic variables."""
    df['month_sin'] = np.sin(2 * np.pi * df['month_sold'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month_sold'] / 12)
    
    df['dayofweek_sin'] = np.sin(2 * np.pi * df['day_of_week_sold'] / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['day_of_week_sold'] / 7)
    
    return df


def create_log_features(df):
    """Create log-transformed features for skewed distributions."""
    df['log_sqft_lot'] = np.log1p(df['sqft_lot'])
    df['log_dist_to_cbd'] = np.log1p(df['dist_to_cbd_miles'])
    df['log_sale_price'] = np.log1p(df['sale_price'])
    
    return df


def create_interaction_features(df):
    """Create interaction features."""
    df['price_per_sqft'] = df['sale_price'] / df['sqft_living']
    df['bed_to_bath_ratio'] = df['bedrooms'] / (df['bathrooms'] + 0.1)
    df['living_quality_index'] = df['sqft_living'] * df['grade']
    df['accessibility_crime_index'] = df['dist_to_cbd_miles'] * df['crime_rate_index']
    
    return df


def create_polynomial_features(df):
    """Create polynomial features."""
    df['house_age'] = df['year_sold'] - df['year_built']
    df['house_age_squared'] = df['house_age'] ** 2
    
    return df
