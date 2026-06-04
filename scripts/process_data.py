"""Main data processing pipeline."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data import load_raw_data, save_processed_data
from features import (
    clean_condition_column,
    handle_missing_values,
    extract_temporal_features,
    create_cyclic_features,
    create_log_features,
    create_interaction_features,
    create_polynomial_features
)


def main():
    """Run the complete data processing pipeline."""
    print("Loading raw data...")
    raw_data_path = Path(__file__).parent.parent / 'data' / 'real_estate_dirty.csv'
    df = load_raw_data(str(raw_data_path))
    
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Step 1: Deduplication
    print("\nStep 1: Deduplication...")
    initial_rows = len(df)
    df = df.drop_duplicates()
    dropped = initial_rows - len(df)
    print(f"Dropped {dropped} duplicate rows. Remaining: {len(df)}")
    
    # Step 2: Standardize categoricals
    print("\nStep 2: Standardizing condition column...")
    df = clean_condition_column(df)
    print(f"Condition values: {df['condition'].unique()}")
    
    # Step 3: Handle missing values
    print("\nStep 3: Handling missing values...")
    missing_before = df.isnull().sum().sum()
    df = handle_missing_values(df)
    missing_after = df.isnull().sum().sum()
    print(f"Missing values before: {missing_before}, after: {missing_after}")
    
    # Step 4: Extract temporal features
    print("\nStep 4: Extracting temporal features...")
    df = extract_temporal_features(df)
    print("Temporal features created: year_sold, month_sold, day_sold, day_of_week_sold, is_weekend_sold, season_sold")
    
    # Step 5: Create cyclic features
    print("\nStep 5: Creating cyclic features...")
    df = create_cyclic_features(df)
    print("Cyclic features created: month_sin, month_cos, dayofweek_sin, dayofweek_cos")
    
    # Step 6: Create log features
    print("\nStep 6: Creating log-transformed features...")
    df = create_log_features(df)
    print("Log features created: log_sqft_lot, log_dist_to_cbd, log_sale_price")
    
    # Step 7: Create interaction features
    print("\nStep 7: Creating interaction features...")
    df = create_interaction_features(df)
    print("Interaction features created: price_per_sqft, bed_to_bath_ratio, living_quality_index, accessibility_crime_index")
    
    # Step 8: Create polynomial features
    print("\nStep 8: Creating polynomial features...")
    df = create_polynomial_features(df)
    print("Polynomial features created: house_age, house_age_squared")
    
    # Save processed data
    print("\nSaving processed data...")
    processed_data_path = Path(__file__).parent.parent / 'data' / 'real_estate_processed.csv'
    save_processed_data(df, str(processed_data_path))
    print(f"Processed data saved to {processed_data_path}")
    print(f"Final dataset: {len(df)} rows × {len(df.columns)} columns")
    
    return df


if __name__ == '__main__':
    df = main()
    print("\nData processing pipeline completed successfully!")
