"""Script to train and save the model."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from model import train_random_forest_model, save_model, evaluate_model
from sklearn.model_selection import train_test_split


def main():
    """Train and save the model."""
    print("Loading processed data...")
    data_path = Path(__file__).parent.parent / 'data' / 'real_estate_processed.csv'
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows × {len(df.columns)} columns")
    
    # Select features
    exclude_cols = ['property_id', 'transaction_date', 'neighborhood', 'zipcode', 'property_type', 
                    'view_quality', 'condition', 'season_sold', 'sale_price']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].fillna(0)
    y = df['log_sale_price']
    
    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Target: log_sale_price")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    print(f"\nTrain/Test Split: {len(X_train)} / {len(X_test)}")
    
    # Train model
    print("\nTraining Random Forest model...")
    model = train_random_forest_model(X_train, y_train)
    
    # Evaluate
    train_results = evaluate_model(model, X_train, y_train)
    test_results = evaluate_model(model, X_test, y_test)
    
    print(f"\nModel Performance:")
    print(f"  Train R²: {train_results['r2']:.4f}")
    print(f"  Test R²:  {test_results['r2']:.4f}")
    print(f"  Train RMSE: {train_results['rmse']:.4f}")
    print(f"  Test RMSE:  {test_results['rmse']:.4f}")
    
    # Save model
    print("\nSaving model...")
    model_path = Path(__file__).parent.parent / 'src' / 'random_forest_model.pkl'
    save_model(model, str(model_path))
    print(f"Model saved to {model_path}")
    
    return model


if __name__ == '__main__':
    model = main()
    print("\nTraining completed successfully!")
