"""Data loading and preprocessing utilities."""
import pandas as pd
import numpy as np
from pathlib import Path


def load_raw_data(filepath):
    """Load raw CSV data."""
    return pd.read_csv(filepath)


def save_processed_data(df, filepath):
    """Save processed dataframe to CSV."""
    df.to_csv(filepath, index=False)
