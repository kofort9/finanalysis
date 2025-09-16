"""
Pytest configuration and fixtures for testing.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import os


@pytest.fixture
def sample_csv_data():
    """Create sample CSV data for testing."""
    dates = pd.date_range('2024-01-01 08:00:00', periods=100, freq='1min')
    data = []
    
    base_price = 450.0
    for i, date in enumerate(dates):
        # Generate realistic price movement
        price_change = np.random.normal(0, 0.001)
        base_price *= (1 + price_change)
        
        # Generate OHLC
        open_price = base_price
        high_price = open_price * (1 + abs(np.random.normal(0, 0.0005)))
        low_price = open_price * (1 - abs(np.random.normal(0, 0.0005)))
        close_price = open_price + np.random.normal(0, 0.0002) * open_price
        
        # Ensure OHLC consistency
        high_price = max(high_price, open_price, close_price)
        low_price = min(low_price, open_price, close_price)
        
        volume = max(100, np.random.normal(1000, 300))
        average = (high_price + low_price + close_price) / 3
        bar_count = max(1, int(volume / 100))
        
        data.append({
            'date': date.strftime('%Y-%m-%d %H:%M:%S+00:00'),
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2),
            'volume': round(volume, 1),
            'average': round(average, 2),
            'barCount': bar_count
        })
        
        base_price = close_price
    
    return data


@pytest.fixture
def sample_csv_file(sample_csv_data, tmp_path):
    """Create a temporary CSV file with sample data."""
    csv_file = tmp_path / "sample_data.csv"
    
    df = pd.DataFrame(sample_csv_data)
    df.to_csv(csv_file, index=False)
    
    return str(csv_file)


@pytest.fixture
def invalid_csv_file(tmp_path):
    """Create a CSV file with invalid data for testing error handling."""
    csv_file = tmp_path / "invalid_data.csv"
    
    # Create CSV with missing columns
    invalid_data = {
        'date': ['2024-01-01 08:00:00+00:00'],
        'open': [100.0],
        'close': [101.0]
        # Missing required columns
    }
    
    df = pd.DataFrame(invalid_data)
    df.to_csv(csv_file, index=False)
    
    return str(csv_file)


@pytest.fixture
def malformed_csv_file(tmp_path):
    """Create a malformed CSV file for testing error handling."""
    csv_file = tmp_path / "malformed_data.csv"
    
    # Create malformed CSV content
    with open(csv_file, 'w') as f:
        f.write("date,open,high,low,close,volume,average,barCount\n")
        f.write("2024-01-01 08:00:00+00:00,100.0,101.0,99.0,100.5,1000.0,100.25,10\n")
        f.write("invalid_date,invalid_price,invalid_price,invalid_price,invalid_price,invalid_volume,invalid_avg,invalid_count\n")
    
    return str(csv_file)


@pytest.fixture
def real_spy_data():
    """Fixture for real SPY data - loads a small sample for testing."""
    spy_file = Path("SPY_1min_20150620_to_20250617_full_utc.csv")
    if spy_file.exists():
        # Load just the first 1000 rows for testing
        df = pd.read_csv(spy_file, nrows=1000)
        return df
    return None


@pytest.fixture
def csv_loader():
    """Create CSVLoader instance for testing."""
    from src.data.csv_loader import CSVLoader
    return CSVLoader()
