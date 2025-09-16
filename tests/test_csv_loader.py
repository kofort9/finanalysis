"""
Tests for CSV loader module.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import patch, mock_open
import tempfile
import os

from src.data.csv_loader import CSVLoader


class TestCSVLoader:
    """Test cases for CSVLoader class."""
    
    def test_init(self):
        """Test CSVLoader initialization."""
        loader = CSVLoader()
        assert loader is not None
    
    def test_load_csv_success(self, csv_loader, sample_csv_file):
        """Test successful CSV loading."""
        df = csv_loader.load_csv(sample_csv_file)
        
        # Check basic structure
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert isinstance(df.index, pd.DatetimeIndex)
        
        # Check required columns
        required_columns = ['open', 'high', 'low', 'close', 'volume', 'average', 'barCount']
        for col in required_columns:
            assert col in df.columns
        
        # Check data types
        assert pd.api.types.is_numeric_dtype(df['open'])
        assert pd.api.types.is_numeric_dtype(df['close'])
        assert pd.api.types.is_integer_dtype(df['barCount'])
    
    def test_load_csv_file_not_found(self, csv_loader):
        """Test CSV loading with non-existent file."""
        with pytest.raises(FileNotFoundError):
            csv_loader.load_csv("non_existent_file.csv")
    
    def test_load_csv_missing_columns(self, csv_loader, invalid_csv_file):
        """Test CSV loading with missing required columns."""
        with pytest.raises(ValueError, match="Missing required columns"):
            csv_loader.load_csv(invalid_csv_file)
    
    def test_load_csv_malformed_data(self, csv_loader, malformed_csv_file):
        """Test CSV loading with malformed data."""
        # Should handle malformed data gracefully
        df = csv_loader.load_csv(malformed_csv_file)
        assert isinstance(df, pd.DataFrame)
        # Should have removed the malformed row
        assert len(df) == 1
    
    def test_validate_data_success(self, csv_loader, sample_csv_data):
        """Test data validation with valid data."""
        df = pd.DataFrame(sample_csv_data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        # Convert to proper types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'average']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col])
        df['barCount'] = df['barCount'].astype(int)
        
        assert csv_loader.validate_data(df) is True
    
    def test_validate_data_empty_dataframe(self, csv_loader):
        """Test data validation with empty DataFrame."""
        df = pd.DataFrame()
        assert csv_loader.validate_data(df) is False
    
    def test_validate_data_negative_prices(self, csv_loader):
        """Test data validation with negative prices."""
        df = pd.DataFrame({
            'open': [100.0, -50.0],
            'high': [101.0, 99.0],
            'low': [99.0, 98.0],
            'close': [100.5, 98.5],
            'volume': [1000.0, 1000.0],
            'average': [100.25, 98.25],
            'barCount': [10, 10]
        })
        df.index = pd.date_range('2024-01-01', periods=2, freq='1min')
        
        assert csv_loader.validate_data(df) is False
    
    def test_validate_data_negative_volume(self, csv_loader):
        """Test data validation with negative volume."""
        df = pd.DataFrame({
            'open': [100.0, 101.0],
            'high': [101.0, 102.0],
            'low': [99.0, 100.0],
            'close': [100.5, 101.5],
            'volume': [1000.0, -500.0],
            'average': [100.25, 101.25],
            'barCount': [10, 10]
        })
        df.index = pd.date_range('2024-01-01', periods=2, freq='1min')
        
        assert csv_loader.validate_data(df) is False
    
    def test_validate_data_ohlc_inconsistency(self, csv_loader):
        """Test data validation with OHLC inconsistency."""
        df = pd.DataFrame({
            'open': [100.0, 101.0],
            'high': [99.0, 102.0],  # High < Open (inconsistent)
            'low': [99.0, 100.0],
            'close': [100.5, 101.5],
            'volume': [1000.0, 1000.0],
            'average': [100.25, 101.25],
            'barCount': [10, 10]
        })
        df.index = pd.date_range('2024-01-01', periods=2, freq='1min')
        
        assert csv_loader.validate_data(df) is False
    
    def test_validate_data_duplicate_timestamps(self, csv_loader):
        """Test data validation with duplicate timestamps."""
        df = pd.DataFrame({
            'open': [100.0, 101.0],
            'high': [101.0, 102.0],
            'low': [99.0, 100.0],
            'close': [100.5, 101.5],
            'volume': [1000.0, 1000.0],
            'average': [100.25, 101.25],
            'barCount': [10, 10]
        })
        # Create duplicate timestamps
        df.index = pd.DatetimeIndex(['2024-01-01 08:00:00', '2024-01-01 08:00:00'])
        
        assert csv_loader.validate_data(df) is False
    
    def test_get_data_summary(self, csv_loader, sample_csv_data):
        """Test data summary generation."""
        df = pd.DataFrame(sample_csv_data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        # Convert to proper types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'average']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col])
        df['barCount'] = df['barCount'].astype(int)
        
        summary = csv_loader.get_data_summary(df)
        
        assert 'total_rows' in summary
        assert 'date_range' in summary
        assert 'price_range' in summary
        assert 'volume_stats' in summary
        
        assert summary['total_rows'] == len(df)
        assert 'start' in summary['date_range']
        assert 'end' in summary['date_range']
    
    def test_get_data_summary_empty_dataframe(self, csv_loader):
        """Test data summary with empty DataFrame."""
        df = pd.DataFrame()
        summary = csv_loader.get_data_summary(df)
        assert summary == {}
    
    def test_load_csv_with_real_data(self, csv_loader):
        """Test loading with real SPY data if available."""
        spy_file = "SPY_1min_20150620_to_20250617_full_utc.csv"
        if Path(spy_file).exists():
            # Load just first 1000 rows for testing
            df = csv_loader.load_csv(spy_file)
            
            # Should have loaded data successfully
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0
            
            # Check that it has the expected structure
            required_columns = ['open', 'high', 'low', 'close', 'volume', 'average', 'barCount']
            for col in required_columns:
                assert col in df.columns
            
            # Check data types
            assert pd.api.types.is_numeric_dtype(df['open'])
            assert pd.api.types.is_numeric_dtype(df['close'])
            # barCount might be nullable integer type now
            assert pd.api.types.is_integer_dtype(df['barCount']) or df['barCount'].dtype.name == 'Int64'
            
            # Data should be loaded even if validation has warnings
            # (we now handle duplicate timestamps and other issues gracefully)
    
    @patch('pandas.read_csv')
    def test_load_csv_pandas_error(self, mock_read_csv, csv_loader):
        """Test CSV loading when pandas raises an error."""
        mock_read_csv.side_effect = Exception("Pandas error")
        
        with pytest.raises(Exception, match="Error loading CSV file"):
            csv_loader.load_csv("test.csv")
    
    def test_load_csv_handles_nan_values(self, csv_loader, tmp_path):
        """Test CSV loading handles NaN values correctly."""
        csv_file = tmp_path / "nan_data.csv"
        
        # Create CSV with some NaN values
        data = {
            'date': ['2024-01-01 08:00:00+00:00', '2024-01-01 08:01:00+00:00', '2024-01-01 08:02:00+00:00'],
            'open': [100.0, 101.0, np.nan],
            'high': [101.0, 102.0, 103.0],
            'low': [99.0, 100.0, 101.0],
            'close': [100.5, 101.5, 102.5],
            'volume': [1000.0, 1000.0, 1000.0],
            'average': [100.25, 101.25, 102.25],
            'barCount': [10, 10, 10]
        }
        
        df = pd.DataFrame(data)
        df.to_csv(csv_file, index=False)
        
        # Should remove NaN rows
        result_df = csv_loader.load_csv(str(csv_file))
        assert len(result_df) == 2  # Should have removed the NaN row
