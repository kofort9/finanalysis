"""
Unit tests for Yahoo Finance data provider.

Tests the YahooPriceProvider implementation to ensure:
- Correct data fetching from yfinance
- Proper data format and column structure
- Error handling for invalid symbols
- Date range filtering
"""

import pytest
from datetime import date, timedelta
import pandas as pd

from data.providers.yahoo import YahooPriceProvider


class TestYahooPriceProvider:
    """Test suite for Yahoo Finance price provider."""

    @pytest.fixture
    def provider(self):
        """Create a YahooPriceProvider instance for testing."""
        return YahooPriceProvider()

    def test_provider_initialization(self, provider):
        """Test that provider can be instantiated."""
        assert provider is not None
        assert isinstance(provider, YahooPriceProvider)

    def test_get_history_returns_dataframe(self, provider):
        """Test that get_history returns a pandas DataFrame."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        assert isinstance(df, pd.DataFrame)

    def test_get_history_has_required_columns(self, provider):
        """Test that returned DataFrame has required columns."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        required_columns = {'date', 'adj_close', 'volume'}
        assert required_columns.issubset(set(df.columns))

    def test_get_history_date_column_is_datetime(self, provider):
        """Test that the date column is datetime64 type."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        if not df.empty:
            assert pd.api.types.is_datetime64_any_dtype(df['date'])

    def test_get_history_sorted_by_date(self, provider):
        """Test that results are sorted by date in ascending order."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        if len(df) > 1:
            assert df['date'].is_monotonic_increasing

    def test_get_history_invalid_symbol_returns_empty(self, provider):
        """Test that invalid symbol returns empty DataFrame."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("INVALID_SYMBOL_XYZ123", start, end)

        # Should return empty DataFrame with correct columns
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert set(df.columns) == {'date', 'adj_close', 'volume'}

    def test_get_history_future_dates_returns_empty(self, provider):
        """Test that future date range returns empty DataFrame."""
        start = date(2030, 1, 1)
        end = date(2030, 1, 10)

        df = provider.get_history("SPY", start, end)

        # Future dates should return empty
        assert len(df) == 0

    def test_get_history_adj_close_is_numeric(self, provider):
        """Test that adj_close values are numeric."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        if not df.empty:
            assert pd.api.types.is_numeric_dtype(df['adj_close'])

    def test_get_history_volume_is_numeric(self, provider):
        """Test that volume values are numeric."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        if not df.empty:
            assert pd.api.types.is_numeric_dtype(df['volume'])

    def test_get_history_no_duplicate_dates(self, provider):
        """Test that there are no duplicate dates in results."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history("SPY", start, end)

        if not df.empty:
            assert df['date'].duplicated().sum() == 0

    @pytest.mark.parametrize("symbol", ["SPY", "QQQ", "VGT"])
    def test_get_history_multiple_symbols(self, provider, symbol):
        """Test fetching data for multiple common ETF symbols."""
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        df = provider.get_history(symbol, start, end)

        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert 'adj_close' in df.columns
            assert 'volume' in df.columns
