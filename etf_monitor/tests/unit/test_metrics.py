"""
Unit tests for metrics calculations.

Tests the core metrics functions to ensure:
- Correct normalization of price series
- Accurate percentage change calculations
- Proper max drawdown computation
- Edge case handling (empty data, single point, etc.)
"""

import pytest
import pandas as pd
import numpy as np
from datetime import date

from core.metrics import normalize_series, compute_percent_change, compute_max_drawdown


class TestNormalizeSeries:
    """Test suite for normalize_series function."""

    def test_normalize_series_basic(self):
        """Test basic normalization to base 100."""
        df = pd.DataFrame({
            'adj_close': [100, 110, 120, 105]
        })

        result = normalize_series(df)

        assert abs(result.iloc[0] - 100.0) < 0.01
        assert abs(result.iloc[1] - 110.0) < 0.01
        assert abs(result.iloc[2] - 120.0) < 0.01
        assert abs(result.iloc[3] - 105.0) < 0.01

    def test_normalize_series_different_base(self):
        """Test normalization with different starting price."""
        df = pd.DataFrame({
            'adj_close': [50, 60, 70, 55]
        })

        result = normalize_series(df)

        assert result.iloc[0] == 100.0
        assert abs(result.iloc[1] - 120.0) < 0.01
        assert abs(result.iloc[2] - 140.0) < 0.01
        assert abs(result.iloc[3] - 110.0) < 0.01

    def test_normalize_series_empty_dataframe(self):
        """Test normalization with empty DataFrame."""
        df = pd.DataFrame({'adj_close': []})

        result = normalize_series(df)

        assert len(result) == 0

    def test_normalize_series_single_value(self):
        """Test normalization with single data point."""
        df = pd.DataFrame({'adj_close': [150]})

        result = normalize_series(df)

        assert len(result) == 1
        assert result.iloc[0] == 100.0

    def test_normalize_series_zero_starting_price(self):
        """Test handling of zero starting price."""
        df = pd.DataFrame({
            'adj_close': [0, 10, 20]
        })

        result = normalize_series(df)

        # Should handle gracefully, returning 100s
        assert all(result == 100)

    def test_normalize_series_with_nan(self):
        """Test handling of NaN values in starting price."""
        df = pd.DataFrame({
            'adj_close': [np.nan, 100, 110]
        })

        result = normalize_series(df)

        # Should handle NaN gracefully
        assert len(result) == 3


class TestComputePercentChange:
    """Test suite for compute_percent_change function."""

    def test_percent_change_positive(self):
        """Test positive percentage change."""
        df = pd.DataFrame({
            'adj_close': [100, 110, 120]
        })

        result = compute_percent_change(df)

        assert abs(result - 20.0) < 0.01  # 20% increase

    def test_percent_change_negative(self):
        """Test negative percentage change."""
        df = pd.DataFrame({
            'adj_close': [100, 90, 80]
        })

        result = compute_percent_change(df)

        assert abs(result - (-20.0)) < 0.01  # 20% decrease

    def test_percent_change_no_change(self):
        """Test zero percentage change."""
        df = pd.DataFrame({
            'adj_close': [100, 105, 95, 100]
        })

        result = compute_percent_change(df)

        assert abs(result - 0.0) < 0.01

    def test_percent_change_empty_dataframe(self):
        """Test with empty DataFrame."""
        df = pd.DataFrame({'adj_close': []})

        result = compute_percent_change(df)

        assert result == 0.0

    def test_percent_change_single_value(self):
        """Test with single data point."""
        df = pd.DataFrame({'adj_close': [100]})

        result = compute_percent_change(df)

        assert result == 0.0

    def test_percent_change_two_values(self):
        """Test with exactly two data points."""
        df = pd.DataFrame({
            'adj_close': [100, 150]
        })

        result = compute_percent_change(df)

        assert abs(result - 50.0) < 0.01

    def test_percent_change_with_nan(self):
        """Test handling of NaN values."""
        df = pd.DataFrame({
            'adj_close': [100, 110, np.nan]
        })

        result = compute_percent_change(df)

        # Should handle NaN gracefully
        assert result == 0.0

    def test_percent_change_zero_starting_price(self):
        """Test handling of zero starting price."""
        df = pd.DataFrame({
            'adj_close': [0, 10, 20]
        })

        result = compute_percent_change(df)

        # Should return 0 to avoid division by zero
        assert result == 0.0


class TestComputeMaxDrawdown:
    """Test suite for compute_max_drawdown function."""

    def test_max_drawdown_no_drawdown(self):
        """Test when prices only go up (no drawdown)."""
        df = pd.DataFrame({
            'adj_close': [100, 110, 120, 130]
        })

        result = compute_max_drawdown(df)

        assert result == 0.0

    def test_max_drawdown_simple(self):
        """Test simple drawdown scenario."""
        df = pd.DataFrame({
            'adj_close': [100, 120, 80, 100]  # Peak at 120, trough at 80
        })

        result = compute_max_drawdown(df)

        # Max drawdown should be (80 - 120) / 120 = -33.33%
        assert abs(result - (-33.33)) < 0.1

    def test_max_drawdown_multiple_peaks(self):
        """Test drawdown with multiple peaks and troughs."""
        df = pd.DataFrame({
            'adj_close': [100, 120, 90, 110, 70, 100]  # Worst at 70 from peak 120
        })

        result = compute_max_drawdown(df)

        # Max drawdown should be from 120 to 70 = -41.67%
        assert abs(result - (-41.67)) < 0.1

    def test_max_drawdown_continuous_decline(self):
        """Test continuous decline."""
        df = pd.DataFrame({
            'adj_close': [100, 90, 80, 70]
        })

        result = compute_max_drawdown(df)

        # Max drawdown should be -30% (from 100 to 70)
        assert abs(result - (-30.0)) < 0.1

    def test_max_drawdown_empty_dataframe(self):
        """Test with empty DataFrame."""
        df = pd.DataFrame({'adj_close': []})

        result = compute_max_drawdown(df)

        assert result == 0.0

    def test_max_drawdown_single_value(self):
        """Test with single data point."""
        df = pd.DataFrame({'adj_close': [100]})

        result = compute_max_drawdown(df)

        assert result == 0.0

    def test_max_drawdown_two_values_increase(self):
        """Test with two values (increase)."""
        df = pd.DataFrame({'adj_close': [100, 110]})

        result = compute_max_drawdown(df)

        assert result == 0.0

    def test_max_drawdown_two_values_decrease(self):
        """Test with two values (decrease)."""
        df = pd.DataFrame({'adj_close': [100, 90]})

        result = compute_max_drawdown(df)

        assert abs(result - (-10.0)) < 0.1

    def test_max_drawdown_recovery_after_drawdown(self):
        """Test drawdown followed by full recovery."""
        df = pd.DataFrame({
            'adj_close': [100, 120, 60, 120]  # Drawdown then recovery
        })

        result = compute_max_drawdown(df)

        # Max drawdown is 50% (from 120 to 60)
        assert abs(result - (-50.0)) < 0.1

    def test_max_drawdown_returns_negative(self):
        """Test that max drawdown is always negative or zero."""
        df = pd.DataFrame({
            'adj_close': [100, 120, 80, 110, 90]
        })

        result = compute_max_drawdown(df)

        assert result <= 0.0
