"""
Tests for price change analysis module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.analysis.price_change import PriceChangeAnalyzer


class TestPriceChangeAnalyzer:
    """Test cases for PriceChangeAnalyzer class."""
    
    def test_init(self):
        """Test PriceChangeAnalyzer initialization."""
        analyzer = PriceChangeAnalyzer()
        assert analyzer is not None
    
    def test_compute_price_changes_basic(self):
        """Test basic price change calculations."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=5, freq='1H')
        df = pd.DataFrame({
            'open': [100.0, 101.0, 102.0, 101.5, 103.0],
            'high': [101.0, 102.0, 103.0, 102.5, 104.0],
            'low': [99.0, 100.0, 101.0, 100.5, 102.0],
            'close': [100.5, 101.5, 102.5, 102.0, 103.5],
            'volume': [1000, 1100, 1200, 1150, 1300],
            'average': [100.25, 101.25, 102.25, 101.75, 103.25],
            'barCount': [10, 11, 12, 11, 13]
        }, index=dates)
        
        result = analyzer.compute_price_changes(df)
        
        # Check that new columns were added
        expected_columns = ['pct_change', 'cumulative_return', 'price_change', 
                          'hl_range', 'hl_range_pct', 'oc_range', 'oc_range_pct', 'gap', 'gap_pct']
        for col in expected_columns:
            assert col in result.columns
        
        # Check pct_change calculation
        expected_pct_change = [np.nan, 0.01, 0.0099, -0.0049, 0.0147]
        np.testing.assert_array_almost_equal(result['pct_change'].values, expected_pct_change, decimal=4)
        
        # Check cumulative return (calculate expected value)
        expected_cumulative = (1 + 0.01) * (1 + 0.0099) * (1 - 0.0049) * (1 + 0.0147) - 1
        assert result['cumulative_return'].iloc[-1] == pytest.approx(expected_cumulative, abs=1e-4)
    
    def test_compute_price_changes_empty_dataframe(self):
        """Test price change calculations with empty DataFrame."""
        analyzer = PriceChangeAnalyzer()
        df = pd.DataFrame()
        
        result = analyzer.compute_price_changes(df)
        assert result.empty
    
    def test_compute_moving_averages(self):
        """Test moving average calculations."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=100, freq='1H')
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100) * 0.1)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.randint(1000, 2000, 100),
            'average': prices,
            'barCount': np.random.randint(5, 15, 100)
        }, index=dates)
        
        result = analyzer.compute_moving_averages(df, periods=[5, 10, 20])
        
        # Check that SMA columns were added
        for period in [5, 10, 20]:
            assert f'sma_{period}' in result.columns
            assert f'ema_{period}' in result.columns
        
        # Check that SMA values are correct
        sma_5 = result['sma_5'].dropna()
        assert len(sma_5) == 96  # 100 - 5 + 1
        assert sma_5.iloc[0] == pytest.approx(prices[:5].mean(), abs=1e-10)
    
    def test_compute_volatility(self):
        """Test volatility calculations."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data with known volatility
        dates = pd.date_range('2024-01-01', periods=50, freq='1H')
        np.random.seed(42)
        returns = np.random.normal(0, 0.01, 50)  # 1% volatility
        prices = 100 * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.randint(1000, 2000, 50),
            'average': prices,
            'barCount': np.random.randint(5, 15, 50)
        }, index=dates)
        
        # First compute price changes
        df = analyzer.compute_price_changes(df)
        result = analyzer.compute_volatility(df, window=20)
        
        # Check that volatility columns were added
        assert 'volatility' in result.columns
        assert 'volatility_daily' in result.columns
        assert 'volatility_simple' in result.columns
        
        # Check that volatility values are reasonable
        vol_simple = result['volatility_simple'].dropna()
        assert len(vol_simple) == 30  # 50 - 20
        assert vol_simple.mean() == pytest.approx(0.01, abs=0.005)  # Should be close to 1%
    
    def test_compute_returns(self):
        """Test return calculations for different periods."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=30, freq='1H')
        prices = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p * 1.01 for p in prices],
            'low': [p * 0.99 for p in prices],
            'volume': [1000] * 30,
            'average': prices,
            'barCount': [10] * 30
        }, index=dates)
        
        result = analyzer.compute_returns(df, periods=[1, 5, 10])
        
        # Check that return columns were added
        for period in [1, 5, 10]:
            assert f'return_{period}' in result.columns
            assert f'log_return_{period}' in result.columns
        
        # Check 5-period return calculation
        return_5 = result['return_5'].dropna()
        assert return_5.iloc[0] == pytest.approx(0.05, abs=1e-10)  # (105-100)/100 = 0.05
    
    def test_get_summary_stats(self):
        """Test summary statistics calculation."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=100, freq='1H')
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 100)  # 0.1% mean return, 2% volatility
        prices = 100 * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.randint(1000, 2000, 100),
            'average': prices,
            'barCount': np.random.randint(5, 15, 100)
        }, index=dates)
        
        # Compute price changes first
        df = analyzer.compute_price_changes(df)
        stats = analyzer.get_summary_stats(df)
        
        # Check that stats contain expected keys
        expected_keys = ['price', 'returns', 'total_return', 'max_drawdown', 'sharpe_ratio']
        for key in expected_keys:
            assert key in stats
        
        # Check price stats
        assert 'min' in stats['price']
        assert 'max' in stats['price']
        assert 'last' in stats['price']
        assert 'mean' in stats['price']
        
        # Check returns stats
        assert 'mean' in stats['returns']
        assert 'std' in stats['returns']
        assert 'min' in stats['returns']
        assert 'max' in stats['returns']
    
    def test_get_summary_stats_empty_dataframe(self):
        """Test summary statistics with empty DataFrame."""
        analyzer = PriceChangeAnalyzer()
        df = pd.DataFrame()
        
        stats = analyzer.get_summary_stats(df)
        assert stats == {}
    
    def test_compute_technical_indicators(self):
        """Test technical indicators calculation."""
        analyzer = PriceChangeAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=50, freq='1H')
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': np.random.randint(1000, 2000, 50),
            'average': prices,
            'barCount': np.random.randint(5, 15, 50)
        }, index=dates)
        
        result = analyzer.compute_technical_indicators(df)
        
        # Check that technical indicator columns were added
        expected_columns = ['bb_upper', 'bb_lower', 'bb_middle', 'bb_width', 
                          'price_position', 'true_range']
        for col in expected_columns:
            assert col in result.columns
        
        # Check Bollinger Bands calculation
        bb_width = result['bb_width'].dropna()
        assert len(bb_width) == 31  # 50 - 20 + 1
        assert (bb_width > 0).all()  # Width should be positive
    
    def test_calculate_max_drawdown(self):
        """Test maximum drawdown calculation."""
        analyzer = PriceChangeAnalyzer()
        
        # Create cumulative returns with known drawdown
        cumulative_returns = pd.Series([0.0, 0.1, 0.05, 0.15, 0.08, 0.20, 0.12])
        max_dd = analyzer._calculate_max_drawdown(cumulative_returns)
        
        # Maximum drawdown should be -0.08 (from 0.15 to 0.08)
        assert max_dd == pytest.approx(-0.08, abs=1e-10)
    
    def test_calculate_max_drawdown_empty_series(self):
        """Test maximum drawdown with empty series."""
        analyzer = PriceChangeAnalyzer()
        
        empty_series = pd.Series([], dtype=float)
        max_dd = analyzer._calculate_max_drawdown(empty_series)
        assert max_dd == 0.0
    
    def test_calculate_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        analyzer = PriceChangeAnalyzer()
        
        # Create returns with known characteristics
        returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.01, 0.02, -0.01, 0.01, 0.02])
        sharpe = analyzer._calculate_sharpe_ratio(returns)
        
        # Should be positive for positive mean returns
        assert sharpe > 0
    
    def test_calculate_sharpe_ratio_zero_volatility(self):
        """Test Sharpe ratio with zero volatility."""
        analyzer = PriceChangeAnalyzer()
        
        # All returns are the same (zero volatility)
        returns = pd.Series([0.01] * 10)
        sharpe = analyzer._calculate_sharpe_ratio(returns)
        assert sharpe == 0.0
    
    def test_integration_with_real_data_structure(self):
        """Test integration with real data structure."""
        analyzer = PriceChangeAnalyzer()
        
        # Create data that mimics the real SPY structure
        dates = pd.date_range('2024-01-01 08:00:00', periods=100, freq='1min')
        base_price = 450.0
        prices = []
        
        for i in range(100):
            change = np.random.normal(0, 0.001)
            base_price *= (1 + change)
            prices.append(base_price)
        
        df = pd.DataFrame({
            'open': prices,
            'high': [p * (1 + abs(np.random.normal(0, 0.0005))) for p in prices],
            'low': [p * (1 - abs(np.random.normal(0, 0.0005))) for p in prices],
            'close': prices,
            'volume': np.random.randint(100, 2000, 100),
            'average': prices,
            'barCount': np.random.randint(1, 20, 100)
        }, index=dates)
        
        # Ensure OHLC consistency
        for i in range(len(df)):
            df.iloc[i, df.columns.get_loc('high')] = max(df.iloc[i]['open'], df.iloc[i]['high'], df.iloc[i]['close'])
            df.iloc[i, df.columns.get_loc('low')] = min(df.iloc[i]['open'], df.iloc[i]['low'], df.iloc[i]['close'])
        
        # Test all methods
        result = analyzer.compute_price_changes(df)
        result = analyzer.compute_moving_averages(result, periods=[20, 50])
        result = analyzer.compute_volatility(result, window=20)
        result = analyzer.compute_returns(result, periods=[1, 5, 10])
        result = analyzer.compute_technical_indicators(result)
        
        # Should have all expected columns
        expected_columns = ['pct_change', 'cumulative_return', 'sma_20', 'sma_50', 
                          'volatility', 'return_1', 'bb_upper', 'price_position']
        for col in expected_columns:
            assert col in result.columns
        
        # Test summary stats
        stats = analyzer.get_summary_stats(result)
        assert 'total_return' in stats
        assert 'volatility' in stats
        assert 'sharpe_ratio' in stats
