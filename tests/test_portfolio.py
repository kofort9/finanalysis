"""
Tests for portfolio analysis module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.analysis.portfolio import PortfolioAnalyzer


class TestPortfolioAnalyzer:
    """Test cases for PortfolioAnalyzer class."""
    
    def test_init_default_holdings(self):
        """Test PortfolioAnalyzer initialization with default holdings."""
        analyzer = PortfolioAnalyzer()
        assert analyzer.holdings == 100
    
    def test_init_custom_holdings(self):
        """Test PortfolioAnalyzer initialization with custom holdings."""
        analyzer = PortfolioAnalyzer(holdings=200)
        assert analyzer.holdings == 200
    
    def test_compute_portfolio_values_basic(self):
        """Test basic portfolio value calculations."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=5, freq='1h')
        df = pd.DataFrame({
            'open': [100.0, 101.0, 102.0, 101.5, 103.0],
            'high': [101.0, 102.0, 103.0, 102.5, 104.0],
            'low': [99.0, 100.0, 101.0, 100.5, 102.0],
            'close': [100.0, 101.0, 102.0, 101.5, 103.0],
            'volume': [1000, 1100, 1200, 1150, 1300],
            'average': [100.0, 101.0, 102.0, 101.5, 103.0],
            'barCount': [10, 11, 12, 11, 13]
        }, index=dates)
        
        result = analyzer.compute_portfolio_values(df)
        
        # Check that new columns were added
        expected_columns = ['portfolio_value', 'portfolio_value_change', 
                          'portfolio_value_change_pct', 'portfolio_cumulative_return', 'portfolio_value_relative']
        for col in expected_columns:
            assert col in result.columns
        
        # Check portfolio value calculation
        expected_values = [10000.0, 10100.0, 10200.0, 10150.0, 10300.0]  # 100 shares * close price
        np.testing.assert_array_almost_equal(result['portfolio_value'].values, expected_values, decimal=2)
        
        # Check portfolio value change
        expected_changes = [np.nan, 100.0, 100.0, -50.0, 150.0]
        np.testing.assert_array_almost_equal(result['portfolio_value_change'].values, expected_changes, decimal=2)
        
        # Check portfolio value relative to initial
        expected_relative = [1.0, 1.01, 1.02, 1.015, 1.03]
        np.testing.assert_array_almost_equal(result['portfolio_value_relative'].values, expected_relative, decimal=3)
    
    def test_compute_portfolio_values_empty_dataframe(self):
        """Test portfolio value calculations with empty DataFrame."""
        analyzer = PortfolioAnalyzer(holdings=100)
        df = pd.DataFrame()
        
        result = analyzer.compute_portfolio_values(df)
        assert result.empty
    
    def test_compute_portfolio_values_different_holdings(self):
        """Test portfolio value calculations with different holdings."""
        analyzer = PortfolioAnalyzer(holdings=50)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=3, freq='1h')
        df = pd.DataFrame({
            'close': [100.0, 101.0, 102.0],
            'open': [100.0, 101.0, 102.0],
            'high': [101.0, 102.0, 103.0],
            'low': [99.0, 100.0, 101.0],
            'volume': [1000, 1100, 1200],
            'average': [100.0, 101.0, 102.0],
            'barCount': [10, 11, 12]
        }, index=dates)
        
        result = analyzer.compute_portfolio_values(df)
        
        # Check portfolio value calculation with 50 shares
        expected_values = [5000.0, 5050.0, 5100.0]  # 50 shares * close price
        np.testing.assert_array_almost_equal(result['portfolio_value'].values, expected_values, decimal=2)
    
    def test_compute_portfolio_metrics(self):
        """Test portfolio metrics calculation."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=10, freq='1h')
        prices = [100, 101, 102, 101, 100, 99, 98, 99, 100, 101]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 10,
            'average': prices,
            'barCount': [10] * 10
        }, index=dates)
        
        # Compute portfolio values first
        df = analyzer.compute_portfolio_values(df)
        metrics = analyzer.compute_portfolio_metrics(df)
        
        # Check basic metrics
        assert 'initial_value' in metrics
        assert 'final_value' in metrics
        assert 'total_return' in metrics
        assert 'total_return_dollars' in metrics
        assert 'max_value' in metrics
        assert 'min_value' in metrics
        assert 'max_drawdown' in metrics
        assert 'volatility' in metrics
        
        # Check specific values
        assert metrics['initial_value'] == 10000.0  # 100 shares * 100
        assert metrics['final_value'] == 10100.0    # 100 shares * 101
        assert metrics['total_return'] == 0.01      # 1% return
        assert metrics['total_return_dollars'] == 100.0  # $100 gain
        assert metrics['max_value'] == 10200.0      # 100 shares * 102
        assert metrics['min_value'] == 9800.0       # 100 shares * 98
    
    def test_compute_portfolio_metrics_empty_dataframe(self):
        """Test portfolio metrics with empty DataFrame."""
        analyzer = PortfolioAnalyzer(holdings=100)
        df = pd.DataFrame()
        
        metrics = analyzer.compute_portfolio_metrics(df)
        assert metrics == {}
    
    def test_get_current_portfolio_summary(self):
        """Test current portfolio summary generation."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=3, freq='1h')
        df = pd.DataFrame({
            'close': [100.0, 101.0, 102.0],
            'open': [100.0, 101.0, 102.0],
            'high': [101.0, 102.0, 103.0],
            'low': [99.0, 100.0, 101.0],
            'volume': [1000, 1100, 1200],
            'average': [100.0, 101.0, 102.0],
            'barCount': [10, 11, 12]
        }, index=dates)
        
        # Add price change data
        df['pct_change'] = [np.nan, 0.01, 0.0099]
        df['price_change'] = [np.nan, 1.0, 1.0]
        
        # Compute portfolio values
        df = analyzer.compute_portfolio_values(df)
        summary = analyzer.get_current_portfolio_summary(df)
        
        # Check summary content
        assert 'current_price' in summary
        assert 'current_value' in summary
        assert 'holdings' in summary
        assert 'day_change' in summary
        assert 'day_change_dollars' in summary
        
        # Check specific values
        assert summary['current_price'] == 102.0
        assert summary['current_value'] == 10200.0  # 100 shares * 102
        assert summary['holdings'] == 100
        assert summary['day_change'] == pytest.approx(0.99, abs=0.01)  # 0.0099 * 100
    
    def test_get_current_portfolio_summary_empty_dataframe(self):
        """Test current portfolio summary with empty DataFrame."""
        analyzer = PortfolioAnalyzer(holdings=100)
        df = pd.DataFrame()
        
        summary = analyzer.get_current_portfolio_summary(df)
        assert summary == {}
    
    def test_calculate_portfolio_max_drawdown(self):
        """Test maximum drawdown calculation."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create portfolio values with known drawdown
        portfolio_values = pd.Series([10000, 10100, 10200, 10100, 9800, 9900, 10000])
        max_dd = analyzer._calculate_portfolio_max_drawdown(portfolio_values)
        
        # Maximum drawdown should be from 10200 to 9800 = -0.0392
        expected_dd = (9800 - 10200) / 10200
        assert max_dd == pytest.approx(expected_dd, abs=1e-4)
    
    def test_calculate_portfolio_max_drawdown_empty_series(self):
        """Test maximum drawdown with empty series."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        empty_series = pd.Series([], dtype=float)
        max_dd = analyzer._calculate_portfolio_max_drawdown(empty_series)
        assert max_dd == 0.0
    
    def test_calculate_portfolio_sharpe_ratio(self):
        """Test Sharpe ratio calculation for portfolio returns."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create returns with known characteristics
        returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.01, 0.02, -0.01, 0.01, 0.02])
        sharpe = analyzer._calculate_portfolio_sharpe_ratio(returns)
        
        # Should be positive for positive mean returns
        assert sharpe > 0
    
    def test_calculate_portfolio_sharpe_ratio_zero_volatility(self):
        """Test Sharpe ratio with zero volatility."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # All returns are the same (zero volatility)
        returns = pd.Series([0.01] * 10)
        sharpe = analyzer._calculate_portfolio_sharpe_ratio(returns)
        assert sharpe == 0.0
    
    def test_compute_portfolio_risk_metrics(self):
        """Test portfolio risk metrics calculation."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create sample data with portfolio returns
        dates = pd.date_range('2024-01-01', periods=100, freq='1h')
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 100)  # 0.1% mean, 2% volatility
        
        df = pd.DataFrame({
            'close': 100 * np.cumprod(1 + returns),
            'open': 100 * np.cumprod(1 + returns),
            'high': 100 * np.cumprod(1 + returns) * 1.01,
            'low': 100 * np.cumprod(1 + returns) * 0.99,
            'volume': [1000] * 100,
            'average': 100 * np.cumprod(1 + returns),
            'barCount': [10] * 100
        }, index=dates)
        
        # Compute portfolio values
        df = analyzer.compute_portfolio_values(df)
        risk_metrics = analyzer.compute_portfolio_risk_metrics(df)
        
        # Check that risk metrics were calculated
        assert 'var_95' in risk_metrics
        assert 'cvar_95' in risk_metrics
        assert 'max_consecutive_losses' in risk_metrics
        assert 'downside_deviation' in risk_metrics
        assert 'sortino_ratio' in risk_metrics
        
        # Check that VaR is negative (5th percentile of returns)
        assert risk_metrics['var_95'] < 0
        
        # Check that CVaR is more negative than VaR
        assert risk_metrics['cvar_95'] <= risk_metrics['var_95']
    
    def test_calculate_max_consecutive_losses(self):
        """Test maximum consecutive losses calculation."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create returns with known consecutive losses
        returns = pd.Series([0.01, -0.01, -0.02, -0.01, 0.02, -0.01, -0.01, 0.01])
        max_consecutive = analyzer._calculate_max_consecutive_losses(returns)
        
        # Should be 3 (positions 1, 2, 3 are consecutive losses)
        assert max_consecutive == 3
    
    def test_calculate_max_consecutive_losses_no_losses(self):
        """Test maximum consecutive losses with no losses."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # All positive returns
        returns = pd.Series([0.01, 0.02, 0.01, 0.02, 0.01])
        max_consecutive = analyzer._calculate_max_consecutive_losses(returns)
        
        assert max_consecutive == 0
    
    def test_get_portfolio_performance_summary(self):
        """Test comprehensive portfolio performance summary."""
        analyzer = PortfolioAnalyzer(holdings=100)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=50, freq='1h')
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 50)
        prices = 100 * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'volume': [1000] * 50,
            'average': prices,
            'barCount': [10] * 50
        }, index=dates)
        
        # Add price change data
        df['pct_change'] = df['close'].pct_change()
        
        # Compute portfolio values
        df = analyzer.compute_portfolio_values(df)
        summary = analyzer.get_portfolio_performance_summary(df)
        
        # Check that all sections are present
        assert 'initial_value' in summary
        assert 'final_value' in summary
        assert 'total_return' in summary
        assert 'risk_metrics' in summary
        assert 'current' in summary
        
        # Check risk metrics section
        assert 'var_95' in summary['risk_metrics']
        assert 'cvar_95' in summary['risk_metrics']
        assert 'max_consecutive_losses' in summary['risk_metrics']
        
        # Check current section
        assert 'current_price' in summary['current']
        assert 'current_value' in summary['current']
        assert 'holdings' in summary['current']
    
    def test_integration_with_real_data_structure(self):
        """Test integration with real data structure."""
        analyzer = PortfolioAnalyzer(holdings=150)
        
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
        
        # Add price change data
        df['pct_change'] = df['close'].pct_change()
        
        # Test all methods
        result = analyzer.compute_portfolio_values(df)
        metrics = analyzer.compute_portfolio_metrics(result)
        current_summary = analyzer.get_current_portfolio_summary(result)
        risk_metrics = analyzer.compute_portfolio_risk_metrics(result)
        performance_summary = analyzer.get_portfolio_performance_summary(result)
        
        # Should have all expected columns
        expected_columns = ['portfolio_value', 'portfolio_value_change', 
                          'portfolio_value_change_pct', 'portfolio_cumulative_return']
        for col in expected_columns:
            assert col in result.columns
        
        # Check metrics
        assert 'total_return' in metrics
        assert 'max_drawdown' in metrics
        assert 'volatility' in metrics
        
        # Check current summary
        assert 'current_price' in current_summary
        assert 'current_value' in current_summary
        assert current_summary['holdings'] == 150
        
        # Check risk metrics
        assert 'var_95' in risk_metrics
        assert 'sortino_ratio' in risk_metrics
        
        # Check performance summary
        assert 'risk_metrics' in performance_summary
        assert 'current' in performance_summary
