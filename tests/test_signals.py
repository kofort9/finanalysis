"""
Tests for signals analysis module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.analysis.signals import SignalAnalyzer


class TestSignalAnalyzer:
    """Test cases for SignalAnalyzer class."""
    
    def test_init_default_periods(self):
        """Test SignalAnalyzer initialization with default periods."""
        analyzer = SignalAnalyzer()
        assert analyzer.sma_short == 20
        assert analyzer.sma_long == 50
    
    def test_init_custom_periods(self):
        """Test SignalAnalyzer initialization with custom periods."""
        analyzer = SignalAnalyzer(sma_short=10, sma_long=30)
        assert analyzer.sma_short == 10
        assert analyzer.sma_long == 30
    
    def test_compute_signals_basic(self):
        """Test basic signal computation."""
        analyzer = SignalAnalyzer(sma_short=5, sma_long=10)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=20, freq='1h')
        prices = [100 + i for i in range(20)]  # Simple upward trend
        
        df = pd.DataFrame({
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'close': prices,
            'volume': [1000] * 20,
            'average': prices,
            'barCount': [10] * 20
        }, index=dates)
        
        result = analyzer.compute_signals(df)
        
        # Check that signal columns were added
        expected_columns = [
            'sma_5', 'sma_10', 'ema_5', 'ema_10',
            'sma_crossover', 'ema_crossover', 'rsi', 'rsi_signal',
            'volume_ma', 'volume_spike', 'momentum_5', 'momentum_signal',
            'bb_upper', 'bb_lower', 'bb_middle', 'macd', 'macd_signal',
            'combined_signal', 'signal_strength'
        ]
        for col in expected_columns:
            assert col in result.columns
    
    def test_compute_signals_empty_dataframe(self):
        """Test signal computation with empty DataFrame."""
        analyzer = SignalAnalyzer()
        df = pd.DataFrame()
        
        result = analyzer.compute_signals(df)
        assert result.empty
    
    def test_compute_moving_averages(self):
        """Test moving average calculations."""
        analyzer = SignalAnalyzer(sma_short=5, sma_long=10)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=20, freq='1h')
        prices = [100 + i for i in range(20)]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 20,
            'average': prices,
            'barCount': [10] * 20
        }, index=dates)
        
        result = analyzer._compute_moving_averages(df)
        
        # Check SMA calculations
        assert 'sma_5' in result.columns
        assert 'sma_10' in result.columns
        assert 'ema_5' in result.columns
        assert 'ema_10' in result.columns
        
        # Check that SMA values are correct
        sma_5 = result['sma_5'].dropna()
        assert len(sma_5) == 16  # 20 - 5 + 1
        assert sma_5.iloc[0] == pytest.approx(102.0, abs=1e-10)  # (100+101+102+103+104)/5
    
    def test_compute_ma_crossover_signals(self):
        """Test moving average crossover signals."""
        analyzer = SignalAnalyzer(sma_short=3, sma_long=5)
        
        # Create data with known crossover
        dates = pd.date_range('2024-01-01', periods=10, freq='1h')
        prices = [100, 101, 102, 103, 104, 103, 102, 101, 100, 99]  # Peak at 104
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 10,
            'average': prices,
            'barCount': [10] * 10
        }, index=dates)
        
        # Add moving averages first
        df = analyzer._compute_moving_averages(df)
        result = analyzer._compute_ma_crossover_signals(df)
        
        # Check crossover signals
        assert 'sma_crossover' in result.columns
        assert 'ema_crossover' in result.columns
        
        # Check price above/below signals
        assert 'price_above_sma_short' in result.columns
        assert 'price_above_sma_long' in result.columns
    
    def test_compute_rsi_signals(self):
        """Test RSI signal calculations."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=20, freq='1h')
        prices = [100 + i * 0.1 for i in range(20)]  # Small upward trend
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 0.1 for p in prices],
            'low': [p - 0.1 for p in prices],
            'volume': [1000] * 20,
            'average': prices,
            'barCount': [10] * 20
        }, index=dates)
        
        result = analyzer._compute_rsi_signals(df)
        
        # Check RSI columns
        assert 'rsi' in result.columns
        assert 'rsi_oversold' in result.columns
        assert 'rsi_overbought' in result.columns
        assert 'rsi_signal' in result.columns
        assert 'rsi_divergence' in result.columns
        
        # Check RSI values are in valid range
        rsi_values = result['rsi'].dropna()
        assert (rsi_values >= 0).all()
        assert (rsi_values <= 100).all()
    
    def test_compute_volume_signals(self):
        """Test volume signal calculations."""
        analyzer = SignalAnalyzer()
        
        # Create sample data with volume spikes
        dates = pd.date_range('2024-01-01', periods=30, freq='1h')
        prices = [100] * 30
        volumes = [1000] * 25 + [3000, 2500, 2000, 1500, 1000]  # Volume spike
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': volumes,
            'average': prices,
            'barCount': [10] * 30
        }, index=dates)
        
        result = analyzer._compute_volume_signals(df)
        
        # Check volume columns
        assert 'volume_ma' in result.columns
        assert 'volume_spike' in result.columns
        assert 'volume_trend' in result.columns
        assert 'volume_price_trend' in result.columns
        assert 'vpt_signal' in result.columns
        
        # Check volume spike detection
        assert result['volume_spike'].sum() > 0  # Should detect some spikes
    
    def test_compute_momentum_signals(self):
        """Test momentum signal calculations."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=25, freq='1h')
        prices = [100 + i * 0.5 for i in range(25)]  # Upward trend
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 25,
            'average': prices,
            'barCount': [10] * 25
        }, index=dates)
        
        result = analyzer._compute_momentum_signals(df)
        
        # Check momentum columns
        assert 'momentum_5' in result.columns
        assert 'momentum_10' in result.columns
        assert 'momentum_20' in result.columns
        assert 'momentum_signal' in result.columns
        assert 'roc_5' in result.columns
        assert 'roc_10' in result.columns
        assert 'momentum_oscillator' in result.columns
    
    def test_compute_bollinger_bands_signals(self):
        """Test Bollinger Bands signal calculations."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=30, freq='1h')
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(30) * 0.5)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices + 1,
            'low': prices - 1,
            'volume': [1000] * 30,
            'average': prices,
            'barCount': [10] * 30
        }, index=dates)
        
        result = analyzer._compute_bollinger_bands_signals(df)
        
        # Check Bollinger Bands columns
        assert 'bb_upper' in result.columns
        assert 'bb_lower' in result.columns
        assert 'bb_middle' in result.columns
        assert 'bb_width' in result.columns
        assert 'bb_squeeze' in result.columns
        assert 'bb_breakout_upper' in result.columns
        assert 'bb_breakout_lower' in result.columns
        assert 'bb_position' in result.columns
        
        # Check that upper > middle > lower
        bb_data = result[['bb_upper', 'bb_middle', 'bb_lower']].dropna()
        assert (bb_data['bb_upper'] > bb_data['bb_middle']).all()
        assert (bb_data['bb_middle'] > bb_data['bb_lower']).all()
    
    def test_compute_macd_signals(self):
        """Test MACD signal calculations."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=40, freq='1h')
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(40) * 0.5)
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': prices + 1,
            'low': prices - 1,
            'volume': [1000] * 40,
            'average': prices,
            'barCount': [10] * 40
        }, index=dates)
        
        result = analyzer._compute_macd_signals(df)
        
        # Check MACD columns
        assert 'macd' in result.columns
        assert 'macd_signal' in result.columns
        assert 'macd_histogram' in result.columns
        assert 'macd_crossover' in result.columns
        assert 'macd_zero_crossover' in result.columns
    
    def test_compute_combined_signal(self):
        """Test combined signal calculation."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=20, freq='1h')
        prices = [100 + i for i in range(20)]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 20,
            'average': prices,
            'barCount': [10] * 20
        }, index=dates)
        
        # Add some dummy signals
        df['sma_crossover'] = [1] * 10 + [-1] * 10
        df['rsi_signal'] = [1] * 5 + [0] * 10 + [-1] * 5
        df['volume_spike'] = [0] * 15 + [1] * 5
        df['momentum_signal'] = [1] * 8 + [0] * 4 + [-1] * 8
        
        result = analyzer._compute_combined_signal(df)
        
        # Check combined signal columns
        assert 'combined_signal' in result.columns
        assert 'signal_strength' in result.columns
        
        # Check that combined signal is in range [-1, 0, 1]
        unique_signals = result['combined_signal'].unique()
        assert all(signal in [-1, 0, 1] for signal in unique_signals if not pd.isna(signal))
    
    def test_calculate_rsi(self):
        """Test RSI calculation."""
        analyzer = SignalAnalyzer()
        
        # Create price series with known RSI pattern
        prices = pd.Series([100, 101, 102, 101, 100, 99, 98, 99, 100, 101] * 5)
        rsi = analyzer._calculate_rsi(prices, period=5)
        
        # Check RSI values are in valid range
        rsi_clean = rsi.dropna()
        assert (rsi_clean >= 0).all()
        assert (rsi_clean <= 100).all()
    
    def test_detect_rsi_divergence(self):
        """Test RSI divergence detection."""
        analyzer = SignalAnalyzer()
        
        # Create price and RSI series
        prices = pd.Series([100, 101, 102, 103, 102, 101, 100, 99, 98, 97])
        rsi = pd.Series([50, 55, 60, 65, 60, 55, 50, 45, 40, 35])
        
        divergence = analyzer._detect_rsi_divergence(prices, rsi, period=5)
        
        # Check divergence values are 0 or 1
        assert divergence.dtype == int
        assert (divergence == 0).all() or (divergence == 1).all() or ((divergence == 0) | (divergence == 1)).all()
    
    def test_get_signal_summary(self):
        """Test signal summary generation."""
        analyzer = SignalAnalyzer(sma_short=5, sma_long=10)
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=20, freq='1h')
        prices = [100 + i for i in range(20)]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 20,
            'average': prices,
            'barCount': [10] * 20
        }, index=dates)
        
        # Compute signals
        df = analyzer.compute_signals(df)
        summary = analyzer.get_signal_summary(df)
        
        # Check that summary contains expected keys (some may not be present depending on data)
        expected_keys = ['sma_crossover', 'rsi', 'bollinger', 'macd', 'overall']
        for key in expected_keys:
            assert key in summary
        
        # Check that summary is not empty
        assert len(summary) > 0
    
    def test_get_signal_summary_empty_dataframe(self):
        """Test signal summary with empty DataFrame."""
        analyzer = SignalAnalyzer()
        df = pd.DataFrame()
        
        summary = analyzer.get_signal_summary(df)
        assert summary == {}
    
    def test_get_signal_statistics(self):
        """Test signal statistics generation."""
        analyzer = SignalAnalyzer()
        
        # Create sample data
        dates = pd.date_range('2024-01-01', periods=30, freq='1h')
        prices = [100 + i for i in range(30)]
        
        df = pd.DataFrame({
            'close': prices,
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'volume': [1000] * 30,
            'average': prices,
            'barCount': [10] * 30
        }, index=dates)
        
        # Compute signals
        df = analyzer.compute_signals(df)
        stats = analyzer.get_signal_statistics(df)
        
        # Check that statistics contain expected keys
        assert 'signal_frequency' in stats
        assert 'total' in stats['signal_frequency']
        assert 'buy' in stats['signal_frequency']
        assert 'sell' in stats['signal_frequency']
        assert 'hold' in stats['signal_frequency']
    
    def test_integration_with_real_data_structure(self):
        """Test integration with real data structure."""
        analyzer = SignalAnalyzer(sma_short=10, sma_long=20)
        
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
        result = analyzer.compute_signals(df)
        summary = analyzer.get_signal_summary(result)
        stats = analyzer.get_signal_statistics(result)
        
        # Should have all expected columns
        expected_columns = ['sma_10', 'sma_20', 'rsi', 'macd', 'bb_upper', 'combined_signal']
        for col in expected_columns:
            assert col in result.columns
        
        # Check summary
        assert 'overall' in summary
        
        # Check statistics
        assert 'signal_frequency' in stats
