"""
Price Change Analysis Module
Computes price changes, returns, and volatility metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

# Set up logging
logger = logging.getLogger(__name__)


class PriceChangeAnalyzer:
    """Handles price change calculations and derived metrics."""
    
    def __init__(self):
        """Initialize the price change analyzer."""
        pass
    
    def compute_price_changes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute various price change metrics.
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            DataFrame with added price change columns
        """
        logger.info("Computing price changes...")
        df = df.copy()
        
        # Handle empty DataFrame
        if df.empty:
            logger.warning("Empty DataFrame provided, returning empty result")
            return df
        
        # Bar-to-bar percent change
        df['pct_change'] = df['close'].pct_change()
        
        # Cumulative return
        df['cumulative_return'] = (1 + df['pct_change']).cumprod() - 1
        
        # Price change in dollars
        df['price_change'] = df['close'].diff()
        
        # High-Low range
        df['hl_range'] = df['high'] - df['low']
        df['hl_range_pct'] = df['hl_range'] / df['close']
        
        # Open-Close range
        df['oc_range'] = abs(df['close'] - df['open'])
        df['oc_range_pct'] = df['oc_range'] / df['open']
        
        # Gap (overnight change)
        df['gap'] = df['open'] - df['close'].shift(1)
        df['gap_pct'] = df['gap'] / df['close'].shift(1)
        
        logger.info(f"Computed price changes for {len(df)} bars")
        return df
    
    def compute_moving_averages(self, df: pd.DataFrame, periods: List[int] = [20, 50]) -> pd.DataFrame:
        """
        Compute simple and exponential moving averages.
        
        Args:
            df: DataFrame with price data
            periods: List of periods for moving averages
            
        Returns:
            DataFrame with added moving average columns
        """
        logger.info(f"Computing moving averages for periods: {periods}")
        df = df.copy()
        
        for period in periods:
            # Simple Moving Average
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            
            # Exponential Moving Average
            df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
        
        logger.info("Moving averages computed")
        return df
    
    def compute_volatility(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Compute rolling volatility (standard deviation of returns).
        
        Args:
            df: DataFrame with price data
            window: Rolling window for volatility calculation
            
        Returns:
            DataFrame with added volatility columns
        """
        logger.info(f"Computing volatility with window: {window}")
        df = df.copy()
        
        # Rolling volatility (annualized for hourly data)
        df['volatility'] = df['pct_change'].rolling(window=window).std() * np.sqrt(252 * 24)
        
        # Rolling volatility (daily)
        df['volatility_daily'] = df['pct_change'].rolling(window=window).std() * np.sqrt(24)
        
        # Rolling volatility (simple)
        df['volatility_simple'] = df['pct_change'].rolling(window=window).std()
        
        logger.info("Volatility computed")
        return df
    
    def compute_returns(self, df: pd.DataFrame, periods: List[int] = [1, 5, 10, 20]) -> pd.DataFrame:
        """
        Compute returns over different periods.
        
        Args:
            df: DataFrame with price data
            periods: List of periods for return calculation
            
        Returns:
            DataFrame with added return columns
        """
        logger.info(f"Computing returns for periods: {periods}")
        df = df.copy()
        
        for period in periods:
            # Simple returns
            df[f'return_{period}'] = df['close'].pct_change(period)
            
            # Log returns
            df[f'log_return_{period}'] = np.log(df['close'] / df['close'].shift(period))
        
        logger.info("Returns computed")
        return df
    
    def get_summary_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics for price changes.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            Dictionary with summary statistics
        """
        logger.info("Computing summary statistics...")
        
        stats = {}
        
        if df.empty:
            return stats
        
        # Basic price statistics
        if 'close' in df.columns:
            stats['price'] = {
                'min': float(df['close'].min()),
                'max': float(df['close'].max()),
                'last': float(df['close'].iloc[-1]),
                'mean': float(df['close'].mean()),
                'std': float(df['close'].std())
            }
        
        # Return statistics
        if 'pct_change' in df.columns and not df['pct_change'].isna().all():
            returns = df['pct_change'].dropna()
            stats['returns'] = {
                'mean': float(returns.mean()),
                'std': float(returns.std()),
                'min': float(returns.min()),
                'max': float(returns.max()),
                'skewness': float(returns.skew()),
                'kurtosis': float(returns.kurtosis())
            }
        
        # Cumulative return
        if 'cumulative_return' in df.columns and not df['cumulative_return'].isna().all():
            stats['total_return'] = float(df['cumulative_return'].iloc[-1])
            stats['max_return'] = float(df['cumulative_return'].max())
            stats['min_return'] = float(df['cumulative_return'].min())
        
        # Volatility
        if 'volatility' in df.columns and not df['volatility'].isna().all():
            stats['volatility'] = float(df['volatility'].dropna().mean())
        
        # Drawdown analysis
        if 'cumulative_return' in df.columns and not df['cumulative_return'].isna().all():
            stats['max_drawdown'] = self._calculate_max_drawdown(df['cumulative_return'])
        
        # Sharpe ratio
        if 'pct_change' in df.columns and not df['pct_change'].isna().all():
            stats['sharpe_ratio'] = self._calculate_sharpe_ratio(df['pct_change'])
        
        logger.info("Summary statistics computed")
        return stats
    
    def _calculate_max_drawdown(self, cumulative_returns: pd.Series) -> float:
        """Calculate maximum drawdown."""
        if cumulative_returns.isna().all() or len(cumulative_returns) == 0:
            return 0.0
        
        running_max = cumulative_returns.expanding().max()
        drawdown = cumulative_returns - running_max
        return float(drawdown.min())
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio."""
        if returns.isna().all() or returns.std() == 0:
            return 0.0
        
        # Annualize the risk-free rate for hourly data
        hourly_rf = risk_free_rate / (252 * 24)
        excess_returns = returns.mean() - hourly_rf
        
        # Handle case where std is very small (near zero volatility)
        if returns.std() < 1e-10:
            return 0.0
            
        return float(excess_returns / returns.std() * np.sqrt(252 * 24))
    
    def compute_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute additional technical indicators.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with added technical indicator columns
        """
        logger.info("Computing technical indicators...")
        df = df.copy()
        
        # Bollinger Bands
        if 'close' in df.columns:
            sma_20 = df['close'].rolling(window=20).mean()
            std_20 = df['close'].rolling(window=20).std()
            df['bb_upper'] = sma_20 + (std_20 * 2)
            df['bb_lower'] = sma_20 - (std_20 * 2)
            df['bb_middle'] = sma_20
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # Price position within daily range
        if all(col in df.columns for col in ['high', 'low', 'close']):
            df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # True Range
        if all(col in df.columns for col in ['high', 'low', 'close']):
            high_low = df['high'] - df['low']
            high_close_prev = abs(df['high'] - df['close'].shift(1))
            low_close_prev = abs(df['low'] - df['close'].shift(1))
            df['true_range'] = np.maximum(high_low, np.maximum(high_close_prev, low_close_prev))
        
        logger.info("Technical indicators computed")
        return df
