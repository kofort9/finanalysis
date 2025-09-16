"""
Portfolio Analysis Module
Computes portfolio values and performance metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import logging

# Set up logging
logger = logging.getLogger(__name__)


class PortfolioAnalyzer:
    """Handles portfolio value calculations and performance metrics."""
    
    def __init__(self, holdings: int = 100):
        """
        Initialize the portfolio analyzer.
        
        Args:
            holdings: Number of shares to hold
        """
        self.holdings = holdings
        logger.info(f"Initialized PortfolioAnalyzer with {holdings} shares")
    
    def compute_portfolio_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute portfolio values over time.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with added portfolio value columns
        """
        logger.info("Computing portfolio values...")
        df = df.copy()
        
        # Handle empty DataFrame
        if df.empty:
            logger.warning("Empty DataFrame provided, returning empty result")
            return df
        
        # Portfolio value (shares * price)
        df['portfolio_value'] = self.holdings * df['close']
        
        # Portfolio value change
        df['portfolio_value_change'] = df['portfolio_value'].diff()
        
        # Portfolio value change percentage
        df['portfolio_value_change_pct'] = df['portfolio_value'].pct_change()
        
        # Cumulative portfolio return
        df['portfolio_cumulative_return'] = (1 + df['portfolio_value_change_pct']).cumprod() - 1
        
        # Portfolio value relative to initial value
        if len(df) > 0:
            initial_value = df['portfolio_value'].iloc[0]
            df['portfolio_value_relative'] = df['portfolio_value'] / initial_value
        
        logger.info(f"Computed portfolio values for {len(df)} bars")
        return df
    
    def compute_portfolio_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute portfolio performance metrics.
        
        Args:
            df: DataFrame with portfolio data
            
        Returns:
            Dictionary with portfolio metrics
        """
        logger.info("Computing portfolio metrics...")
        
        if df.empty or 'portfolio_value' not in df.columns:
            logger.warning("No portfolio data available for metrics calculation")
            return {}
        
        initial_value = df['portfolio_value'].iloc[0]
        final_value = df['portfolio_value'].iloc[-1]
        
        metrics = {
            'initial_value': float(initial_value),
            'final_value': float(final_value),
            'total_return': float((final_value - initial_value) / initial_value) if initial_value > 0 else 0.0,
            'total_return_dollars': float(final_value - initial_value),
            'max_value': float(df['portfolio_value'].max()),
            'min_value': float(df['portfolio_value'].min()),
            'max_drawdown': self._calculate_portfolio_max_drawdown(df['portfolio_value']),
            'volatility': float(df['portfolio_value_change_pct'].std()) if not df['portfolio_value_change_pct'].isna().all() else 0.0
        }
        
        # Additional metrics
        if 'portfolio_cumulative_return' in df.columns:
            metrics['max_cumulative_return'] = float(df['portfolio_cumulative_return'].max())
            metrics['min_cumulative_return'] = float(df['portfolio_cumulative_return'].min())
        
        # Calculate Sharpe ratio for portfolio returns
        if 'portfolio_value_change_pct' in df.columns:
            returns = df['portfolio_value_change_pct'].dropna()
            if len(returns) > 0 and returns.std() > 0:
                metrics['sharpe_ratio'] = self._calculate_portfolio_sharpe_ratio(returns)
            else:
                metrics['sharpe_ratio'] = 0.0
        
        # Calculate win rate (percentage of positive return periods)
        if 'portfolio_value_change_pct' in df.columns:
            positive_returns = (df['portfolio_value_change_pct'] > 0).sum()
            total_periods = len(df['portfolio_value_change_pct'].dropna())
            metrics['win_rate'] = float(positive_returns / total_periods) if total_periods > 0 else 0.0
        
        logger.info("Portfolio metrics computed")
        return metrics
    
    def get_current_portfolio_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get current portfolio summary for console output.
        
        Args:
            df: DataFrame with portfolio data
            
        Returns:
            Dictionary with current portfolio summary
        """
        if df.empty or 'portfolio_value' not in df.columns:
            return {}
        
        latest = df.iloc[-1]
        
        summary = {
            'current_price': float(latest['close']),
            'current_value': float(latest['portfolio_value']),
            'holdings': self.holdings
        }
        
        # Add change information if available
        if 'pct_change' in df.columns and not pd.isna(latest['pct_change']):
            summary['day_change'] = float(latest['pct_change'] * 100)
        
        if 'price_change' in df.columns and not pd.isna(latest['price_change']):
            summary['day_change_dollars'] = float(latest['price_change'])
        
        if 'portfolio_value_change_pct' in df.columns and not pd.isna(latest['portfolio_value_change_pct']):
            summary['portfolio_day_change'] = float(latest['portfolio_value_change_pct'] * 100)
        
        if 'portfolio_value_change' in df.columns and not pd.isna(latest['portfolio_value_change']):
            summary['portfolio_day_change_dollars'] = float(latest['portfolio_value_change'])
        
        return summary
    
    def _calculate_portfolio_max_drawdown(self, portfolio_values: pd.Series) -> float:
        """Calculate maximum drawdown for portfolio values."""
        if portfolio_values.isna().all() or len(portfolio_values) == 0:
            return 0.0
        
        running_max = portfolio_values.expanding().max()
        drawdown = (portfolio_values - running_max) / running_max
        return float(drawdown.min())
    
    def _calculate_portfolio_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio for portfolio returns."""
        if returns.isna().all() or returns.std() == 0:
            return 0.0
        
        # Annualize the risk-free rate for hourly data
        hourly_rf = risk_free_rate / (252 * 24)
        excess_returns = returns.mean() - hourly_rf
        
        # Handle case where std is very small
        if returns.std() < 1e-10:
            return 0.0
            
        return float(excess_returns / returns.std() * np.sqrt(252 * 24))
    
    def compute_portfolio_risk_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute additional risk metrics for the portfolio.
        
        Args:
            df: DataFrame with portfolio data
            
        Returns:
            Dictionary with risk metrics
        """
        logger.info("Computing portfolio risk metrics...")
        
        if df.empty or 'portfolio_value_change_pct' not in df.columns:
            return {}
        
        returns = df['portfolio_value_change_pct'].dropna()
        if len(returns) == 0:
            return {}
        
        risk_metrics = {}
        
        # Value at Risk (VaR) - 95% confidence
        risk_metrics['var_95'] = float(np.percentile(returns, 5))
        
        # Conditional Value at Risk (CVaR) - Expected shortfall
        var_95 = risk_metrics['var_95']
        risk_metrics['cvar_95'] = float(returns[returns <= var_95].mean())
        
        # Maximum consecutive losses
        consecutive_losses = self._calculate_max_consecutive_losses(returns)
        risk_metrics['max_consecutive_losses'] = consecutive_losses
        
        # Downside deviation
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0:
            risk_metrics['downside_deviation'] = float(negative_returns.std())
        else:
            risk_metrics['downside_deviation'] = 0.0
        
        # Sortino ratio
        if risk_metrics['downside_deviation'] > 0:
            risk_metrics['sortino_ratio'] = float(returns.mean() / risk_metrics['downside_deviation'] * np.sqrt(252 * 24))
        else:
            risk_metrics['sortino_ratio'] = 0.0
        
        logger.info("Portfolio risk metrics computed")
        return risk_metrics
    
    def _calculate_max_consecutive_losses(self, returns: pd.Series) -> int:
        """Calculate maximum number of consecutive negative returns."""
        if len(returns) == 0:
            return 0
        
        max_consecutive = 0
        current_consecutive = 0
        
        for ret in returns:
            if ret < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def get_portfolio_performance_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get comprehensive portfolio performance summary.
        
        Args:
            df: DataFrame with portfolio data
            
        Returns:
            Dictionary with comprehensive performance summary
        """
        logger.info("Computing comprehensive portfolio performance summary...")
        
        summary = {}
        
        # Basic portfolio metrics
        portfolio_metrics = self.compute_portfolio_metrics(df)
        summary.update(portfolio_metrics)
        
        # Risk metrics
        risk_metrics = self.compute_portfolio_risk_metrics(df)
        summary['risk_metrics'] = risk_metrics
        
        # Current summary
        current_summary = self.get_current_portfolio_summary(df)
        summary['current'] = current_summary
        
        # Performance attribution
        if 'pct_change' in df.columns and 'portfolio_value_change_pct' in df.columns:
            price_returns = df['pct_change'].dropna()
            portfolio_returns = df['portfolio_value_change_pct'].dropna()
            
            if len(price_returns) > 0 and len(portfolio_returns) > 0:
                # Correlation between price changes and portfolio changes
                correlation = price_returns.corr(portfolio_returns)
                summary['price_portfolio_correlation'] = float(correlation) if not pd.isna(correlation) else 0.0
        
        logger.info("Comprehensive portfolio performance summary computed")
        return summary
