"""
Signal Analysis Module
Computes technical analysis signals and indicators.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

# Set up logging
logger = logging.getLogger(__name__)


class SignalAnalyzer:
    """Handles technical analysis signals and indicators."""
    
    def __init__(self, sma_short: int = 20, sma_long: int = 50):
        """
        Initialize the signal analyzer.
        
        Args:
            sma_short: Short-term SMA period
            sma_long: Long-term SMA period
        """
        self.sma_short = sma_short
        self.sma_long = sma_long
        logger.info(f"Initialized SignalAnalyzer with SMA periods: {sma_short}, {sma_long}")
    
    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all technical analysis signals.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with added signal columns
        """
        logger.info("Computing technical analysis signals...")
        df = df.copy()
        
        # Handle empty DataFrame
        if df.empty:
            logger.warning("Empty DataFrame provided, returning empty result")
            return df
        
        # Moving averages
        df = self._compute_moving_averages(df)
        
        # Moving average crossover signals
        df = self._compute_ma_crossover_signals(df)
        
        # RSI signals
        df = self._compute_rsi_signals(df)
        
        # Volume signals
        df = self._compute_volume_signals(df)
        
        # Price momentum signals
        df = self._compute_momentum_signals(df)
        
        # Bollinger Bands signals
        df = self._compute_bollinger_bands_signals(df)
        
        # MACD signals
        df = self._compute_macd_signals(df)
        
        # Combined signal
        df = self._compute_combined_signal(df)
        
        logger.info(f"Computed signals for {len(df)} bars")
        return df
    
    def _compute_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute moving averages."""
        logger.debug("Computing moving averages...")
        
        # Simple Moving Averages
        df[f'sma_{self.sma_short}'] = df['close'].rolling(window=self.sma_short).mean()
        df[f'sma_{self.sma_long}'] = df['close'].rolling(window=self.sma_long).mean()
        
        # Exponential Moving Averages
        df[f'ema_{self.sma_short}'] = df['close'].ewm(span=self.sma_short).mean()
        df[f'ema_{self.sma_long}'] = df['close'].ewm(span=self.sma_long).mean()
        
        # Additional common periods
        for period in [5, 10, 200]:
            if period not in [self.sma_short, self.sma_long]:
                df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
                df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
        
        return df
    
    def _compute_ma_crossover_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute moving average crossover signals."""
        logger.debug("Computing MA crossover signals...")
        
        # SMA crossover
        df['sma_crossover'] = 0
        df.loc[df[f'sma_{self.sma_short}'] > df[f'sma_{self.sma_long}'], 'sma_crossover'] = 1
        df.loc[df[f'sma_{self.sma_short}'] < df[f'sma_{self.sma_long}'], 'sma_crossover'] = -1
        
        # EMA crossover
        df['ema_crossover'] = 0
        df.loc[df[f'ema_{self.sma_short}'] > df[f'ema_{self.sma_long}'], 'ema_crossover'] = 1
        df.loc[df[f'ema_{self.sma_short}'] < df[f'ema_{self.sma_long}'], 'ema_crossover'] = -1
        
        # Price above/below moving averages
        df['price_above_sma_short'] = (df['close'] > df[f'sma_{self.sma_short}']).astype(int)
        df['price_above_sma_long'] = (df['close'] > df[f'sma_{self.sma_long}']).astype(int)
        df['price_above_ema_short'] = (df['close'] > df[f'ema_{self.sma_short}']).astype(int)
        df['price_above_ema_long'] = (df['close'] > df[f'ema_{self.sma_long}']).astype(int)
        
        return df
    
    def _compute_rsi_signals(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute RSI signals."""
        logger.debug(f"Computing RSI signals with period {period}...")
        
        df['rsi'] = self._calculate_rsi(df['close'], period)
        
        # RSI signals
        df['rsi_oversold'] = (df['rsi'] < 30).astype(int)
        df['rsi_overbought'] = (df['rsi'] > 70).astype(int)
        df['rsi_signal'] = 0
        df.loc[df['rsi'] < 30, 'rsi_signal'] = 1  # Buy signal
        df.loc[df['rsi'] > 70, 'rsi_signal'] = -1  # Sell signal
        
        # RSI divergence (simplified)
        df['rsi_divergence'] = self._detect_rsi_divergence(df['close'], df['rsi'])
        
        return df
    
    def _compute_volume_signals(self, df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """Compute volume-based signals."""
        logger.debug(f"Computing volume signals with period {period}...")
        
        # Volume moving average
        df['volume_ma'] = df['volume'].rolling(window=period).mean()
        
        # Volume spike signal
        df['volume_spike'] = (df['volume'] > df['volume_ma'] * 1.5).astype(int)
        
        # Volume trend
        df['volume_trend'] = df['volume'].rolling(window=period).apply(
            lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1, raw=False
        )
        
        # Volume-price trend
        df['volume_price_trend'] = df['volume'] * df['close'].pct_change()
        df['vpt_ma'] = df['volume_price_trend'].rolling(window=period).mean()
        df['vpt_signal'] = (df['volume_price_trend'] > df['vpt_ma']).astype(int)
        
        return df
    
    def _compute_momentum_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum signals."""
        logger.debug("Computing momentum signals...")
        
        # Price momentum (5-period)
        df['momentum_5'] = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)
        df['momentum_20'] = df['close'].pct_change(20)
        
        # Momentum signals
        df['momentum_signal'] = 0
        df.loc[df['momentum_5'] > 0.02, 'momentum_signal'] = 1  # Strong positive momentum
        df.loc[df['momentum_5'] < -0.02, 'momentum_signal'] = -1  # Strong negative momentum
        
        # Rate of Change (ROC)
        df['roc_5'] = df['close'].pct_change(5) * 100
        df['roc_10'] = df['close'].pct_change(10) * 100
        
        # Momentum oscillator
        df['momentum_oscillator'] = df['close'] - df['close'].shift(10)
        
        return df
    
    def _compute_bollinger_bands_signals(self, df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
        """Compute Bollinger Bands signals."""
        logger.debug(f"Computing Bollinger Bands signals with period {period}...")
        
        # Bollinger Bands
        sma = df['close'].rolling(window=period).mean()
        std = df['close'].rolling(window=period).std()
        
        df['bb_upper'] = sma + (std * std_dev)
        df['bb_lower'] = sma - (std * std_dev)
        df['bb_middle'] = sma
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # Bollinger Bands signals
        df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(window=20).mean()).astype(int)
        df['bb_breakout_upper'] = (df['close'] > df['bb_upper']).astype(int)
        df['bb_breakout_lower'] = (df['close'] < df['bb_lower']).astype(int)
        
        # Price position within bands
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def _compute_macd_signals(self, df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Compute MACD signals."""
        logger.debug(f"Computing MACD signals with periods {fast}, {slow}, {signal}...")
        
        # MACD calculation
        ema_fast = df['close'].ewm(span=fast).mean()
        ema_slow = df['close'].ewm(span=slow).mean()
        
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=signal).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # MACD signals
        df['macd_crossover'] = 0
        df.loc[df['macd'] > df['macd_signal'], 'macd_crossover'] = 1
        df.loc[df['macd'] < df['macd_signal'], 'macd_crossover'] = -1
        
        # MACD zero line crossover
        df['macd_zero_crossover'] = 0
        df.loc[df['macd'] > 0, 'macd_zero_crossover'] = 1
        df.loc[df['macd'] < 0, 'macd_zero_crossover'] = -1
        
        return df
    
    def _compute_combined_signal(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute combined signal from all indicators."""
        logger.debug("Computing combined signal...")
        
        signal_columns = [
            'sma_crossover', 'ema_crossover', 'rsi_signal', 
            'volume_spike', 'momentum_signal', 'bb_breakout_upper', 'bb_breakout_lower',
            'macd_crossover'
        ]
        
        # Sum all signals (weighted equally for now)
        df['combined_signal'] = 0
        for col in signal_columns:
            if col in df.columns:
                df['combined_signal'] += df[col].fillna(0)
        
        # Normalize to -1, 0, 1
        df['combined_signal'] = df['combined_signal'].apply(
            lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
        )
        
        # Signal strength (absolute value of combined signal)
        df['signal_strength'] = abs(df['combined_signal'])
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _detect_rsi_divergence(self, prices: pd.Series, rsi: pd.Series, period: int = 20) -> pd.Series:
        """Detect RSI divergence (simplified version)."""
        # This is a simplified divergence detection
        # In practice, you'd want more sophisticated logic
        price_trend = prices.rolling(window=period).apply(
            lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1, raw=False
        )
        rsi_trend = rsi.rolling(window=period).apply(
            lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1, raw=False
        )
        
        # Divergence when price and RSI trends are opposite
        divergence = (price_trend != rsi_trend).astype(int)
        return divergence
    
    def get_signal_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary of current signals.
        
        Args:
            df: DataFrame with signal data
            
        Returns:
            Dictionary with signal summary
        """
        if df.empty:
            return {}
        
        latest = df.iloc[-1]
        summary = {}
        
        # Moving average signals
        if f'sma_{self.sma_short}' in df.columns and f'sma_{self.sma_long}' in df.columns:
            sma_short = latest[f'sma_{self.sma_short}']
            sma_long = latest[f'sma_{self.sma_long}']
            if not pd.isna(sma_short) and not pd.isna(sma_long):
                summary['sma_crossover'] = f"SMA_{self.sma_short} ({sma_short:.2f}) {'>' if sma_short > sma_long else '<'} SMA_{self.sma_long} ({sma_long:.2f})"
        
        # RSI signal
        if 'rsi' in df.columns and not pd.isna(latest['rsi']):
            rsi = latest['rsi']
            if rsi < 30:
                summary['rsi'] = f"RSI ({rsi:.1f}) - Oversold"
            elif rsi > 70:
                summary['rsi'] = f"RSI ({rsi:.1f}) - Overbought"
            else:
                summary['rsi'] = f"RSI ({rsi:.1f}) - Neutral"
        
        # Volume signal
        if 'volume_spike' in df.columns and latest['volume_spike']:
            summary['volume'] = "High Volume Spike"
        
        # Bollinger Bands signal
        if 'bb_position' in df.columns and not pd.isna(latest['bb_position']):
            bb_pos = latest['bb_position']
            if bb_pos > 0.8:
                summary['bollinger'] = f"Near Upper Band ({bb_pos:.2f})"
            elif bb_pos < 0.2:
                summary['bollinger'] = f"Near Lower Band ({bb_pos:.2f})"
            else:
                summary['bollinger'] = f"Middle Range ({bb_pos:.2f})"
        
        # MACD signal
        if 'macd' in df.columns and 'macd_signal' in df.columns:
            macd = latest['macd']
            macd_signal = latest['macd_signal']
            if not pd.isna(macd) and not pd.isna(macd_signal):
                if macd > macd_signal:
                    summary['macd'] = f"MACD Bullish ({macd:.3f} > {macd_signal:.3f})"
                else:
                    summary['macd'] = f"MACD Bearish ({macd:.3f} < {macd_signal:.3f})"
        
        # Combined signal
        if 'combined_signal' in df.columns and not pd.isna(latest['combined_signal']):
            signal_value = latest['combined_signal']
            if signal_value == 1:
                summary['overall'] = "BUY Signal"
            elif signal_value == -1:
                summary['overall'] = "SELL Signal"
            else:
                summary['overall'] = "HOLD Signal"
        
        return summary
    
    def get_signal_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get statistics about signals over time.
        
        Args:
            df: DataFrame with signal data
            
        Returns:
            Dictionary with signal statistics
        """
        if df.empty:
            return {}
        
        stats = {}
        
        # Count signal occurrences
        signal_columns = [col for col in df.columns if 'signal' in col.lower() or 'crossover' in col.lower()]
        for col in signal_columns:
            if col in df.columns:
                signal_counts = df[col].value_counts().to_dict()
                stats[col] = {str(k): int(v) for k, v in signal_counts.items()}
        
        # Signal frequency
        if 'combined_signal' in df.columns:
            total_signals = len(df['combined_signal'].dropna())
            buy_signals = (df['combined_signal'] == 1).sum()
            sell_signals = (df['combined_signal'] == -1).sum()
            hold_signals = (df['combined_signal'] == 0).sum()
            
            stats['signal_frequency'] = {
                'total': int(total_signals),
                'buy': int(buy_signals),
                'sell': int(sell_signals),
                'hold': int(hold_signals),
                'buy_pct': float(buy_signals / total_signals * 100) if total_signals > 0 else 0.0,
                'sell_pct': float(sell_signals / total_signals * 100) if total_signals > 0 else 0.0,
                'hold_pct': float(hold_signals / total_signals * 100) if total_signals > 0 else 0.0
            }
        
        return stats
