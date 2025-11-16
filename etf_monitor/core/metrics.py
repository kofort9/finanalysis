import pandas as pd
import numpy as np


def normalize_series(df: pd.DataFrame) -> pd.Series:
    """
    Normalize a price series to 100 at the first data point.

    Args:
        df: DataFrame with at least 'adj_close' column, sorted by date

    Returns:
        Series rebased to 100 at first row
    """
    if df.empty or len(df) == 0:
        return pd.Series(dtype=float)

    first_price = df['adj_close'].iloc[0]
    if first_price == 0 or pd.isna(first_price):
        return pd.Series([100] * len(df))

    normalized = (df['adj_close'] / first_price) * 100
    return normalized


def compute_percent_change(df: pd.DataFrame) -> float:
    """
    Compute percentage change from first to last price.

    Args:
        df: DataFrame with 'adj_close' column, sorted by date

    Returns:
        Percentage change as float (e.g., 15.5 for 15.5% gain)
    """
    if df.empty or len(df) < 2:
        return 0.0

    first_price = df['adj_close'].iloc[0]
    last_price = df['adj_close'].iloc[-1]

    if first_price == 0 or pd.isna(first_price) or pd.isna(last_price):
        return 0.0

    pct_change = ((last_price - first_price) / first_price) * 100
    return float(pct_change)


def compute_max_drawdown(df: pd.DataFrame) -> float:
    """
    Compute maximum drawdown over the period.

    Args:
        df: DataFrame with 'adj_close' column, sorted by date

    Returns:
        Maximum drawdown as negative percentage (e.g., -15.5 for 15.5% drawdown)
    """
    if df.empty or len(df) < 2:
        return 0.0

    prices = df['adj_close'].values

    # Compute running maximum
    cummax = np.maximum.accumulate(prices)

    # Compute drawdowns
    drawdowns = (prices - cummax) / cummax

    # Get the maximum drawdown (most negative value)
    max_dd = float(np.min(drawdowns)) * 100

    return max_dd
