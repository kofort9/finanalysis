from abc import ABC, abstractmethod
from datetime import date
import pandas as pd


class PriceProvider(ABC):
    """Abstract base class for price data providers."""

    @abstractmethod
    def get_history(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """
        Return a DataFrame with at least:
        - 'date' (datetime64)
        - 'adj_close' (float)
        - 'volume' (int or float)

        Args:
            symbol: Ticker symbol to fetch
            start: Start date (inclusive)
            end: End date (inclusive)

        Returns:
            DataFrame with columns: date, adj_close, volume
        """
        ...
