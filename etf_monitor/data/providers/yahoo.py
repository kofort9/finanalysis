from datetime import date
import pandas as pd
import yfinance as yf

from .base import PriceProvider


class YahooPriceProvider(PriceProvider):
    """Yahoo Finance implementation of PriceProvider."""

    def get_history(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """
        Fetch historical price data from Yahoo Finance.

        Args:
            symbol: Ticker symbol to fetch
            start: Start date (inclusive)
            end: End date (inclusive)

        Returns:
            DataFrame with columns: date, adj_close, volume
        """
        ticker = yf.Ticker(symbol)

        # Fetch data (progress parameter removed for compatibility with newer yfinance versions)
        try:
            df = ticker.history(start=start, end=end)
        except Exception as e:
            # If fetching fails, return empty DataFrame
            return pd.DataFrame(columns=['date', 'adj_close', 'volume'])

        if df.empty:
            return pd.DataFrame(columns=['date', 'adj_close', 'volume'])

        # Reset index to make Date a column
        df = df.reset_index()

        # Rename columns to our standard format
        df = df.rename(columns={
            'Date': 'date',
            'Close': 'adj_close',  # yfinance returns adjusted close in 'Close' column
            'Volume': 'volume'
        })

        # Select only the columns we need
        df = df[['date', 'adj_close', 'volume']]

        # Ensure date is datetime64
        df['date'] = pd.to_datetime(df['date'])

        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)

        return df
