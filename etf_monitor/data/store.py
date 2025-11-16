from datetime import date, timedelta
from pathlib import Path
import pandas as pd

from .providers.base import PriceProvider


class PriceStore:
    """Manages local caching and lazy refresh of price data."""

    def __init__(self, root_dir: Path, provider: PriceProvider):
        """
        Initialize the price store.

        Args:
            root_dir: Directory where parquet files will be cached
            provider: PriceProvider instance for fetching data
        """
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider

    def _get_cache_path(self, symbol: str) -> Path:
        """Get the parquet file path for a given symbol."""
        return self.root_dir / f"{symbol}.parquet"

    def load(self, symbol: str) -> pd.DataFrame:
        """
        Load cached data for a symbol.

        Args:
            symbol: Ticker symbol

        Returns:
            DataFrame with cached data, or empty DataFrame if no cache exists
        """
        cache_path = self._get_cache_path(symbol)

        if not cache_path.exists():
            return pd.DataFrame(columns=['date', 'adj_close', 'volume'])

        df = pd.read_parquet(cache_path)
        df['date'] = pd.to_datetime(df['date'])
        return df.sort_values('date').reset_index(drop=True)

    def refresh(self, symbol: str, global_start: date, global_end: date) -> pd.DataFrame:
        """
        Refresh data for a symbol with lazy loading.

        Loads existing cached data and fetches only missing date ranges.

        Args:
            symbol: Ticker symbol
            global_start: Earliest date we care about (typically 2025-01-01)
            global_end: Latest date we want (typically today)

        Returns:
            Complete DataFrame from global_start to global_end
        """
        # Load existing cache
        cached_df = self.load(symbol)

        # Determine what data we need to fetch
        if cached_df.empty:
            # No cache, fetch everything
            fetch_start = global_start
            fetch_end = global_end
            needs_fetch = True
        else:
            # Find the last date in cache
            last_cached_date = cached_df['date'].max().date()

            # If cache is up to date, return it
            if last_cached_date >= global_end:
                # Filter to the requested range
                mask = (cached_df['date'].dt.date >= global_start) & (cached_df['date'].dt.date <= global_end)
                return cached_df[mask].reset_index(drop=True)

            # Need to fetch from day after last cached date to global_end
            fetch_start = last_cached_date + timedelta(days=1)
            fetch_end = global_end
            needs_fetch = True

        # Fetch new data if needed
        if needs_fetch:
            new_df = self.provider.get_history(symbol, fetch_start, fetch_end)

            if not new_df.empty:
                # Merge cached and new data
                if not cached_df.empty:
                    combined_df = pd.concat([cached_df, new_df], ignore_index=True)
                else:
                    combined_df = new_df

                # Remove duplicates (if any) and sort
                combined_df = combined_df.drop_duplicates(subset=['date'], keep='last')
                combined_df = combined_df.sort_values('date').reset_index(drop=True)

                # Save to cache
                cache_path = self._get_cache_path(symbol)
                combined_df.to_parquet(cache_path, index=False)
            else:
                # No new data fetched
                combined_df = cached_df

        else:
            combined_df = cached_df

        # Filter to requested range
        mask = (combined_df['date'].dt.date >= global_start) & (combined_df['date'].dt.date <= global_end)
        return combined_df[mask].reset_index(drop=True)
