"""
Unit tests for PriceStore caching and lazy refresh logic.

Tests the PriceStore implementation to ensure:
- Correct cache file management
- Lazy refresh behavior (only fetch missing dates)
- Parquet read/write operations
- Merge logic for cached and new data
"""

import pytest
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
import tempfile
import shutil

from data.store import PriceStore
from data.providers.base import PriceProvider


class MockPriceProvider(PriceProvider):
    """Mock provider for testing PriceStore."""

    def __init__(self):
        self.fetch_history = []  # Track what was fetched

    def get_history(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Return mock price data and track the call."""
        self.fetch_history.append({
            'symbol': symbol,
            'start': start,
            'end': end
        })

        # Generate mock data
        dates = pd.date_range(start=start, end=end, freq='D')
        data = {
            'date': dates,
            'adj_close': [100.0 + i for i in range(len(dates))],
            'volume': [1000000] * len(dates)
        }
        return pd.DataFrame(data)


class TestPriceStore:
    """Test suite for PriceStore."""

    @pytest.fixture
    def temp_cache_dir(self):
        """Create a temporary directory for cache testing."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def mock_provider(self):
        """Create a mock price provider."""
        return MockPriceProvider()

    @pytest.fixture
    def store(self, temp_cache_dir, mock_provider):
        """Create a PriceStore with temp cache and mock provider."""
        return PriceStore(temp_cache_dir, mock_provider)

    def test_store_initialization(self, store, temp_cache_dir):
        """Test that PriceStore can be instantiated."""
        assert store is not None
        assert store.root_dir == temp_cache_dir
        assert temp_cache_dir.exists()

    def test_cache_directory_created(self, temp_cache_dir, mock_provider):
        """Test that cache directory is created if it doesn't exist."""
        cache_path = temp_cache_dir / "subdir"
        assert not cache_path.exists()

        store = PriceStore(cache_path, mock_provider)

        assert cache_path.exists()

    def test_load_empty_cache_returns_empty_dataframe(self, store):
        """Test loading from non-existent cache returns empty DataFrame."""
        df = store.load("SYMBOL_NOT_CACHED")

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert set(df.columns) == {'date', 'adj_close', 'volume'}

    def test_refresh_with_empty_cache_fetches_all(self, store, mock_provider):
        """Test that refresh fetches all data when cache is empty."""
        start = date(2025, 1, 1)
        end = date(2025, 1, 10)

        df = store.refresh("TEST", start, end)

        # Should have fetched from start to end
        assert len(mock_provider.fetch_history) == 1
        assert mock_provider.fetch_history[0]['start'] == start
        assert mock_provider.fetch_history[0]['end'] == end

        # Should return data
        assert len(df) > 0

    def test_refresh_creates_cache_file(self, store, temp_cache_dir):
        """Test that refresh creates a parquet cache file."""
        start = date(2025, 1, 1)
        end = date(2025, 1, 10)

        store.refresh("TEST", start, end)

        cache_file = temp_cache_dir / "TEST.parquet"
        assert cache_file.exists()

    def test_refresh_with_current_cache_returns_cached(self, store, mock_provider):
        """Test that refresh returns cached data if cache is current."""
        start = date(2025, 1, 1)
        end = date(2025, 1, 10)

        # First refresh - should fetch
        store.refresh("TEST", start, end)
        assert len(mock_provider.fetch_history) == 1

        # Second refresh with same range - should not fetch again
        mock_provider.fetch_history.clear()
        df = store.refresh("TEST", start, end)

        assert len(mock_provider.fetch_history) == 0  # No new fetch
        assert len(df) > 0  # But still returns data

    def test_refresh_with_partial_cache_fetches_missing(self, store, mock_provider):
        """Test that refresh only fetches missing dates."""
        # First refresh for Jan 1-10
        start1 = date(2025, 1, 1)
        end1 = date(2025, 1, 10)
        store.refresh("TEST", start1, end1)

        # Second refresh for Jan 1-20 (should only fetch 11-20)
        mock_provider.fetch_history.clear()
        start2 = date(2025, 1, 1)
        end2 = date(2025, 1, 20)
        store.refresh("TEST", start2, end2)

        assert len(mock_provider.fetch_history) == 1
        # Should fetch from day after last cached (Jan 11) to end2
        fetched = mock_provider.fetch_history[0]
        assert fetched['start'] == date(2025, 1, 11)
        assert fetched['end'] == end2

    def test_load_returns_cached_data(self, store):
        """Test that load returns previously cached data."""
        start = date(2025, 1, 1)
        end = date(2025, 1, 10)

        # Cache some data
        store.refresh("TEST", start, end)

        # Load it back
        df = store.load("TEST")

        assert len(df) > 0
        assert 'date' in df.columns
        assert 'adj_close' in df.columns

    def test_refresh_merges_cached_and_new_data(self, store):
        """Test that refresh properly merges cached and new data."""
        # Cache Jan 1-10
        df1 = store.refresh("TEST", date(2025, 1, 1), date(2025, 1, 10))

        # Refresh to Jan 1-20
        df2 = store.refresh("TEST", date(2025, 1, 1), date(2025, 1, 20))

        # Should have more data now
        assert len(df2) > len(df1)

    def test_refresh_removes_duplicate_dates(self, store, mock_provider):
        """Test that refresh handles duplicate dates correctly."""
        # This tests the deduplication logic
        start = date(2025, 1, 1)
        end = date(2025, 1, 10)

        df = store.refresh("TEST", start, end)

        # No duplicates in dates
        assert df['date'].duplicated().sum() == 0

    def test_refresh_sorts_by_date(self, store):
        """Test that refreshed data is sorted by date."""
        df = store.refresh("TEST", date(2025, 1, 1), date(2025, 1, 20))

        assert df['date'].is_monotonic_increasing

    def test_get_cache_path(self, store, temp_cache_dir):
        """Test that cache path is generated correctly."""
        path = store._get_cache_path("TEST")

        assert path == temp_cache_dir / "TEST.parquet"

    def test_multiple_symbols_separate_caches(self, store, temp_cache_dir):
        """Test that different symbols have separate cache files."""
        store.refresh("SPY", date(2025, 1, 1), date(2025, 1, 10))
        store.refresh("QQQ", date(2025, 1, 1), date(2025, 1, 10))

        assert (temp_cache_dir / "SPY.parquet").exists()
        assert (temp_cache_dir / "QQQ.parquet").exists()

        # Load them separately
        spy_df = store.load("SPY")
        qqq_df = store.load("QQQ")

        # Both should have data
        assert len(spy_df) > 0
        assert len(qqq_df) > 0
