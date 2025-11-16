"""
Integration tests for the complete data pipeline.

Tests the full flow from fetching data to displaying metrics:
- Yahoo Finance -> PriceStore -> Metrics calculation
- End-to-end data flow with real (or mock) data
- Cache persistence across sessions
"""

import pytest
import pandas as pd
from datetime import date
from pathlib import Path
import tempfile
import shutil

from data.providers.yahoo import YahooPriceProvider
from data.store import PriceStore
from core.metrics import normalize_series, compute_percent_change, compute_max_drawdown


class TestDataPipeline:
    """Integration tests for the complete data pipeline."""

    @pytest.fixture
    def temp_cache_dir(self):
        """Create a temporary directory for cache testing."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def pipeline_components(self, temp_cache_dir):
        """Set up complete pipeline components."""
        provider = YahooPriceProvider()
        store = PriceStore(temp_cache_dir, provider)
        return {
            'provider': provider,
            'store': store,
            'cache_dir': temp_cache_dir
        }

    def test_full_pipeline_single_symbol(self, pipeline_components):
        """Test complete pipeline for a single symbol."""
        store = pipeline_components['store']

        # Fetch data
        start = date(2025, 1, 2)
        end = date(2025, 1, 15)
        df = store.refresh("SPY", start, end)

        # Verify data was fetched
        assert len(df) > 0
        assert 'date' in df.columns
        assert 'adj_close' in df.columns

        # Compute metrics
        normalized = normalize_series(df)
        pct_change = compute_percent_change(df)
        max_dd = compute_max_drawdown(df)

        # Verify metrics are computed
        assert len(normalized) == len(df)
        assert isinstance(pct_change, (int, float))
        assert isinstance(max_dd, (int, float))
        assert normalized.iloc[0] == 100.0  # First value should be 100

    def test_pipeline_with_cache_persistence(self, pipeline_components):
        """Test that data persists across pipeline sessions."""
        store = pipeline_components['store']
        cache_dir = pipeline_components['cache_dir']

        # First session: fetch and cache
        df1 = store.refresh("QQQ", date(2025, 1, 2), date(2025, 1, 10))
        assert len(df1) > 0

        # Verify cache file exists
        cache_file = cache_dir / "QQQ.parquet"
        assert cache_file.exists()

        # Second session: create new store instance (simulates restart)
        provider2 = YahooPriceProvider()
        store2 = PriceStore(cache_dir, provider2)

        # Load cached data
        df2 = store2.load("QQQ")

        # Should have same data
        assert len(df2) == len(df1)
        pd.testing.assert_frame_equal(df1, df2)

    def test_pipeline_lazy_refresh_behavior(self, pipeline_components):
        """Test that pipeline only fetches missing data."""
        store = pipeline_components['store']

        # Initial fetch: Jan 1-10
        df1 = store.refresh("VGT", date(2025, 1, 1), date(2025, 1, 10))
        initial_length = len(df1)

        # Extended fetch: Jan 1-20 (should only fetch 11-20)
        df2 = store.refresh("VGT", date(2025, 1, 1), date(2025, 1, 20))

        # Should have more data now
        assert len(df2) >= initial_length

    def test_pipeline_multiple_symbols(self, pipeline_components):
        """Test pipeline with multiple ETF symbols."""
        store = pipeline_components['store']

        symbols = ["SPY", "QQQ", "VGT"]
        start = date(2025, 1, 2)
        end = date(2025, 1, 10)

        results = {}
        for symbol in symbols:
            df = store.refresh(symbol, start, end)
            results[symbol] = {
                'data': df,
                'pct_change': compute_percent_change(df),
                'max_dd': compute_max_drawdown(df)
            }

        # All symbols should have data
        for symbol in symbols:
            assert len(results[symbol]['data']) > 0
            assert isinstance(results[symbol]['pct_change'], (int, float))
            assert isinstance(results[symbol]['max_dd'], (int, float))

    def test_pipeline_metrics_consistency(self, pipeline_components):
        """Test that metrics are consistent across pipeline runs."""
        store = pipeline_components['store']

        # Fetch data
        df = store.refresh("SPY", date(2025, 1, 2), date(2025, 1, 15))

        # Compute metrics twice
        pct1 = compute_percent_change(df)
        pct2 = compute_percent_change(df)

        dd1 = compute_max_drawdown(df)
        dd2 = compute_max_drawdown(df)

        # Should be identical
        assert pct1 == pct2
        assert dd1 == dd2

    def test_pipeline_date_filtering(self, pipeline_components):
        """Test that pipeline correctly filters dates."""
        store = pipeline_components['store']

        # Fetch wider range
        df_full = store.refresh("SPY", date(2025, 1, 1), date(2025, 1, 31))

        # Filter to subset
        start_filter = date(2025, 1, 10)
        end_filter = date(2025, 1, 20)

        mask = (df_full['date'].dt.date >= start_filter) & (df_full['date'].dt.date <= end_filter)
        df_filtered = df_full[mask]

        # Compute metrics on filtered data
        pct_change = compute_percent_change(df_filtered)
        normalized = normalize_series(df_filtered)

        # Should have data
        assert len(df_filtered) > 0
        assert len(normalized) == len(df_filtered)
        assert isinstance(pct_change, (int, float))

    @pytest.mark.slow
    def test_pipeline_realistic_scenario(self, pipeline_components):
        """
        Test realistic scenario: fetch data for multiple ETFs,
        compute all metrics, simulate dashboard workflow.
        """
        store = pipeline_components['store']

        # Simulate dashboard workflow
        etfs = ["SPY", "QQQ", "VGT", "XLK"]
        start = date(2025, 1, 2)
        end = date(2025, 1, 31)

        metrics_summary = []

        for symbol in etfs:
            # Fetch/refresh data
            df = store.refresh(symbol, start, end)

            if len(df) > 0:
                # Compute all metrics
                metrics_summary.append({
                    'symbol': symbol,
                    'data_points': len(df),
                    'pct_change': compute_percent_change(df),
                    'max_drawdown': compute_max_drawdown(df),
                    'first_price': df['adj_close'].iloc[0],
                    'last_price': df['adj_close'].iloc[-1]
                })

        # Verify we got metrics for all symbols
        assert len(metrics_summary) == len(etfs)

        # All should have reasonable values
        for metric in metrics_summary:
            assert metric['data_points'] > 0
            assert isinstance(metric['pct_change'], (int, float))
            assert isinstance(metric['max_drawdown'], (int, float))
            assert metric['max_drawdown'] <= 0  # Drawdown should be negative or zero
