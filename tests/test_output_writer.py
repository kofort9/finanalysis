"""
Tests for output writer module.
"""

import pytest
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch, mock_open
import tempfile
import os

from src.output.writer import OutputWriter


class TestOutputWriter:
    """Test cases for OutputWriter class."""
    
    def test_init_default_output_dir(self):
        """Test OutputWriter initialization with default output directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            writer = OutputWriter()
            assert writer.output_dir == Path("./output")
            assert writer.output_dir.exists()
    
    def test_init_custom_output_dir(self):
        """Test OutputWriter initialization with custom output directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_dir = Path(temp_dir) / "custom_output"
            writer = OutputWriter(str(custom_dir))
            assert writer.output_dir == custom_dir
            assert custom_dir.exists()
    
    def test_write_csv_basic(self):
        """Test basic CSV writing functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'open': [100.0, 101.0, 102.0, 101.5, 103.0],
                'high': [101.0, 102.0, 103.0, 102.5, 104.0],
                'low': [99.0, 100.0, 101.0, 100.5, 102.0],
                'volume': [1000, 1100, 1200, 1150, 1300],
                'average': [100.0, 101.0, 102.0, 101.5, 103.0],
                'barCount': [10, 11, 12, 11, 13]
            }, index=dates)
            
            writer.write_csv(df, "test_output.csv")
            
            # Check file was created
            output_file = Path(temp_dir) / "test_output.csv"
            assert output_file.exists()
            
            # Check file content
            loaded_df = pd.read_csv(output_file, index_col=0, parse_dates=True)
            # Compare data without index (since CSV parsing might change index format)
            pd.testing.assert_frame_equal(df.reset_index(drop=True), loaded_df.reset_index(drop=True))
    
    def test_write_csv_empty_dataframe(self):
        """Test CSV writing with empty DataFrame."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            df = pd.DataFrame()
            writer.write_csv(df, "empty_output.csv")
            
            # File should not be created for empty DataFrame
            output_file = Path(temp_dir) / "empty_output.csv"
            assert not output_file.exists()
    
    def test_write_json_basic(self):
        """Test basic JSON writing functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'open': [100.0, 101.0, 102.0, 101.5, 103.0],
                'high': [101.0, 102.0, 103.0, 102.5, 104.0],
                'low': [99.0, 100.0, 101.0, 100.5, 102.0],
                'volume': [1000, 1100, 1200, 1150, 1300],
                'average': [100.0, 101.0, 102.0, 101.5, 103.0],
                'barCount': [10, 11, 12, 11, 13],
                'pct_change': [np.nan, 0.01, 0.0099, -0.0049, 0.0147],
                'cumulative_return': [0.0, 0.01, 0.0199, 0.0149, 0.0296]
            }, index=dates)
            
            writer.write_json(df, "test_output.json")
            
            # Check file was created
            output_file = Path(temp_dir) / "test_output.json"
            assert output_file.exists()
            
            # Check file content
            with open(output_file, 'r') as f:
                data = json.load(f)
            
            assert 'metadata' in data
            assert 'price' in data
            assert 'total_return' in data
            assert data['metadata']['total_bars'] == 5
    
    def test_calculate_summary_stats(self):
        """Test summary statistics calculation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
        
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=10, freq='1h')
            df = pd.DataFrame({
                'close': [100 + i for i in range(10)],
                'open': [100 + i for i in range(10)],
                'high': [101 + i for i in range(10)],
                'low': [99 + i for i in range(10)],
                'volume': [1000 + i * 100 for i in range(10)],
                'average': [100 + i for i in range(10)],
                'barCount': [10 + i for i in range(10)],
                'pct_change': [np.nan] + [0.01] * 9,
                'cumulative_return': [0.0] + [0.01 * i for i in range(1, 10)],
                'portfolio_value': [(100 + i) * 100 for i in range(10)]
            }, index=dates)
            
            stats = writer._calculate_summary_stats(df)
            
            # Check basic structure
            assert 'price' in stats
            assert 'total_return' in stats
            assert 'portfolio' in stats
            assert 'volume' in stats
            
            # Check price stats
            assert stats['price']['min'] == 100.0
            assert stats['price']['max'] == 109.0
            assert stats['price']['last'] == 109.0
            
            # Check return stats
            assert stats['total_return'] == pytest.approx(0.09, abs=1e-4)
            
            # Check portfolio stats
            assert stats['portfolio']['initial_value'] == 10000.0
            assert stats['portfolio']['final_value'] == 10900.0
    
    def test_calculate_summary_stats_empty_dataframe(self):
        """Test summary statistics with empty DataFrame."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            df = pd.DataFrame()
            
            stats = writer._calculate_summary_stats(df)
            assert stats == {}
    
    def test_get_current_signals(self):
        """Test current signals extraction."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
        
            # Create sample data with signals
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'sma_20': [99.5, 99.6, 99.7, 99.8, 99.9],
                'sma_50': [99.0, 99.1, 99.2, 99.3, 99.4],
                'rsi': [45.0, 50.0, 55.0, 60.0, 65.0],
                'volume_spike': [0, 0, 1, 0, 0],
                'bb_position': [0.3, 0.4, 0.5, 0.6, 0.7],
                'macd': [0.1, 0.2, 0.3, 0.4, 0.5],
                'macd_signal': [0.05, 0.15, 0.25, 0.35, 0.45],
                'combined_signal': [0, 1, 1, 0, -1]
            }, index=dates)
            
            signals = writer._get_current_signals(df)
            
            # Check that signals were extracted
            assert 'SMA Crossover' in signals
            assert 'RSI' in signals
            assert 'Bollinger' in signals
            assert 'MACD' in signals
            assert 'Overall' in signals
            
            # Check specific values
            assert "SMA_20 > SMA_50" in signals['SMA Crossover']
            assert "Neutral" in signals['RSI']
            assert "Middle Range" in signals['Bollinger']
            assert "Bullish" in signals['MACD']
            assert "SELL" in signals['Overall']
    
    def test_get_current_signals_empty_dataframe(self):
        """Test current signals with empty DataFrame."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            df = pd.DataFrame()
            
            signals = writer._get_current_signals(df)
            assert signals == {}
    
    def test_print_summary(self, capsys):
        """Test console summary printing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
        
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'open': [100.0, 101.0, 102.0, 101.5, 103.0],
                'high': [101.0, 102.0, 103.0, 102.5, 104.0],
                'low': [99.0, 100.0, 101.0, 100.5, 102.0],
                'volume': [1000, 1100, 1200, 1150, 1300],
                'average': [100.0, 101.0, 102.0, 101.5, 103.0],
                'barCount': [10, 11, 12, 11, 13],
                'pct_change': [np.nan, 0.01, 0.0099, -0.0049, 0.0147],
                'price_change': [np.nan, 1.0, 1.0, -0.5, 1.5],
                'portfolio_value': [10000, 10100, 10200, 10150, 10300],
                'portfolio_value_change_pct': [np.nan, 0.01, 0.0099, -0.0049, 0.0147],
                'sma_20': [99.5, 99.6, 99.7, 99.8, 99.9],
                'sma_50': [99.0, 99.1, 99.2, 99.3, 99.4],
                'rsi': [45.0, 50.0, 55.0, 60.0, 65.0],
                'combined_signal': [0, 1, 1, 0, -1]
            }, index=dates)
            
            writer.print_summary(df, holdings=100)
            
            captured = capsys.readouterr()
            output = captured.out
            
            # Check that key information is in the output
            assert "MARKET DATA ANALYSIS SUMMARY" in output
            assert "Last Close: $103.00" in output
            assert "Portfolio Value (100 shares): $10,300.00" in output
            assert "SIGNALS:" in output
            assert "SUMMARY STATISTICS:" in output
    
    def test_print_summary_empty_dataframe(self, capsys):
        """Test console summary with empty DataFrame."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            df = pd.DataFrame()
            
            writer.print_summary(df, holdings=100)
            
            captured = capsys.readouterr()
            output = captured.out
            
            assert "No data to summarize" in output
    
    def test_write_detailed_report(self):
        """Test detailed report writing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'open': [100.0, 101.0, 102.0, 101.5, 103.0],
                'high': [101.0, 102.0, 103.0, 102.5, 104.0],
                'low': [99.0, 100.0, 101.0, 100.5, 102.0],
                'volume': [1000, 1100, 1200, 1150, 1300],
                'average': [100.0, 101.0, 102.0, 101.5, 103.0],
                'barCount': [10, 11, 12, 11, 13],
                'cumulative_return': [0.0, 0.01, 0.0199, 0.0149, 0.0296],
                'portfolio_value': [10000, 10100, 10200, 10150, 10300],
                'sma_crossover': [0, 1, 1, 0, -1]
            }, index=dates)
            
            writer.write_detailed_report(df, "detailed_report.txt")
            
            # Check file was created
            output_file = Path(temp_dir) / "detailed_report.txt"
            assert output_file.exists()
            
            # Check file content
            with open(output_file, 'r') as f:
                content = f.read()
            
            assert "DETAILED MARKET DATA ANALYSIS REPORT" in content
            assert "Total Bars: 5" in content
            assert "PRICE SUMMARY:" in content
            assert "RETURN SUMMARY:" in content
            assert "PORTFOLIO SUMMARY:" in content
            assert "SIGNAL SUMMARY:" in content
    
    @pytest.mark.skip(reason="openpyxl not available")
    def test_export_to_excel(self):
        """Test Excel export functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create sample data
            dates = pd.date_range('2024-01-01', periods=5, freq='1h')
            df = pd.DataFrame({
                'close': [100.0, 101.0, 102.0, 101.5, 103.0],
                'open': [100.0, 101.0, 102.0, 101.5, 103.0],
                'high': [101.0, 102.0, 103.0, 102.5, 104.0],
                'low': [99.0, 100.0, 101.0, 100.5, 102.0],
                'volume': [1000, 1100, 1200, 1150, 1300],
                'average': [100.0, 101.0, 102.0, 101.5, 103.0],
                'barCount': [10, 11, 12, 11, 13],
                'sma_crossover': [0, 1, 1, 0, -1]
            }, index=dates)
            
            writer.export_to_excel(df, "test_export.xlsx")
            
            # Check file was created
            output_file = Path(temp_dir) / "test_export.xlsx"
            assert output_file.exists()
    
    @pytest.mark.skip(reason="openpyxl not available")
    def test_export_to_excel_empty_dataframe(self):
        """Test Excel export with empty DataFrame."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            df = pd.DataFrame()
            writer.export_to_excel(df, "empty_export.xlsx")
            
            # File should not be created for empty DataFrame
            output_file = Path(temp_dir) / "empty_export.xlsx"
            assert not output_file.exists()
    
    def test_get_output_directory(self):
        """Test getting output directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            assert writer.get_output_directory() == Path(temp_dir)
    
    def test_list_output_files(self):
        """Test listing output files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create some test files
            test_file1 = Path(temp_dir) / "test1.txt"
            test_file2 = Path(temp_dir) / "test2.txt"
            test_file1.write_text("test1")
            test_file2.write_text("test2")
            
            files = writer.list_output_files()
            assert len(files) == 2
            assert test_file1 in files
            assert test_file2 in files
    
    def test_cleanup_old_files(self):
        """Test cleanup of old files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Create test files with different modification times
            for i in range(10):
                test_file = Path(temp_dir) / f"test_{i}.txt"
                test_file.write_text(f"test{i}")
                # Modify the file to have different timestamps
                import time
                time.sleep(0.01)
            
            # Clean up, keeping only 5 latest files
            writer.cleanup_old_files(keep_latest=5)
            
            files = writer.list_output_files()
            assert len(files) == 5
    
    def test_integration_with_real_data_structure(self):
        """Test integration with real data structure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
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
                'barCount': np.random.randint(1, 20, 100),
                'pct_change': np.random.normal(0, 0.01, 100),
                'cumulative_return': np.cumsum(np.random.normal(0, 0.01, 100)),
                'portfolio_value': [p * 100 for p in prices],
                'sma_20': [p * 0.99 for p in prices],
                'sma_50': [p * 0.98 for p in prices],
                'rsi': np.random.uniform(20, 80, 100),
                'macd': np.random.normal(0, 0.1, 100),
                'macd_signal': np.random.normal(0, 0.1, 100),
                'combined_signal': np.random.choice([-1, 0, 1], 100)
            }, index=dates)
            
            # Test all output methods
            writer.write_csv(df, "integration_test.csv")
            writer.write_json(df, "integration_test.json")
            writer.write_detailed_report(df, "integration_test.txt")
            # Skip Excel export for now
            # writer.export_to_excel(df, "integration_test.xlsx")
            
            # Check all files were created
            assert (Path(temp_dir) / "integration_test.csv").exists()
            assert (Path(temp_dir) / "integration_test.json").exists()
            assert (Path(temp_dir) / "integration_test.txt").exists()
            # assert (Path(temp_dir) / "integration_test.xlsx").exists()
            
            # Test console output
            writer.print_summary(df, holdings=100)
