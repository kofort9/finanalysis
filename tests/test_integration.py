"""
Integration tests for the complete market data analysis pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import subprocess
import sys
from datetime import datetime, timedelta

from src.data.csv_loader import CSVLoader
from src.analysis.price_change import PriceChangeAnalyzer
from src.analysis.portfolio import PortfolioAnalyzer
from src.analysis.signals import SignalAnalyzer
from src.output.writer import OutputWriter


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_complete_pipeline_with_sample_data(self):
        """Test the complete pipeline with sample data."""
        # Create sample data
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
            'barCount': np.random.randint(1, 20, 100)
        }, index=dates)
        
        # Ensure OHLC consistency
        for i in range(len(df)):
            df.iloc[i, df.columns.get_loc('high')] = max(df.iloc[i]['open'], df.iloc[i]['high'], df.iloc[i]['close'])
            df.iloc[i, df.columns.get_loc('low')] = min(df.iloc[i]['open'], df.iloc[i]['low'], df.iloc[i]['close'])
        
        # Test complete pipeline
        loader = CSVLoader()
        price_analyzer = PriceChangeAnalyzer()
        portfolio_analyzer = PortfolioAnalyzer(holdings=100)
        signal_analyzer = SignalAnalyzer(sma_short=10, sma_long=20)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = OutputWriter(temp_dir)
            
            # Save sample data to CSV with proper date column
            sample_file = Path(temp_dir) / "sample_data.csv"
            df_with_date = df.copy()
            df_with_date['date'] = df_with_date.index
            df_with_date.to_csv(sample_file, index=False)
            
            # Load data
            loaded_df = loader.load_csv(str(sample_file))
            assert len(loaded_df) == 100
            
            # Price analysis
            df_analyzed = price_analyzer.compute_price_changes(loaded_df)
            df_analyzed = price_analyzer.compute_moving_averages(df_analyzed, periods=[10, 20])
            df_analyzed = price_analyzer.compute_volatility(df_analyzed, window=10)
            df_analyzed = price_analyzer.compute_technical_indicators(df_analyzed)
            
            # Portfolio analysis
            df_analyzed = portfolio_analyzer.compute_portfolio_values(df_analyzed)
            
            # Signal analysis
            df_analyzed = signal_analyzer.compute_signals(df_analyzed)
            
            # Output generation
            writer.write_csv(df_analyzed, "test_results.csv")
            writer.write_json(df_analyzed, "test_results.json")
            writer.write_detailed_report(df_analyzed, "test_report.txt")
            
            # Check outputs
            assert (Path(temp_dir) / "test_results.csv").exists()
            assert (Path(temp_dir) / "test_results.json").exists()
            assert (Path(temp_dir) / "test_report.txt").exists()
            
            # Check that all expected columns are present
            expected_columns = [
                'pct_change', 'cumulative_return', 'portfolio_value',
                'sma_10', 'sma_20', 'rsi', 'macd', 'combined_signal'
            ]
            for col in expected_columns:
                assert col in df_analyzed.columns
    
    def test_main_script_with_sample_data(self):
        """Test the main script with sample data."""
        # Create sample data
        dates = pd.date_range('2024-01-01 08:00:00', periods=50, freq='1min')
        base_price = 450.0
        prices = []
        
        for i in range(50):
            change = np.random.normal(0, 0.001)
            base_price *= (1 + change)
            prices.append(base_price)
        
        df = pd.DataFrame({
            'open': prices,
            'high': [p * (1 + abs(np.random.normal(0, 0.0005))) for p in prices],
            'low': [p * (1 - abs(np.random.normal(0, 0.0005))) for p in prices],
            'close': prices,
            'volume': np.random.randint(100, 2000, 50),
            'average': prices,
            'barCount': np.random.randint(1, 20, 50)
        }, index=dates)
        
        # Ensure OHLC consistency
        for i in range(len(df)):
            df.iloc[i, df.columns.get_loc('high')] = max(df.iloc[i]['open'], df.iloc[i]['high'], df.iloc[i]['close'])
            df.iloc[i, df.columns.get_loc('low')] = min(df.iloc[i]['open'], df.iloc[i]['low'], df.iloc[i]['close'])
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save sample data with proper date column
            sample_file = Path(temp_dir) / "sample_data.csv"
            df_with_date = df.copy()
            df_with_date['date'] = df_with_date.index
            df_with_date.to_csv(sample_file, index=False)
            
            # Run main script
            result = subprocess.run([
                sys.executable, "main.py", str(sample_file),
                "--holdings", "50",
                "--output-dir", str(Path(temp_dir) / "output"),
                "--sma-short", "5",
                "--sma-long", "10"
            ], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
            
            # Check that script ran successfully
            assert result.returncode == 0, f"Script failed with error: {result.stderr}"
            
            # Check that output files were created
            output_dir = Path(temp_dir) / "output"
            assert (output_dir / "results.csv").exists()
            assert (output_dir / "results.json").exists()
            assert (output_dir / "detailed_report.txt").exists()
            
            # Check that output contains expected content
            with open(output_dir / "results.json", 'r') as f:
                import json
                data = json.load(f)
                assert 'metadata' in data
                assert 'price' in data
                assert data['metadata']['total_bars'] == 50
    
    def test_error_handling_invalid_file(self):
        """Test error handling with invalid file."""
        result = subprocess.run([
            sys.executable, "main.py", "nonexistent_file.csv"
        ], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
        
        # Should fail with non-zero exit code
        assert result.returncode != 0
        assert "File not found" in result.stderr or "No such file" in result.stderr
    
    def test_error_handling_invalid_csv(self):
        """Test error handling with invalid CSV format."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create invalid CSV
            invalid_file = Path(temp_dir) / "invalid.csv"
            with open(invalid_file, 'w') as f:
                f.write("invalid,data\n")
                f.write("not,enough,columns\n")
            
            result = subprocess.run([
                sys.executable, "main.py", str(invalid_file)
            ], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
            
            # Should fail with non-zero exit code
            assert result.returncode != 0
            assert "Missing required columns" in result.stderr or "Data validation error" in result.stderr
    
    def test_performance_with_large_dataset(self):
        """Test performance with a larger dataset."""
        # Create larger sample data
        dates = pd.date_range('2024-01-01 08:00:00', periods=1000, freq='1min')
        base_price = 450.0
        prices = []
        
        for i in range(1000):
            change = np.random.normal(0, 0.001)
            base_price *= (1 + change)
            prices.append(base_price)
        
        df = pd.DataFrame({
            'open': prices,
            'high': [p * (1 + abs(np.random.normal(0, 0.0005))) for p in prices],
            'low': [p * (1 - abs(np.random.normal(0, 0.0005))) for p in prices],
            'close': prices,
            'volume': np.random.randint(100, 2000, 1000),
            'average': prices,
            'barCount': np.random.randint(1, 20, 1000)
        }, index=dates)
        
        # Ensure OHLC consistency
        for i in range(len(df)):
            df.iloc[i, df.columns.get_loc('high')] = max(df.iloc[i]['open'], df.iloc[i]['high'], df.iloc[i]['close'])
            df.iloc[i, df.columns.get_loc('low')] = min(df.iloc[i]['open'], df.iloc[i]['low'], df.iloc[i]['close'])
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save sample data with proper date column
            sample_file = Path(temp_dir) / "large_sample.csv"
            df_with_date = df.copy()
            df_with_date['date'] = df_with_date.index
            df_with_date.to_csv(sample_file, index=False)
            
            # Run main script with timing
            import time
            start_time = time.time()
            
            result = subprocess.run([
                sys.executable, "main.py", str(sample_file),
                "--holdings", "100",
                "--output-dir", str(Path(temp_dir) / "output")
            ], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            # Should complete successfully
            assert result.returncode == 0, f"Script failed with error: {result.stderr}"
            
            # Should complete within reasonable time (less than 30 seconds)
            assert processing_time < 30, f"Processing took too long: {processing_time:.2f} seconds"
            
            # Check that output files were created
            output_dir = Path(temp_dir) / "output"
            assert (output_dir / "results.csv").exists()
            assert (output_dir / "results.json").exists()
            
            # Check that CSV has expected number of rows
            output_df = pd.read_csv(output_dir / "results.csv", index_col=0, parse_dates=True)
            assert len(output_df) == 1000
