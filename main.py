#!/usr/bin/env python3
"""
Market Data POC - SPY CSV Analysis
Main entry point for the market data analysis tool.
"""

import argparse
import sys
from pathlib import Path
import logging

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from data.csv_loader import CSVLoader
from analysis.price_change import PriceChangeAnalyzer
from analysis.portfolio import PortfolioAnalyzer
from analysis.signals import SignalAnalyzer
from output.writer import OutputWriter

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for the market data analysis tool."""
    parser = argparse.ArgumentParser(description="Market Data POC - SPY CSV Analysis")
    parser.add_argument("csv_file", help="Path to the SPY CSV file")
    parser.add_argument("--holdings", type=int, default=100, 
                       help="Number of shares to hold (default: 100)")
    parser.add_argument("--output-dir", default="./output", 
                       help="Output directory for results (default: ./output)")
    parser.add_argument("--sma-short", type=int, default=20,
                       help="Short SMA period (default: 20)")
    parser.add_argument("--sma-long", type=int, default=50,
                       help="Long SMA period (default: 50)")
    parser.add_argument("--sample-size", type=int, default=None,
                       help="Number of rows to sample for testing (default: all)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        logger.info("Starting Market Data Analysis...")
        logger.info(f"CSV file: {args.csv_file}")
        logger.info(f"Holdings: {args.holdings}")
        logger.info(f"Output directory: {args.output_dir}")
        
        # Initialize components
        loader = CSVLoader()
        price_analyzer = PriceChangeAnalyzer()
        portfolio_analyzer = PortfolioAnalyzer(holdings=args.holdings)
        signal_analyzer = SignalAnalyzer(sma_short=args.sma_short, sma_long=args.sma_long)
        writer = OutputWriter(output_dir=args.output_dir)
        
        # Load data
        logger.info("Loading CSV data...")
        df = loader.load_csv(args.csv_file)
        
        # Sample data if requested
        if args.sample_size and args.sample_size < len(df):
            logger.info(f"Sampling {args.sample_size} rows from {len(df)} total rows")
            df = df.tail(args.sample_size)
        
        logger.info(f"Loaded {len(df)} bars of data")
        
        # Get data summary
        data_summary = loader.get_data_summary(df)
        logger.info(f"Data range: {data_summary['date_range']['start']} to {data_summary['date_range']['end']}")
        logger.info(f"Price range: ${data_summary['price_range']['min']:.2f} to ${data_summary['price_range']['max']:.2f}")
        
        # Perform analysis
        logger.info("Computing price changes...")
        df = price_analyzer.compute_price_changes(df)
        
        logger.info("Computing moving averages...")
        df = price_analyzer.compute_moving_averages(df, periods=[args.sma_short, args.sma_long, 5, 10, 200])
        
        logger.info("Computing volatility...")
        df = price_analyzer.compute_volatility(df, window=20)
        
        logger.info("Computing technical indicators...")
        df = price_analyzer.compute_technical_indicators(df)
        
        logger.info("Computing portfolio values...")
        df = portfolio_analyzer.compute_portfolio_values(df)
        
        logger.info("Computing signals...")
        df = signal_analyzer.compute_signals(df)
        
        # Generate outputs
        logger.info("Writing outputs...")
        writer.write_csv(df, "results.csv")
        writer.write_json(df, "results.json")
        writer.write_detailed_report(df, "detailed_report.txt")
        
        # Print console summary
        writer.print_summary(df, args.holdings)
        
        # Get performance summary
        portfolio_summary = portfolio_analyzer.get_portfolio_performance_summary(df)
        logger.info(f"Portfolio Performance Summary:")
        logger.info(f"  Total Return: {portfolio_summary.get('total_return', 0):.2%}")
        logger.info(f"  Max Drawdown: {portfolio_summary.get('max_drawdown', 0):.2%}")
        logger.info(f"  Volatility: {portfolio_summary.get('volatility', 0):.2%}")
        logger.info(f"  Sharpe Ratio: {portfolio_summary.get('sharpe_ratio', 0):.2f}")
        
        # Get signal summary
        signal_summary = signal_analyzer.get_signal_summary(df)
        if signal_summary:
            logger.info("Current Signals:")
            for signal_name, signal_value in signal_summary.items():
                logger.info(f"  {signal_name}: {signal_value}")
        
        logger.info("Analysis complete!")
        logger.info(f"Results saved to: {writer.get_output_directory()}")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
