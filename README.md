<<<<<<< HEAD
# Finanalysis - Market Data Analysis Platform

A comprehensive Python platform for analyzing financial market data with interactive visualizations. This project provides modular components for data loading, price analysis, portfolio tracking, technical signals, and output generation with extensive automated testing and a modern Streamlit dashboard.

## Features

### 📊 Data Analysis
- **Price Change Analysis**: Bar-to-bar percent changes, cumulative returns, volatility metrics
- **Portfolio Tracking**: Configurable holdings with portfolio value calculations and performance metrics
- **Technical Indicators**: Moving averages (SMA/EMA), RSI, MACD, Bollinger Bands, momentum signals
- **Risk Metrics**: Maximum drawdown, Sharpe ratio, Value at Risk (VaR), Sortino ratio

### 🔧 Technical Features
- **Modular Architecture**: Clean separation of concerns with data, analysis, and output modules
- **Comprehensive Testing**: 87+ automated tests with 80%+ code coverage
- **Error Handling**: Robust validation and graceful error handling
- **Performance Optimized**: Handles large datasets efficiently (tested with 1.4M+ rows)
- **Multiple Output Formats**: CSV, JSON, detailed reports, and console summaries

### 📈 Signal Analysis
- **Moving Average Crossovers**: SMA and EMA crossover signals
- **RSI Signals**: Overbought/oversold detection with divergence analysis
- **Volume Analysis**: Volume spikes and trend detection
- **Momentum Indicators**: Price momentum and rate of change
- **Bollinger Bands**: Squeeze detection and breakout signals
- **MACD**: Crossover and zero-line signals
- **Combined Signals**: Weighted combination of all indicators

### 🎨 Interactive Dashboard
- **Streamlit Web Interface**: Interactive data visualization dashboard
- **Real-time Charts**: Plotly-powered interactive price, volume, and indicator charts
- **Portfolio Tracking**: Visual portfolio performance and risk metrics
- **Signal Visualization**: Interactive trading signals with buy/sell markers
- **Data Exploration**: Filterable data tables and downloadable results

## Project Structure

```
Finanalysis/
├── src/
│   ├── data/
│   │   └── csv_loader.py          # CSV data loading and validation
│   ├── analysis/
│   │   ├── price_change.py        # Price analysis and technical indicators
│   │   ├── portfolio.py           # Portfolio value and performance metrics
│   │   └── signals.py             # Technical analysis signals
│   └── output/
│       └── writer.py              # Output generation (CSV, JSON, reports)
├── tests/
│   ├── test_csv_loader.py         # CSV loader tests
│   ├── test_price_change.py       # Price analysis tests
│   ├── test_portfolio.py          # Portfolio analysis tests
│   ├── test_signals.py            # Signal analysis tests
│   ├── test_output_writer.py      # Output writer tests
│   └── test_integration.py        # End-to-end integration tests
├── main.py                        # Main entry point
├── streamlit_app.py              # Interactive Streamlit dashboard
├── test_streamlit.py             # Streamlit functionality tests
├── requirements.txt               # Python dependencies
├── pytest.ini                    # Test configuration
└── README.md                      # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd finAnslysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python -m pytest tests/ -v
   ```

## Usage

### Interactive Dashboard (Recommended)

Launch the Streamlit dashboard for interactive data visualization:

```bash
# Start the dashboard
streamlit run streamlit_app.py

# The dashboard will open in your browser at http://localhost:8501
```

**Dashboard Features:**
- 📊 **Overview Tab**: Key metrics, current signals, and data summary
- 📈 **Price Analysis Tab**: Interactive price charts with technical indicators
- 💰 **Portfolio Tab**: Portfolio performance and risk metrics visualization
- 🎯 **Signals Tab**: Trading signals analysis with buy/sell markers
- 📋 **Data Table Tab**: Filterable data exploration and CSV download

### Command Line Interface

```bash
# Basic usage with default settings
python main.py SPY_1min_20150620_to_20250617_full_utc.csv

# Advanced usage with custom parameters
python main.py SPY_1min_20150620_to_20250617_full_utc.csv \
    --holdings 200 \
    --output-dir ./results \
    --sma-short 10 \
    --sma-long 30 \
    --sample-size 5000 \
    --verbose
```

### Command Line Options

- `csv_file`: Path to the SPY CSV file (required)
- `--holdings`: Number of shares to hold (default: 100)
- `--output-dir`: Output directory for results (default: ./output)
- `--sma-short`: Short SMA period (default: 20)
- `--sma-long`: Long SMA period (default: 50)
- `--sample-size`: Number of rows to sample for testing (default: all)
- `--verbose`: Enable verbose logging

## CSV Data Format

The tool expects CSV files with the following format:

```csv
date,open,high,low,close,volume,average,barCount
2015-06-01 08:00:00+00:00,211.75,211.75,211.75,211.75,200.0,211.75,1
2015-06-01 08:01:00+00:00,211.8,211.8,211.8,211.8,200.0,211.8,2
...
```

### Required Columns
- `date`: Datetime in ISO format with timezone
- `open`, `high`, `low`, `close`: Price data (floats)
- `volume`: Trading volume (float)
- `average`: VWAP/bar average (float)
- `barCount`: Number of trades in bar (integer)

## Output Files

The tool generates several output files in the specified output directory:

### 1. `results.csv`
Enriched data with all calculated metrics:
- Price changes and returns
- Moving averages and technical indicators
- Portfolio values and performance metrics
- Technical signals and combined signals

### 2. `results.json`
Summary statistics and metadata:
- Price statistics (min, max, mean, std)
- Return metrics (total return, volatility, Sharpe ratio)
- Portfolio performance (initial/final value, max drawdown)
- Signal statistics and frequency
- Technical indicator values

### 3. `detailed_report.txt`
Comprehensive text report with:
- Analysis summary and date range
- Price and return summaries
- Portfolio performance details
- Signal occurrence statistics

## Example Output

### Console Summary
```
============================================================
MARKET DATA ANALYSIS SUMMARY
============================================================
Last Close: $588.40
Day Change: +0.02%
Price Change: +$0.10
Portfolio Value (100 shares): $58,840.00
Portfolio Change: +0.02%

SIGNALS:
  SMA Crossover: SMA_20 > SMA_50
  RSI: Neutral (66.7)
  Volume: High Volume Spike
  Bollinger: Near Upper Band (1.22)
  MACD: Bullish (0.027 > 0.013)
  Overall: BUY

SUMMARY STATISTICS:
  Total Return: -0.08%
  Volatility: 0.04%
============================================================
```

## Testing

The project includes comprehensive automated testing:

### Run All Tests
```bash
python -m pytest tests/ -v
```

### Run Specific Test Modules
```bash
python -m pytest tests/test_csv_loader.py -v
python -m pytest tests/test_price_change.py -v
python -m pytest tests/test_portfolio.py -v
python -m pytest tests/test_signals.py -v
python -m pytest tests/test_output_writer.py -v
python -m pytest tests/test_integration.py -v
```

### Test Coverage
```bash
python -m pytest tests/ --cov=src --cov-report=html
```

## Performance

The tool is optimized for performance and can handle large datasets:

- **Tested with 1.4M+ rows** of real SPY data
- **Processing time**: ~6 seconds for 10,000 rows
- **Memory efficient**: Handles duplicate timestamps and missing data gracefully
- **Scalable**: Modular design allows for easy optimization

## Error Handling

The tool includes robust error handling for:

- **Invalid CSV files**: Missing columns, malformed data
- **Data quality issues**: Negative prices, OHLC inconsistencies
- **File system errors**: Missing files, permission issues
- **Data validation**: Duplicate timestamps, missing values

## Future Enhancements

### Phase 2: API Integration
- Abstract data providers for pluggable APIs
- Support for Finnhub, Alpha Vantage, Polygon APIs
- Real-time data streaming capabilities

### Phase 3: Advanced Features
- Fundamentals analysis integration
- Options chain analysis
- Advanced risk metrics (VaR, CVaR, Monte Carlo)
- Backtesting framework

### Phase 4: Advanced Analytics
- Machine learning signal generation
- Portfolio optimization algorithms
- Risk management tools
- Performance attribution analysis

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions or issues, please:
1. Check the test cases for usage examples
2. Review the error messages and logs
3. Open an issue with detailed information about the problem

---

**Note**: This is a proof-of-concept tool for educational and research purposes. Always verify results and consider risk management when making investment decisions.
=======
# finanalysis
>>>>>>> 96099cc665a62d212545103289de9a80a8a547f3
