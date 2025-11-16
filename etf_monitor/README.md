# ETF Monitor Dashboard

A modular Python application for tracking and visualizing ETF performance over time using Streamlit.

## Overview

This dashboard tracks a universe of ETFs starting from **2025-01-01**, fetching end-of-day adjusted close prices from Yahoo Finance. It features:

- **Lazy data refresh**: Caches data locally and only fetches missing dates
- **Normalized performance charts**: All ETFs rebased to 100 at selected start date
- **Summary statistics**: % change and max drawdown calculations
- **Interactive visualizations**: Built with Plotly for responsive charts

## Features

- 📊 Normalized performance line chart
- 📋 Summary table with key metrics
- 📈 Bar chart for quick comparison
- 💾 Local Parquet caching for fast reloads
- 🔧 Extensible architecture for adding new data sources

## Installation

1. **Clone the repository** (if not already done)

2. **Install dependencies**:
   ```bash
   cd etf_monitor
   pip install -r requirements.txt
   ```

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

The app will:
1. Load ETF configurations from `config/etfs.yml`
2. Cache price data in `data/cache/` (created automatically)
3. Refresh only missing dates on each run
4. Display interactive charts and statistics

## Project Structure

```
etf_monitor/
├── app.py                      # Streamlit UI
├── models.py                   # EtfConfig dataclass
├── config/
│   └── etfs.yml                # ETF universe configuration
├── data/
│   ├── providers/
│   │   ├── base.py             # PriceProvider ABC
│   │   └── yahoo.py            # YahooPriceProvider
│   ├── store.py                # PriceStore for caching
│   └── cache/                  # Parquet files (gitignored)
├── core/
│   ├── universe.py             # ETF config loader/filters
│   └── metrics.py              # Calculations (%, drawdown, etc.)
├── requirements.txt
└── README.md
```

## Configuration

### Adding New ETFs

Edit `config/etfs.yml` and add new entries:

```yaml
- symbol: NEWTICKER
  name: New ETF Name
  region: US  # US, EU, China, EM, or Global
  sector_group: Tech
  theme: US Tech
  currency: USD
  active: true
```

No code changes required!

### Metrics

Currently computed metrics:
- **% Change**: Total return over selected period
- **Max Drawdown**: Largest peak-to-trough decline

## Data Storage

- **Format**: Parquet files (one per symbol)
- **Location**: `data/cache/`
- **Refresh Logic**:
  - If no cache exists: fetch from 2025-01-01 to today
  - If cache exists: fetch only new dates since last cached date
  - Automatically merges and deduplicates data

## Extensibility

The architecture supports future additions:

### New Data Types
Add providers for fundamentals, macros, etc.:
```python
# data/providers/fundamentals.py
class FundamentalProvider(ABC):
    @abstractmethod
    def get_fundamentals(self, symbol: str, ...):
        ...
```

### New Metrics
Extend `core/metrics.py`:
```python
def compute_sharpe_ratio(df: pd.DataFrame) -> float:
    # Implementation here
    ...
```

### New Sectors/Regions
Simply edit `config/etfs.yml` - no code changes needed.

## Dependencies

- `streamlit` - Web UI framework
- `yfinance` - Yahoo Finance data
- `pandas` - Data manipulation
- `pyarrow` - Parquet file support
- `pyyaml` - YAML config parsing
- `plotly` - Interactive charts
- `numpy` - Numerical computations

## Notes

- Data starts from **2025-01-01**
- All prices are adjusted close (accounts for splits/dividends)
- Cache files are automatically created and managed
- No need to manually refresh data - happens automatically on app startup

## Future Enhancements

Potential additions:
- Fundamental data (P/E, dividend yield, etc.)
- Macro indicators (GDP, interest rates, etc.)
- More metrics (Sharpe ratio, volatility, correlation)
- Portfolio construction and optimization
- Alerts and notifications

## License

See main repository LICENSE file.
