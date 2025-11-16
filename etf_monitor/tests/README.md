# ETF Monitor Test Suite

Comprehensive test suite for the ETF Monitor Dashboard covering unit tests, integration tests, and end-to-end UI tests.

## Test Structure

```
tests/
├── unit/                   # Unit tests for individual components
│   ├── test_yahoo_provider.py    # Yahoo Finance provider tests
│   ├── test_metrics.py            # Metrics calculation tests
│   └── test_price_store.py        # Cache/store logic tests
├── integration/            # Integration tests
│   └── test_data_pipeline.py     # Full data pipeline tests
├── e2e/                    # End-to-end UI tests
│   └── test_streamlit_ui.py      # Streamlit UI tests with Playwright
├── conftest.py             # Shared fixtures and Playwright setup
└── README.md               # This file
```

## Running Tests

### All Tests

```bash
pytest
```

### Unit Tests Only

```bash
pytest tests/unit/
```

### Integration Tests Only

```bash
pytest tests/integration/
```

### E2E Tests Only

```bash
pytest tests/e2e/ -m e2e
```

### Exclude Slow Tests

```bash
pytest -m "not slow"
```

### With Coverage Report

```bash
pytest --cov=. --cov-report=html
```

Then open `htmlcov/index.html` in your browser.

## Test Categories

### Unit Tests

**test_yahoo_provider.py**
- Tests Yahoo Finance data provider
- Verifies correct data format and structure
- Checks error handling for invalid symbols
- Tests date range filtering

**test_metrics.py**
- Tests normalization function
- Tests percentage change calculation
- Tests max drawdown computation
- Includes edge cases (empty data, single points, etc.)

**test_price_store.py**
- Tests cache file management
- Tests lazy refresh logic
- Tests Parquet read/write operations
- Tests data merging and deduplication

### Integration Tests

**test_data_pipeline.py**
- Tests complete data flow: fetch → cache → metrics
- Tests cache persistence across sessions
- Tests lazy refresh behavior
- Tests realistic multi-ETF scenarios

### End-to-End Tests

**test_streamlit_ui.py**
- Tests Streamlit app UI using Playwright
- Verifies app loads correctly
- Tests user interactions (ETF selection, date picking)
- Verifies charts and tables display
- Tests responsive layout

## Test Markers

Tests are marked with custom markers for better organization:

- `@pytest.mark.e2e` - End-to-end tests requiring Playwright
- `@pytest.mark.slow` - Tests that take longer to run
- `@pytest.mark.integration` - Integration tests across components

## Prerequisites

### Install Test Dependencies

```bash
pip install -r requirements.txt
```

### Install Playwright Browsers

```bash
playwright install chromium
```

## Writing New Tests

### Unit Test Template

```python
import pytest
from your_module import your_function

class TestYourFunction:
    def test_basic_case(self):
        result = your_function(input_data)
        assert result == expected_output
```

### E2E Test Template

```python
import pytest
from playwright.sync_api import Page

@pytest.mark.e2e
def test_your_feature(page: Page, streamlit_app):
    page.goto(streamlit_app)
    # Your test code here
```

## CI/CD Integration

Tests can be run in CI/CD pipelines:

```yaml
# Example GitHub Actions
- name: Run tests
  run: |
    pip install -r requirements.txt
    playwright install chromium
    pytest --cov=. --cov-report=xml
```

## Troubleshooting

### Playwright Issues

If E2E tests fail, ensure:
1. Playwright browsers are installed: `playwright install chromium`
2. Streamlit app can start on port 8501
3. No firewall blocking localhost:8501

### Import Errors

Make sure you're running tests from the `etf_monitor` directory:
```bash
cd etf_monitor
pytest
```

### Slow Tests

Some tests fetch real data from Yahoo Finance and may be slow. Use:
```bash
pytest -m "not slow"
```

## Test Data

- Unit tests use mock data when possible
- Integration tests may fetch small amounts of real data
- E2E tests interact with running Streamlit app

## Coverage Goals

- Unit tests: >90% coverage
- Integration tests: Cover all major workflows
- E2E tests: Cover critical user paths

## Future Test Additions

Planned test improvements:
- [ ] Add tests for new metrics (Sharpe ratio, volatility)
- [ ] Add tests for fundamental data (when implemented)
- [ ] Add performance/load tests
- [ ] Add visual regression tests for charts
- [ ] Add accessibility tests for UI

## Contributing

When adding new features:
1. Write unit tests first (TDD approach)
2. Add integration tests for workflows
3. Add E2E tests for UI changes
4. Ensure all tests pass before committing
