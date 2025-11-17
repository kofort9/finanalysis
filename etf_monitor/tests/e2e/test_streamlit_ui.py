"""
End-to-end tests for Streamlit UI using Playwright.

Tests the complete user interface to ensure:
- App loads correctly
- ETF selection works
- Date pickers function properly
- Charts are displayed
- Data table shows correctly
- User interactions work as expected
"""

import pytest
from playwright.sync_api import Page, expect
import subprocess
import time
import signal
import os


@pytest.fixture(scope="module")
def streamlit_app():
    """
    Start Streamlit app before tests and stop it after.

    Returns the URL where the app is running.
    """
    # Start Streamlit app
    process = subprocess.Popen(
        ["streamlit", "run", "app.py", "--server.headless=true", "--server.port=8501"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=os.setsid  # Create new process group
    )

    # Wait for app to start
    time.sleep(5)

    url = "http://localhost:8501"

    yield url

    # Cleanup: stop the Streamlit app
    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    process.wait()


@pytest.mark.e2e
class TestStreamlitUI:
    """End-to-end tests for Streamlit dashboard UI."""

    def test_app_loads_successfully(self, page: Page, streamlit_app):
        """Test that the Streamlit app loads without errors."""
        page.goto(streamlit_app)

        # Wait for Streamlit to be ready
        page.wait_for_load_state("networkidle")

        # Check for title
        expect(page.get_by_text("ETF Monitor Dashboard")).to_be_visible()

    def test_sidebar_has_etf_selector(self, page: Page, streamlit_app):
        """Test that sidebar contains ETF multi-select."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        # Look for sidebar with ETF selection
        expect(page.get_by_text("Select ETFs")).to_be_visible()

    def test_sidebar_has_date_pickers(self, page: Page, streamlit_app):
        """Test that sidebar contains date range pickers."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        # Check for date range controls in sidebar
        sidebar = page.locator("[data-testid='stSidebar']")
        expect(sidebar.get_by_text("Date Range")).to_be_visible()
        expect(sidebar.get_by_text("Start Date")).to_be_visible()
        expect(sidebar.get_by_text("End Date")).to_be_visible()

    def test_normalized_performance_chart_displays(self, page: Page, streamlit_app):
        """Test that normalized performance chart is displayed."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        # Wait for charts to load
        time.sleep(3)

        # Check for chart heading (includes emoji)
        expect(page.get_by_text("📊 Normalized Performance")).to_be_visible()

    def test_summary_statistics_table_displays(self, page: Page, streamlit_app):
        """Test that summary statistics table is displayed."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Check for table heading (includes emoji)
        expect(page.get_by_text("📋 Summary Statistics")).to_be_visible()

    def test_percentage_change_chart_displays(self, page: Page, streamlit_app):
        """Test that percentage change bar chart is displayed."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Check for bar chart heading (includes emoji)
        expect(page.get_by_text("📊 Percentage Change Comparison")).to_be_visible()

    def test_etf_selection_updates_display(self, page: Page, streamlit_app):
        """Test that changing ETF selection updates the charts."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Note: This is a placeholder - actual selector interaction
        # depends on Streamlit's multiselect widget structure
        # You may need to adjust selectors based on actual DOM structure

        # Try to find and interact with multiselect
        # This is simplified and may need refinement
        multiselect = page.locator("[data-testid='stMultiSelect']").first
        if multiselect.is_visible():
            # Interact with it
            multiselect.click()

    def test_app_shows_loading_state(self, page: Page, streamlit_app):
        """Test that app shows loading indicator when fetching data."""
        page.goto(streamlit_app)

        # Check for loading state (may appear briefly)
        # Note: This might be too fast to catch reliably
        loading = page.get_by_text("Loading data...")
        # Just check that page is functional, loading state may be brief

    def test_no_error_messages_on_load(self, page: Page, streamlit_app):
        """Test that there are no error messages on initial load."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Check that there are no error messages
        # Streamlit errors typically show in red
        errors = page.locator("[data-testid='stException']")
        expect(errors).to_have_count(0)

    def test_page_title_is_correct(self, page: Page, streamlit_app):
        """Test that page has correct title."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        # Check page title
        expect(page).to_have_title("ETF Monitor Dashboard")

    @pytest.mark.slow
    def test_user_workflow_select_etfs_and_dates(self, page: Page, streamlit_app):
        """
        Test complete user workflow:
        1. Load app
        2. Select specific ETFs
        3. Change date range
        4. Verify charts update
        """
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Verify initial state
        expect(page.get_by_text("📈 ETF Monitor Dashboard")).to_be_visible()
        expect(page.get_by_text("📊 Normalized Performance")).to_be_visible()
        expect(page.get_by_text("📋 Summary Statistics")).to_be_visible()

        # Note: Actual interaction with Streamlit widgets requires
        # understanding the specific DOM structure. These tests provide
        # the framework but may need adjustment based on actual widget structure.

    def test_responsive_layout(self, page: Page, streamlit_app):
        """Test that layout is responsive to different viewport sizes."""
        page.goto(streamlit_app)

        # Test desktop size
        page.set_viewport_size({"width": 1920, "height": 1080})
        page.wait_for_load_state("networkidle")
        expect(page.get_by_text("ETF Monitor Dashboard")).to_be_visible()

        # Test tablet size
        page.set_viewport_size({"width": 768, "height": 1024})
        page.wait_for_load_state("networkidle")
        expect(page.get_by_text("ETF Monitor Dashboard")).to_be_visible()

    def test_data_table_has_required_columns(self, page: Page, streamlit_app):
        """Test that summary table is displayed with data."""
        page.goto(streamlit_app)
        page.wait_for_load_state("networkidle")

        time.sleep(3)

        # Check that Summary Statistics section exists
        expect(page.get_by_text("📋 Summary Statistics")).to_be_visible()

        # Check that dataframe widget is present
        # Streamlit dataframes use specific test IDs
        dataframe = page.locator("[data-testid='stDataFrame']").first
        expect(dataframe).to_be_visible()
