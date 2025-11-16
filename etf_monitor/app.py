import streamlit as st
from datetime import date, datetime
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from data.providers.yahoo import YahooPriceProvider
from data.store import PriceStore
from core.universe import get_all_etfs, get_etf_lookup
from core.metrics import normalize_series, compute_percent_change, compute_max_drawdown


# Configuration
GLOBAL_START_DATE = date(2025, 1, 1)
GLOBAL_END_DATE = date.today()

# Paths
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config" / "etfs.yml"
CACHE_DIR = BASE_DIR / "data" / "cache"


def main():
    st.set_page_config(
        page_title="ETF Monitor Dashboard",
        page_icon="📈",
        layout="wide"
    )

    st.title("📈 ETF Monitor Dashboard")
    st.markdown("Track and visualize ETF performance over time")

    # Initialize data providers
    provider = YahooPriceProvider()
    store = PriceStore(CACHE_DIR, provider)

    # Load ETF configs
    etf_configs = get_all_etfs(CONFIG_PATH)
    etf_lookup = get_etf_lookup(CONFIG_PATH)

    # Sidebar controls
    st.sidebar.header("Settings")

    # ETF selection
    all_symbols = [etf.symbol for etf in etf_configs]
    selected_symbols = st.sidebar.multiselect(
        "Select ETFs",
        options=all_symbols,
        default=all_symbols,
        help="Choose which ETFs to display"
    )

    # Date range selection
    st.sidebar.subheader("Date Range")
    start_date = st.sidebar.date_input(
        "Start Date",
        value=GLOBAL_START_DATE,
        min_value=GLOBAL_START_DATE,
        max_value=GLOBAL_END_DATE
    )
    end_date = st.sidebar.date_input(
        "End Date",
        value=GLOBAL_END_DATE,
        min_value=GLOBAL_START_DATE,
        max_value=GLOBAL_END_DATE
    )

    # Validate date range
    if start_date > end_date:
        st.error("Error: Start date must be before end date")
        return

    if not selected_symbols:
        st.warning("Please select at least one ETF to display")
        return

    # Fetch and process data
    with st.spinner("Loading data..."):
        data_dict = {}
        for symbol in selected_symbols:
            try:
                # Refresh cache (lazy load)
                df = store.refresh(symbol, GLOBAL_START_DATE, GLOBAL_END_DATE)

                # Filter to user-selected date range
                mask = (df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)
                df_filtered = df[mask].copy()

                if not df_filtered.empty:
                    data_dict[symbol] = df_filtered
                else:
                    st.warning(f"No data available for {symbol} in selected date range")
            except Exception as e:
                st.error(f"Error loading {symbol}: {str(e)}")

    if not data_dict:
        st.warning("No data available for selected ETFs")
        return

    # Compute metrics for all ETFs
    metrics_data = []
    for symbol, df in data_dict.items():
        etf = etf_lookup[symbol]
        pct_change = compute_percent_change(df)
        max_dd = compute_max_drawdown(df)

        metrics_data.append({
            'Symbol': symbol,
            'Name': etf.name,
            'Theme': etf.theme,
            'Region': etf.region,
            '% Change': pct_change,
            'Max Drawdown': max_dd
        })

    # Sort by % change descending
    metrics_df = pd.DataFrame(metrics_data).sort_values('% Change', ascending=False)

    # ========== NORMALIZED PERFORMANCE CHART ==========
    st.header("📊 Normalized Performance")
    st.markdown("All ETFs rebased to 100 at the selected start date")

    fig_line = go.Figure()

    for symbol, df in data_dict.items():
        normalized = normalize_series(df)
        etf = etf_lookup[symbol]

        fig_line.add_trace(go.Scatter(
            x=df['date'],
            y=normalized,
            mode='lines',
            name=f"{symbol} ({etf.theme})",
            hovertemplate=f"<b>{symbol}</b><br>Date: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>"
        ))

    fig_line.update_layout(
        xaxis_title="Date",
        yaxis_title="Normalized Value (Base = 100)",
        hovermode='x unified',
        height=500,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.01
        )
    )

    st.plotly_chart(fig_line, use_container_width=True)

    # ========== SUMMARY TABLE ==========
    st.header("📋 Summary Statistics")

    # Format the table
    display_df = metrics_df.copy()
    display_df['% Change'] = display_df['% Change'].apply(lambda x: f"{x:+.2f}%")
    display_df['Max Drawdown'] = display_df['Max Drawdown'].apply(lambda x: f"{x:.2f}%")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # ========== BAR CHART ==========
    st.header("📊 Percentage Change Comparison")

    fig_bar = px.bar(
        metrics_df,
        x='Symbol',
        y='% Change',
        color='% Change',
        color_continuous_scale=['red', 'yellow', 'green'],
        hover_data=['Name', 'Theme'],
        labels={'% Change': 'Percentage Change (%)'}
    )

    fig_bar.update_layout(
        xaxis_title="ETF Symbol",
        yaxis_title="% Change",
        height=400,
        showlegend=False
    )

    st.plotly_chart(fig_bar, use_container_width=True)

    # Footer info
    st.sidebar.markdown("---")
    st.sidebar.info(
        f"**Data Range:** {GLOBAL_START_DATE} to {GLOBAL_END_DATE}\n\n"
        f"**Cache Location:** `{CACHE_DIR}`\n\n"
        f"**Total ETFs:** {len(etf_configs)}"
    )


if __name__ == "__main__":
    main()
