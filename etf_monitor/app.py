import streamlit as st
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from data.providers.yahoo import YahooPriceProvider
from data.store import PriceStore
from core.universe import get_all_etfs, get_etf_lookup, get_all_themes
from core.metrics import normalize_series, compute_percent_change, compute_max_drawdown


# Configuration
GLOBAL_START_DATE = date(2025, 1, 1)
GLOBAL_END_DATE = date.today()

# Paths
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config" / "etfs.yml"
CACHE_DIR = BASE_DIR / "data" / "cache"

# Color scheme
THEME_COLORS = {
    'China/EM Internet': '#9c27b0',      # Purple
    'Emerging/Global Tech': '#ff9800',   # Orange
    'US Tech': '#007acc',                # Corporate Blue
    'EU Tech': '#2196f3',                # Light Blue
    'Benchmark': '#4caf50',              # Green for SPY
}

PERFORMANCE_COLORS = {
    'positive': '#38ce3c',  # Green
    'negative': '#dc3545',  # Red
    'neutral': '#ffd700',   # Yellow
}


def get_preset_date_range(preset):
    """Get date range for preset options."""
    end = GLOBAL_END_DATE

    if preset == "YTD":
        start = date(end.year, 1, 1)
    elif preset == "1M":
        start = end - timedelta(days=30)
    elif preset == "3M":
        start = end - timedelta(days=90)
    elif preset == "6M":
        start = end - timedelta(days=180)
    elif preset == "1Y":
        start = end - timedelta(days=365)
    else:
        start = GLOBAL_START_DATE

    # Ensure we don't go before global start
    start = max(start, GLOBAL_START_DATE)
    return start, end


def render_sidebar(etf_configs, etf_lookup):
    """Render enhanced sidebar with organized controls."""
    st.sidebar.header("⚙️ Settings")

    # Initialize session state for selections if not exists
    if 'selected_symbols' not in st.session_state:
        st.session_state.selected_symbols = [etf.symbol for etf in etf_configs]

    # ========== ETF SELECTION ==========
    with st.sidebar.expander("📊 ETF Selection", expanded=True):
        # Quick filter buttons
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("All", help="Select all ETFs"):
                st.session_state.selected_symbols = [etf.symbol for etf in etf_configs]
        with col2:
            if st.button("None", help="Deselect all"):
                st.session_state.selected_symbols = []
        with col3:
            if st.button("US", help="Select US ETFs only"):
                st.session_state.selected_symbols = [
                    etf.symbol for etf in etf_configs if etf.region == "US"
                ]

        # Group ETFs by theme
        themes = {}
        for etf in etf_configs:
            if etf.theme not in themes:
                themes[etf.theme] = []
            themes[etf.theme].append(etf)

        # Render grouped checkboxes
        st.markdown("**By Theme:**")
        for theme, etfs in sorted(themes.items()):
            st.markdown(f"**{theme}** ({len(etfs)})")
            for etf in etfs:
                checked = etf.symbol in st.session_state.selected_symbols
                if st.checkbox(
                    f"{etf.symbol} - {etf.name[:30]}...",
                    value=checked,
                    key=f"etf_{etf.symbol}",
                    help=f"{etf.name} | Region: {etf.region}"
                ):
                    if etf.symbol not in st.session_state.selected_symbols:
                        st.session_state.selected_symbols.append(etf.symbol)
                else:
                    if etf.symbol in st.session_state.selected_symbols:
                        st.session_state.selected_symbols.remove(etf.symbol)

        # Display selection count
        st.markdown(f"**Selected: {len(st.session_state.selected_symbols)} ETFs**")

    # ========== DATE RANGE ==========
    with st.sidebar.expander("📅 Date Range", expanded=True):
        st.markdown("**Quick Ranges:**")

        # Preset buttons
        preset_cols = st.columns(5)
        presets = ["YTD", "1M", "3M", "6M", "1Y"]
        selected_preset = None

        for i, preset in enumerate(presets):
            with preset_cols[i]:
                if st.button(preset, help=f"Set to {preset}", key=f"preset_{preset}"):
                    selected_preset = preset

        st.markdown("**Custom Range:**")

        # Set dates based on preset or keep current
        if selected_preset:
            start_date, end_date = get_preset_date_range(selected_preset)
        else:
            start_date = st.session_state.get('start_date', GLOBAL_START_DATE)
            end_date = st.session_state.get('end_date', GLOBAL_END_DATE)

        # Date pickers
        start_date = st.date_input(
            "Start Date",
            value=start_date,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE,
            help="Select start date for analysis"
        )
        end_date = st.date_input(
            "End Date",
            value=end_date,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE,
            help="Select end date for analysis"
        )

        # Store in session state
        st.session_state.start_date = start_date
        st.session_state.end_date = end_date

    # ========== DISPLAY OPTIONS ==========
    with st.sidebar.expander("🎨 Display Options"):
        show_benchmark = st.checkbox(
            "Highlight SPY Benchmark",
            value=True,
            help="Highlight SPY with distinct styling"
        )

        show_theme_colors = st.checkbox(
            "Use Theme Colors",
            value=True,
            help="Color ETFs by their theme category"
        )

        chart_style = st.radio(
            "Chart Style",
            ["Lines", "Lines + Markers"],
            help="Choose chart visualization style"
        )

        st.session_state.show_benchmark = show_benchmark
        st.session_state.show_theme_colors = show_theme_colors
        st.session_state.chart_style = chart_style

    # ========== INFO ==========
    with st.sidebar.expander("ℹ️ Information"):
        st.info(
            f"**Data Range:** {GLOBAL_START_DATE} to {GLOBAL_END_DATE}\n\n"
            f"**Total ETFs Available:** {len(etf_configs)}\n\n"
            f"**Cache Location:** `data/cache/`"
        )

        if st.button("🔄 Refresh Cache", help="Force refresh data from source"):
            st.cache_data.clear()
            st.rerun()

    return st.session_state.selected_symbols, start_date, end_date


def create_enhanced_line_chart(data_dict, etf_lookup, show_benchmark, show_theme_colors, chart_style):
    """Create enhanced normalized performance chart with theme colors."""
    fig = go.Figure()

    # Determine mode based on chart style
    mode = 'lines+markers' if chart_style == "Lines + Markers" else 'lines'

    for symbol, df in data_dict.items():
        normalized = normalize_series(df)
        etf = etf_lookup[symbol]

        # Determine color
        if show_theme_colors:
            color = THEME_COLORS.get(etf.theme, '#666666')
        else:
            color = None  # Use default Plotly colors

        # Special styling for SPY benchmark
        if symbol == 'SPY' and show_benchmark:
            line_dict = dict(color=THEME_COLORS['Benchmark'], width=3, dash='dash')
        else:
            line_dict = dict(color=color, width=2) if color else dict(width=2)

        fig.add_trace(go.Scatter(
            x=df['date'],
            y=normalized,
            mode=mode,
            name=f"{symbol} ({etf.theme})",
            line=line_dict,
            hovertemplate=(
                f"<b>{symbol}</b> - {etf.name}<br>"
                f"Theme: {etf.theme}<br>"
                f"Date: %{{x}}<br>"
                f"Value: %{{y:.2f}}<br>"
                f"<extra></extra>"
            )
        ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Normalized Value (Base = 100)",
        hovermode='x unified',
        height=550,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.01
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')

    return fig


def create_head_to_head_comparison(data_dict, etf_lookup, selected_for_comparison):
    """Create side-by-side comparison charts for selected ETFs."""
    if len(selected_for_comparison) < 2:
        st.warning("Please select at least 2 ETFs to compare")
        return

    # Create two columns for side-by-side comparison
    cols = st.columns(min(2, len(selected_for_comparison)))

    for i, symbol in enumerate(selected_for_comparison[:4]):  # Max 4 comparisons
        col_idx = i % 2
        with cols[col_idx]:
            if symbol in data_dict:
                df = data_dict[symbol]
                etf = etf_lookup[symbol]
                normalized = normalize_series(df)

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=normalized,
                    mode='lines',
                    name=symbol,
                    line=dict(color=THEME_COLORS.get(etf.theme, '#007acc'), width=3),
                    fill='tozeroy',
                    fillcolor=f"rgba{tuple(list(int(THEME_COLORS.get(etf.theme, '#007acc')[1:][i:i+2], 16) for i in (0, 2, 4)) + [0.1])}"
                ))

                # Calculate metrics
                pct_change = compute_percent_change(df)
                max_dd = compute_max_drawdown(df)

                fig.update_layout(
                    title=f"{symbol} - {etf.name[:30]}",
                    xaxis_title="Date",
                    yaxis_title="Normalized (Base=100)",
                    height=300,
                    showlegend=False
                )

                st.plotly_chart(fig, use_container_width=True)

                # Display key metrics
                metric_cols = st.columns(2)
                with metric_cols[0]:
                    st.metric("% Change", f"{pct_change:+.2f}%")
                with metric_cols[1]:
                    st.metric("Max Drawdown", f"{max_dd:.2f}%")


def render_enhanced_summary_table(metrics_df):
    """Render summary table with arrows and color coding."""
    display_df = metrics_df.copy()

    # Add arrows for direction
    display_df['Trend'] = display_df['% Change'].apply(
        lambda x: "📈" if x > 0 else "📉" if x < 0 else "➡️"
    )

    # Reorder columns to put Trend first
    cols = ['Trend', 'Symbol', 'Name', 'Theme', 'Region', '% Change', 'Max Drawdown']
    display_df = display_df[cols]

    # Format percentages
    display_df['% Change'] = display_df['% Change'].apply(lambda x: f"{x:+.2f}%")
    display_df['Max Drawdown'] = display_df['Max Drawdown'].apply(lambda x: f"{x:.2f}%")

    # Style the dataframe
    def highlight_performance(row):
        if '📈' in str(row['Trend']):
            return ['background-color: rgba(56, 206, 60, 0.1)'] * len(row)
        elif '📉' in str(row['Trend']):
            return ['background-color: rgba(220, 53, 69, 0.1)'] * len(row)
        return [''] * len(row)

    styled_df = display_df.style.apply(highlight_performance, axis=1)

    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        height=400
    )


def render_sector_analysis_page(provider, store, etf_configs, etf_lookup):
    """Render sector/theme analysis page."""
    st.title("🎯 Sector Analysis")
    st.markdown("*Deep dive into ETF performance by sector/theme*")

    # Group ETFs by theme
    themes = {}
    for etf in etf_configs:
        if etf.theme not in themes:
            themes[etf.theme] = []
        themes[etf.theme].append(etf)

    # Theme selector
    selected_theme = st.selectbox(
        "Select Sector/Theme to Analyze",
        options=sorted(themes.keys()),
        help="Choose a sector to see detailed breakdown"
    )

    # Date range for sector analysis
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=GLOBAL_START_DATE,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=GLOBAL_END_DATE,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE
        )

    if start_date > end_date:
        st.error("⚠️ Start date must be before end date")
        return

    st.markdown("---")

    # Get ETFs in selected theme
    theme_etfs = themes[selected_theme]
    st.subheader(f"📊 {selected_theme} ({len(theme_etfs)} ETFs)")

    # Display ETF list
    with st.expander("📋 ETFs in this sector", expanded=True):
        etf_info = []
        for etf in theme_etfs:
            etf_info.append({
                'Symbol': etf.symbol,
                'Name': etf.name,
                'Region': etf.region
            })
        st.dataframe(pd.DataFrame(etf_info), use_container_width=True, hide_index=True)

    # Load data for all ETFs in theme
    with st.spinner(f"Loading data for {selected_theme}..."):
        data_dict = {}
        for etf in theme_etfs:
            try:
                df = store.refresh(etf.symbol, GLOBAL_START_DATE, GLOBAL_END_DATE)
                mask = (df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)
                df_filtered = df[mask].copy()
                if not df_filtered.empty:
                    data_dict[etf.symbol] = df_filtered
            except Exception as e:
                st.warning(f"⚠️ Could not load data for {etf.symbol}: {str(e)}")

    if not data_dict:
        st.warning("⚠️ No data available for this sector")
        return

    # Create performance chart
    st.subheader("📈 Sector Performance Comparison")
    fig = go.Figure()

    for symbol, df in data_dict.items():
        normalized = normalize_series(df)
        etf = etf_lookup[symbol]

        fig.add_trace(go.Scatter(
            x=df['date'],
            y=normalized,
            mode='lines',
            name=symbol,
            line=dict(width=2),
            hovertemplate=(
                f"<b>{symbol}</b><br>"
                f"{etf.name}<br>"
                f"Date: %{{x}}<br>"
                f"Value: %{{y:.2f}}<br>"
                f"<extra></extra>"
            )
        ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Normalized Value (Base = 100)",
        hovermode='x unified',
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Sector statistics
    st.subheader("📊 Sector Statistics")

    metrics_data = []
    for symbol, df in data_dict.items():
        etf = etf_lookup[symbol]
        pct_change = compute_percent_change(df)
        max_dd = compute_max_drawdown(df)

        metrics_data.append({
            'Symbol': symbol,
            'Name': etf.name,
            'Region': etf.region,
            '% Change': pct_change,
            'Max Drawdown': max_dd,
            'Current Price': df['adj_close'].iloc[-1] if not df.empty else 0
        })

    metrics_df = pd.DataFrame(metrics_data).sort_values('% Change', ascending=False)

    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        avg_change = metrics_df['% Change'].mean()
        st.metric("Average Change", f"{avg_change:+.2f}%")
    with col2:
        best = metrics_df.iloc[0]
        st.metric("Top Performer", best['Symbol'], f"{best['% Change']:+.2f}%")
    with col3:
        worst = metrics_df.iloc[-1]
        st.metric("Worst Performer", worst['Symbol'], f"{worst['% Change']:+.2f}%")
    with col4:
        avg_dd = metrics_df['Max Drawdown'].mean()
        st.metric("Avg Drawdown", f"{avg_dd:.2f}%")

    # Detailed table
    st.markdown("**Detailed Metrics**")
    display_df = metrics_df.copy()
    display_df['% Change'] = display_df['% Change'].apply(lambda x: f"{x:+.2f}%")
    display_df['Max Drawdown'] = display_df['Max Drawdown'].apply(lambda x: f"{x:.2f}%")
    display_df['Current Price'] = display_df['Current Price'].apply(lambda x: f"${x:.2f}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_etf_deep_dive_page(provider, store, etf_configs, etf_lookup):
    """Render individual ETF deep dive page."""
    st.title("🔍 ETF Deep Dive")
    st.markdown("*Detailed analysis of individual ETF performance*")

    # ETF selector
    etf_symbols = [etf.symbol for etf in etf_configs]
    selected_symbol = st.selectbox(
        "Select ETF for Deep Dive",
        options=etf_symbols,
        format_func=lambda x: f"{x} - {etf_lookup[x].name}",
        help="Choose an ETF to see detailed analysis"
    )

    etf = etf_lookup[selected_symbol]

    # Display ETF info
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Symbol", etf.symbol)
    with col2:
        st.metric("Theme", etf.theme)
    with col3:
        st.metric("Region", etf.region)

    st.markdown(f"**Full Name:** {etf.name}")

    # Date range
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Analysis Start Date",
            value=GLOBAL_START_DATE,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE,
            key="dd_start"
        )
    with col2:
        end_date = st.date_input(
            "Analysis End Date",
            value=GLOBAL_END_DATE,
            min_value=GLOBAL_START_DATE,
            max_value=GLOBAL_END_DATE,
            key="dd_end"
        )

    if start_date > end_date:
        st.error("⚠️ Start date must be before end date")
        return

    # Load data
    with st.spinner(f"Loading detailed data for {selected_symbol}..."):
        try:
            df = store.refresh(selected_symbol, GLOBAL_START_DATE, GLOBAL_END_DATE)
            mask = (df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)
            df_filtered = df[mask].copy()

            if df_filtered.empty:
                st.warning("⚠️ No data available for selected date range")
                return

        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
            return

    # Calculate metrics
    pct_change = compute_percent_change(df_filtered)
    max_dd = compute_max_drawdown(df_filtered)
    normalized = normalize_series(df_filtered)

    # Key metrics
    st.subheader("📊 Key Performance Metrics")
    metric_cols = st.columns(5)

    with metric_cols[0]:
        st.metric("% Change", f"{pct_change:+.2f}%")
    with metric_cols[1]:
        st.metric("Max Drawdown", f"{max_dd:.2f}%")
    with metric_cols[2]:
        current_price = df_filtered['adj_close'].iloc[-1]
        st.metric("Current Price", f"${current_price:.2f}")
    with metric_cols[3]:
        start_price = df_filtered['adj_close'].iloc[0]
        st.metric("Start Price", f"${start_price:.2f}")
    with metric_cols[4]:
        avg_volume = df_filtered['volume'].mean()
        st.metric("Avg Volume", f"{avg_volume/1e6:.2f}M")

    # Price chart
    st.subheader("📈 Price History")
    fig_price = go.Figure()

    fig_price.add_trace(go.Scatter(
        x=df_filtered['date'],
        y=df_filtered['adj_close'],
        mode='lines',
        name='Adjusted Close',
        line=dict(color=THEME_COLORS.get(etf.theme, '#007acc'), width=2),
        fill='tozeroy',
        fillcolor=f"rgba(0, 122, 204, 0.1)"
    ))

    fig_price.update_layout(
        xaxis_title="Date",
        yaxis_title="Price ($)",
        height=400,
        showlegend=False,
        hovermode='x unified'
    )

    st.plotly_chart(fig_price, use_container_width=True)

    # Normalized performance
    st.subheader("📊 Normalized Performance")
    fig_norm = go.Figure()

    fig_norm.add_trace(go.Scatter(
        x=df_filtered['date'],
        y=normalized,
        mode='lines',
        name='Normalized',
        line=dict(color='#38ce3c', width=2)
    ))

    fig_norm.update_layout(
        xaxis_title="Date",
        yaxis_title="Normalized Value (Base = 100)",
        height=350,
        showlegend=False,
        hovermode='x unified'
    )

    st.plotly_chart(fig_norm, use_container_width=True)

    # Volume chart
    st.subheader("📊 Trading Volume")
    fig_volume = go.Figure()

    fig_volume.add_trace(go.Bar(
        x=df_filtered['date'],
        y=df_filtered['volume'],
        name='Volume',
        marker_color='#007acc'
    ))

    fig_volume.update_layout(
        xaxis_title="Date",
        yaxis_title="Volume",
        height=300,
        showlegend=False
    )

    st.plotly_chart(fig_volume, use_container_width=True)

    # Statistical summary
    st.subheader("📋 Statistical Summary")

    stats_data = {
        'Metric': ['Mean Price', 'Median Price', 'Std Dev', 'Min Price', 'Max Price', 'Total Volume'],
        'Value': [
            f"${df_filtered['adj_close'].mean():.2f}",
            f"${df_filtered['adj_close'].median():.2f}",
            f"${df_filtered['adj_close'].std():.2f}",
            f"${df_filtered['adj_close'].min():.2f}",
            f"${df_filtered['adj_close'].max():.2f}",
            f"{df_filtered['volume'].sum()/1e9:.2f}B"
        ]
    }

    st.dataframe(pd.DataFrame(stats_data), use_container_width=True, hide_index=True)


def render_dashboard_page(provider, store, etf_configs, etf_lookup):
    """Render main dashboard page (original functionality)."""
    st.title("📈 ETF Monitor Dashboard")
    st.markdown("*Track and visualize ETF performance with advanced analytics*")

    # Render sidebar and get selections
    selected_symbols, start_date, end_date = render_sidebar(etf_configs, etf_lookup)

    # Get display options from session state
    show_benchmark = st.session_state.get('show_benchmark', True)
    show_theme_colors = st.session_state.get('show_theme_colors', True)
    chart_style = st.session_state.get('chart_style', 'Lines')

    # Validate date range
    if start_date > end_date:
        st.error("⚠️ Error: Start date must be before end date")
        return

    if not selected_symbols:
        st.warning("⚠️ Please select at least one ETF to display")
        return

    # Fetch and process data
    with st.spinner(f"Loading data for {len(selected_symbols)} ETFs..."):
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
                    st.warning(f"⚠️ No data available for {symbol} in selected date range")
            except Exception as e:
                st.error(f"❌ Error loading {symbol}: {str(e)}")

    if not data_dict:
        st.warning("⚠️ No data available for selected ETFs")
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

    # ========== TABBED INTERFACE ==========
    tab1, tab2, tab3 = st.tabs(["📊 Overview", "⚖️ Head-to-Head", "📋 Summary"])

    # TAB 1: OVERVIEW - All ETFs
    with tab1:
        st.header("📊 Normalized Performance")
        st.markdown("*All selected ETFs rebased to 100 at the selected start date. Click legend items to show/hide.*")

        fig_overview = create_enhanced_line_chart(
            data_dict, etf_lookup, show_benchmark, show_theme_colors, chart_style
        )
        st.plotly_chart(fig_overview, use_container_width=True)

        # Summary metrics in columns
        st.subheader("Quick Stats")
        metric_cols = st.columns(4)

        with metric_cols[0]:
            avg_change = metrics_df['% Change'].mean()
            st.metric("Average Change", f"{avg_change:+.2f}%")

        with metric_cols[1]:
            best_performer = metrics_df.iloc[0]
            st.metric("Best Performer", best_performer['Symbol'], f"{best_performer['% Change']:+.2f}%")

        with metric_cols[2]:
            worst_performer = metrics_df.iloc[-1]
            st.metric("Worst Performer", worst_performer['Symbol'], f"{worst_performer['% Change']:+.2f}%")

        with metric_cols[3]:
            avg_dd = metrics_df['Max Drawdown'].mean()
            st.metric("Avg Max Drawdown", f"{avg_dd:.2f}%")

    # TAB 2: HEAD-TO-HEAD COMPARISON
    with tab2:
        st.header("⚖️ Head-to-Head Comparison")
        st.markdown("*Select up to 4 ETFs to compare side-by-side*")

        # ETF selection for comparison
        comparison_symbols = st.multiselect(
            "Select ETFs to compare (2-4 recommended)",
            options=selected_symbols,
            default=selected_symbols[:min(2, len(selected_symbols))],
            max_selections=4
        )

        if comparison_symbols:
            create_head_to_head_comparison(data_dict, etf_lookup, comparison_symbols)
        else:
            st.info("👆 Select ETFs above to start comparing")

    # TAB 3: SUMMARY TABLE & BAR CHART
    with tab3:
        st.header("📋 Summary Statistics")
        st.markdown("*Comprehensive performance metrics sorted by % change*")

        render_enhanced_summary_table(metrics_df)

        st.markdown("---")

        # Enhanced bar chart
        st.subheader("📊 Percentage Change Comparison")

        fig_bar = px.bar(
            metrics_df,
            x='Symbol',
            y='% Change',
            color='% Change',
            color_continuous_scale=['#dc3545', '#ffd700', '#38ce3c'],
            hover_data=['Name', 'Theme', 'Region'],
            labels={'% Change': 'Percentage Change (%)'},
            text='% Change'
        )

        fig_bar.update_traces(
            texttemplate='%{text:+.1f}%',
            textposition='outside'
        )

        fig_bar.update_layout(
            xaxis_title="ETF Symbol",
            yaxis_title="% Change",
            height=450,
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
        )

        fig_bar.update_xaxes(showgrid=False)
        fig_bar.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')

        st.plotly_chart(fig_bar, use_container_width=True)


def main():
    st.set_page_config(
        page_title="ETF Monitor Dashboard",
        page_icon="📈",
        layout="wide"
    )

    # Initialize data providers
    provider = YahooPriceProvider()
    store = PriceStore(CACHE_DIR, provider)

    # Load ETF configs
    etf_configs = get_all_etfs(CONFIG_PATH)
    etf_lookup = get_etf_lookup(CONFIG_PATH)

    # Page navigation in sidebar
    st.sidebar.title("📍 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["📊 Dashboard", "🎯 Sector Analysis", "🔍 ETF Deep Dive"],
        help="Navigate between different analysis views"
    )

    st.sidebar.markdown("---")

    # Render selected page
    if page == "📊 Dashboard":
        render_dashboard_page(provider, store, etf_configs, etf_lookup)
    elif page == "🎯 Sector Analysis":
        render_sector_analysis_page(provider, store, etf_configs, etf_lookup)
    elif page == "🔍 ETF Deep Dive":
        render_etf_deep_dive_page(provider, store, etf_configs, etf_lookup)


if __name__ == "__main__":
    main()
