#!/usr/bin/env python3
"""
Streamlit Dashboard for Market Data Analysis
Interactive visualization of SPY market data analysis results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Market Data Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .signal-buy {
        color: #00ff00;
        font-weight: bold;
    }
    .signal-sell {
        color: #ff0000;
        font-weight: bold;
    }
    .signal-neutral {
        color: #ffa500;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def load_data(csv_file, sample_size=1000):
    """Load and process market data."""
    try:
        # Initialize analyzers
        loader = CSVLoader()
        price_analyzer = PriceChangeAnalyzer()
        portfolio_analyzer = PortfolioAnalyzer(holdings=100)
        signal_analyzer = SignalAnalyzer(sma_short=20, sma_long=50)
        
        # Load data
        df = loader.load_csv(csv_file)
        
        if df.empty:
            st.error("No data loaded from CSV.")
            return None
            
        # Sample data if requested
        if sample_size > 0 and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42).sort_index()
            
        # Process data
        df = price_analyzer.compute_price_changes(df)
        df = price_analyzer.compute_moving_averages(df, periods=[5, 10, 20, 50, 200])
        df = price_analyzer.compute_volatility(df)
        df = price_analyzer.compute_technical_indicators(df)
        df = portfolio_analyzer.compute_portfolio_values(df)
        df = signal_analyzer.compute_signals(df)
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def create_price_chart(df):
    """Create interactive price chart with technical indicators."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=('Price & Moving Averages', 'Volume', 'RSI'),
        row_heights=[0.6, 0.2, 0.2]
    )
    
    # Price and moving averages
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='OHLC'
        ),
        row=1, col=1
    )
    
    # Moving averages
    for period in [20, 50]:
        if f'sma_{period}' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[f'sma_{period}'],
                    name=f'SMA {period}',
                    line=dict(width=2)
                ),
                row=1, col=1
            )
    
    # Volume
    colors = ['red' if close < open else 'green' 
              for close, open in zip(df['close'], df['open'])]
    
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['volume'],
            name='Volume',
            marker_color=colors,
            opacity=0.7
        ),
        row=2, col=1
    )
    
    # RSI
    if 'rsi' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['rsi'],
                name='RSI',
                line=dict(color='purple', width=2)
            ),
            row=3, col=1
        )
        
        # RSI overbought/oversold lines
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    fig.update_layout(
        title="SPY Price Analysis",
        xaxis_rangeslider_visible=False,
        height=800,
        showlegend=True
    )
    
    return fig

def create_portfolio_chart(df):
    """Create portfolio value and performance chart."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=('Portfolio Value', 'Cumulative Returns'),
        vertical_spacing=0.1
    )
    
    # Portfolio value
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['portfolio_value'],
            name='Portfolio Value',
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    
    # Cumulative returns
    if 'portfolio_cumulative_return' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['portfolio_cumulative_return'] * 100,
                name='Cumulative Return (%)',
                line=dict(color='green', width=2)
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title="Portfolio Performance",
        height=600,
        showlegend=True
    )
    
    return fig

def create_signals_chart(df):
    """Create signals visualization chart."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=('Price with Signals', 'Signal Strength'),
        vertical_spacing=0.1
    )
    
    # Price
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['close'],
            name='Close Price',
            line=dict(color='black', width=2)
        ),
        row=1, col=1
    )
    
    # Buy/Sell signals
    if 'combined_signal' in df.columns:
        buy_signals = df[df['combined_signal'] == 1]
        sell_signals = df[df['combined_signal'] == -1]
        
        if not buy_signals.empty:
            fig.add_trace(
                go.Scatter(
                    x=buy_signals.index,
                    y=buy_signals['close'],
                    mode='markers',
                    marker=dict(symbol='triangle-up', size=10, color='green'),
                    name='Buy Signal'
                ),
                row=1, col=1
            )
        
        if not sell_signals.empty:
            fig.add_trace(
                go.Scatter(
                    x=sell_signals.index,
                    y=sell_signals['close'],
                    mode='markers',
                    marker=dict(symbol='triangle-down', size=10, color='red'),
                    name='Sell Signal'
                ),
                row=1, col=1
            )
    
    # Signal strength
    if 'signal_strength' in df.columns:
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df['signal_strength'],
                name='Signal Strength',
                marker_color='orange',
                opacity=0.7
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title="Trading Signals",
        height=600,
        showlegend=True
    )
    
    return fig

def create_volatility_chart(df):
    """Create volatility analysis chart."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=('Price with Bollinger Bands', 'Volatility'),
        vertical_spacing=0.1
    )
    
    # Price
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['close'],
            name='Close Price',
            line=dict(color='black', width=2)
        ),
        row=1, col=1
    )
    
    # Bollinger Bands
    if all(col in df.columns for col in ['bb_upper', 'bb_lower', 'bb_middle']):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['bb_upper'],
                name='BB Upper',
                line=dict(color='red', width=1, dash='dash')
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['bb_lower'],
                name='BB Lower',
                line=dict(color='red', width=1, dash='dash'),
                fill='tonexty',
                fillcolor='rgba(255,0,0,0.1)'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['bb_middle'],
                name='BB Middle',
                line=dict(color='blue', width=1)
            ),
            row=1, col=1
        )
    
    # Volatility
    if 'volatility' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['volatility'] * 100,
                name='Volatility (%)',
                line=dict(color='purple', width=2)
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title="Volatility Analysis",
        height=600,
        showlegend=True
    )
    
    return fig

def main():
    """Main Streamlit application."""
    st.markdown('<h1 class="main-header">📈 Market Data Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # File upload or path input
    csv_file = st.sidebar.text_input(
        "CSV File Path",
        value="SPY_1min_20150620_to_20250617_full_utc.csv",
        help="Path to the SPY CSV file"
    )
    
    sample_size = st.sidebar.slider(
        "Sample Size",
        min_value=0,
        max_value=10000,
        value=1000,
        step=100,
        help="Number of rows to sample (0 for all data)"
    )
    
    holdings = st.sidebar.number_input(
        "Portfolio Holdings",
        min_value=1,
        max_value=10000,
        value=100,
        help="Number of shares for portfolio calculation"
    )
    
    # Load data
    if st.sidebar.button("Load Data", type="primary"):
        with st.spinner("Loading and processing data..."):
            df = load_data(csv_file, sample_size)
            
            if df is not None:
                st.session_state.df = df
                st.session_state.holdings = holdings
                st.success(f"Data loaded successfully! {len(df)} rows processed.")
            else:
                st.error("Failed to load data.")
    
    # Check if data is loaded
    if 'df' not in st.session_state:
        st.info("Please load data using the sidebar configuration.")
        return
    
    df = st.session_state.df
    holdings = st.session_state.holdings
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "📈 Price Analysis", 
        "💰 Portfolio", 
        "🎯 Signals", 
        "📋 Data Table"
    ])
    
    with tab1:
        st.header("Market Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Last Close",
                f"${df['close'].iloc[-1]:.2f}",
                f"{df['pct_change'].iloc[-1]*100:.2f}%"
            )
        
        with col2:
            portfolio_value = df['portfolio_value'].iloc[-1]
            portfolio_change = df['portfolio_value_change_pct'].iloc[-1]
            st.metric(
                "Portfolio Value",
                f"${portfolio_value:,.2f}",
                f"{portfolio_change*100:.2f}%"
            )
        
        with col3:
            total_return = df['cumulative_return'].iloc[-1]
            st.metric(
                "Total Return",
                f"{total_return*100:.2f}%"
            )
        
        with col4:
            volatility = df['volatility'].iloc[-1] if 'volatility' in df.columns else 0
            st.metric(
                "Volatility",
                f"{volatility*100:.2f}%"
            )
        
        # Current signals
        st.subheader("Current Signals")
        if 'combined_signal' in df.columns:
            current_signal = df['combined_signal'].iloc[-1]
            signal_text = "BUY" if current_signal == 1 else "SELL" if current_signal == -1 else "NEUTRAL"
            signal_class = "signal-buy" if current_signal == 1 else "signal-sell" if current_signal == -1 else "signal-neutral"
            st.markdown(f'<p class="{signal_class}">Overall Signal: {signal_text}</p>', unsafe_allow_html=True)
        
        # Data summary
        st.subheader("Data Summary")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Date Range:** {df.index.min().strftime('%Y-%m-%d %H:%M')} to {df.index.max().strftime('%Y-%m-%d %H:%M')}")
            st.write(f"**Total Bars:** {len(df):,}")
            st.write(f"**Price Range:** ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        
        with col2:
            st.write(f"**Average Volume:** {df['volume'].mean():,.0f}")
            st.write(f"**Max Volume:** {df['volume'].max():,.0f}")
            st.write(f"**Data Quality:** {((df.isnull().sum().sum() == 0) * 100):.1f}% complete")
    
    with tab2:
        st.header("Price Analysis")
        
        # Price chart
        price_fig = create_price_chart(df)
        st.plotly_chart(price_fig, use_container_width=True)
        
        # Volatility chart
        volatility_fig = create_volatility_chart(df)
        st.plotly_chart(volatility_fig, use_container_width=True)
    
    with tab3:
        st.header("Portfolio Analysis")
        
        # Portfolio chart
        portfolio_fig = create_portfolio_chart(df)
        st.plotly_chart(portfolio_fig, use_container_width=True)
        
        # Portfolio metrics
        st.subheader("Portfolio Metrics")
        
        if 'portfolio_cumulative_return' in df.columns:
            final_return = df['portfolio_cumulative_return'].iloc[-1]
            max_value = df['portfolio_value'].max()
            min_value = df['portfolio_value'].min()
            max_drawdown = (min_value - max_value) / max_value
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Return", f"{final_return*100:.2f}%")
            
            with col2:
                st.metric("Max Drawdown", f"{max_drawdown*100:.2f}%")
            
            with col3:
                if 'volatility' in df.columns:
                    vol = df['volatility'].mean()
                    st.metric("Avg Volatility", f"{vol*100:.2f}%")
    
    with tab4:
        st.header("Trading Signals")
        
        # Signals chart
        signals_fig = create_signals_chart(df)
        st.plotly_chart(signals_fig, use_container_width=True)
        
        # Signal summary
        st.subheader("Signal Summary")
        
        if 'combined_signal' in df.columns:
            signal_counts = df['combined_signal'].value_counts()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                buy_count = signal_counts.get(1, 0)
                st.metric("Buy Signals", buy_count)
            
            with col2:
                sell_count = signal_counts.get(-1, 0)
                st.metric("Sell Signals", sell_count)
            
            with col3:
                neutral_count = signal_counts.get(0, 0)
                st.metric("Neutral Signals", neutral_count)
        
        # Individual signal analysis
        st.subheader("Individual Signal Analysis")
        
        signal_columns = [col for col in df.columns if col.endswith('_signal') and col != 'combined_signal']
        
        if signal_columns:
            signal_df = df[signal_columns].describe()
            st.dataframe(signal_df)
    
    with tab5:
        st.header("Raw Data")
        
        # Data table
        st.subheader("Market Data Table")
        
        # Column selection
        available_columns = df.columns.tolist()
        selected_columns = st.multiselect(
            "Select columns to display",
            available_columns,
            default=['close', 'volume', 'pct_change', 'sma_20', 'sma_50', 'rsi', 'combined_signal']
        )
        
        if selected_columns:
            display_df = df[selected_columns]
            st.dataframe(display_df, use_container_width=True)
        
        # Download button
        csv_data = df.to_csv()
        st.download_button(
            label="Download Full Dataset as CSV",
            data=csv_data,
            file_name="market_analysis_data.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
