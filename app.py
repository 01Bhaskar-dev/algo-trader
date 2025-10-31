import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime

# Set page configuration
st.set_page_config(
    page_title="Algorithmic Trading Platform",
    page_icon="📈",
    layout="wide"
)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Dashboard", "Strategies", "Backtesting", "Portfolio", "Risk Management", "Reports"]
)

# Header
st.title("Algorithmic Trading Platform")
st.markdown("---")

# Mock data generation
def generate_price_data(days=30):
    np.random.seed(42)
    date_today = datetime.datetime.now()
    dates = [date_today - datetime.timedelta(days=i) for i in range(days)]
    dates.reverse()
    
    base_price = 100
    prices = [base_price]
    for i in range(1, days):
        rnd_change = np.random.normal(0, 1)
        new_price = prices[-1] * (1 + rnd_change/100)
        prices.append(new_price)
    
    return pd.DataFrame({
        'Date': dates,
        'Price': prices
    })

def generate_portfolio_data():
    return {
        'Total Value': '$125,430.25',
        'Daily P&L': '+$1,245.30 (+0.98%)',
        'Weekly P&L': '+$3,245.30 (+2.65%)',
        'Monthly P&L': '+$7,430.25 (+6.12%)',
        'Open Positions': 8,
        'Risk Level': 'Moderate'
    }

def generate_strategy_performance():
    strategies = ['MACD', 'RSI', 'SMA', 'VWAP', 'SuperTrend']
    returns = [12.5, 8.7, 15.2, 10.1, 14.3]
    sharpe = [1.2, 0.9, 1.5, 1.1, 1.3]
    drawdown = [8.2, 6.5, 10.1, 7.2, 9.5]
    
    return pd.DataFrame({
        'Strategy': strategies,
        'Return (%)': returns,
        'Sharpe Ratio': sharpe,
        'Max Drawdown (%)': drawdown
    })

# Dashboard page
if page == "Dashboard":
    # Portfolio summary
    st.header("Portfolio Summary")
    portfolio_data = generate_portfolio_data()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Portfolio Value", portfolio_data['Total Value'], portfolio_data['Daily P&L'])
    with col2:
        st.metric("Weekly Performance", portfolio_data['Weekly P&L'])
    with col3:
        st.metric("Monthly Performance", portfolio_data['Monthly P&L'])
    
    # Price chart
    st.header("Market Overview")
    price_data = generate_price_data(30)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(price_data['Date'], price_data['Price'])
    ax.set_title('Asset Price (Last 30 Days)')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price ($)')
    ax.grid(True)
    st.pyplot(fig)
    
    # Strategy performance
    st.header("Strategy Performance")
    strategy_data = generate_strategy_performance()
    st.dataframe(strategy_data, use_container_width=True)

# Strategies page
elif page == "Strategies":
    st.header("Trading Strategies")
    
    st.subheader("Available Strategies")
    strategies = {
        "MACD": "Moving Average Convergence Divergence strategy using EMA crossovers",
        "RSI": "Relative Strength Index strategy for overbought/oversold conditions",
        "SMA": "Simple Moving Average crossover strategy",
        "VWAP": "Volume Weighted Average Price strategy",
        "SuperTrend": "Trend-following indicator based on ATR"
    }
    
    for name, desc in strategies.items():
        st.write(f"**{name}**: {desc}")
    
    st.subheader("Strategy Configuration")
    selected_strategy = st.selectbox("Select Strategy", list(strategies.keys()))
    
    col1, col2 = st.columns(2)
    with col1:
        if selected_strategy == "MACD":
            st.number_input("Fast Period", 8, 20, 12)
            st.number_input("Slow Period", 21, 30, 26)
            st.number_input("Signal Period", 5, 15, 9)
        elif selected_strategy == "RSI":
            st.number_input("RSI Period", 7, 21, 14)
            st.number_input("Overbought Level", 70, 90, 70)
            st.number_input("Oversold Level", 10, 30, 30)
        elif selected_strategy == "SMA":
            st.number_input("Fast SMA", 5, 50, 20)
            st.number_input("Slow SMA", 51, 200, 50)
    
    with col2:
        st.selectbox("Risk Level", ["Low", "Medium", "High"])
        st.number_input("Position Size (%)", 1, 100, 10)
        st.selectbox("Time Frame", ["1m", "5m", "15m", "30m", "1h", "4h", "1d"])
    
    st.button("Save Strategy Configuration")

# Backtesting page
elif page == "Backtesting":
    st.header("Backtesting Engine")
    
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("Select Strategy", ["MACD", "RSI", "SMA", "VWAP", "SuperTrend"])
        st.date_input("Start Date", datetime.date(2023, 1, 1))
        st.date_input("End Date", datetime.date.today())
    
    with col2:
        st.selectbox("Symbol", ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"])
        st.selectbox("Timeframe", ["1m", "5m", "15m", "30m", "1h", "4h", "1d"])
        st.number_input("Initial Capital", 10000, 1000000, 100000)
    
    st.button("Run Backtest")
    
    # Mock backtest results
    st.subheader("Backtest Results")
    
    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    with metrics_col1:
        st.metric("Total Return", "+15.7%")
    with metrics_col2:
        st.metric("Sharpe Ratio", "1.34")
    with metrics_col3:
        st.metric("Max Drawdown", "-8.2%")
    with metrics_col4:
        st.metric("Win Rate", "62.5%")
    
    # Mock equity curve
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    equity = [100000]
    for i in range(1, len(dates)):
        change = np.random.normal(0.05, 0.8)
        equity.append(equity[-1] * (1 + change/100))
    
    equity_data = pd.DataFrame({
        'Date': dates,
        'Equity': equity
    })
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(equity_data['Date'], equity_data['Equity'])
    ax.set_title('Equity Curve')
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.grid(True)
    st.pyplot(fig)

# Portfolio page
elif page == "Portfolio":
    st.header("Portfolio Management")
    
    # Mock portfolio holdings
    holdings = pd.DataFrame({
        'Symbol': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA'],
        'Quantity': [100, 50, 20, 15, 30],
        'Entry Price': [150.25, 280.50, 2100.75, 3200.30, 180.40],
        'Current Price': [165.30, 290.20, 2150.60, 3180.50, 195.70],
        'P&L': [1505.00, 485.00, 997.00, -297.00, 459.00],
        'P&L %': [10.02, 3.46, 2.37, -0.62, 8.48]
    })
    
    holdings['P&L'] = holdings['P&L'].map('${:,.2f}'.format)
    holdings['P&L %'] = holdings['P&L %'].map('{:,.2f}%'.format)
    holdings['Entry Price'] = holdings['Entry Price'].map('${:,.2f}'.format)
    holdings['Current Price'] = holdings['Current Price'].map('${:,.2f}'.format)
    
    st.dataframe(holdings, use_container_width=True)
    
    # Asset allocation
    st.subheader("Asset Allocation")
    
    allocation = pd.DataFrame({
        'Asset': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA'],
        'Allocation': [25, 20, 15, 30, 10]
    })
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(allocation['Allocation'], labels=allocation['Asset'], autopct='%1.1f%%')
    ax.set_title('Portfolio Allocation')
    st.pyplot(fig)

# Risk Management page
elif page == "Risk Management":
    st.header("Risk Management")
    
    # Risk metrics
    st.subheader("Portfolio Risk Metrics")
    
    risk_metrics = pd.DataFrame({
        'Metric': ['Value at Risk (VaR)', 'Expected Shortfall', 'Beta', 'Portfolio Volatility', 'Sharpe Ratio', 'Sortino Ratio'],
        'Value': ['$3,245.30 (2.59%)', '$4,120.50 (3.28%)', '1.05', '12.4%', '1.34', '1.52'],
        'Description': [
            '95% confidence, 1-day horizon',
            '95% confidence, 1-day horizon',
            'Relative to S&P 500',
            'Annualized standard deviation',
            'Risk-adjusted return (Rf=2%)',
            'Downside risk-adjusted return'
        ]
    })
    
    st.dataframe(risk_metrics, use_container_width=True)
    
    # Correlation matrix
    st.subheader("Asset Correlation Matrix")
    
    np.random.seed(42)
    corr_matrix = np.random.rand(5, 5)
    for i in range(5):
        corr_matrix[i, i] = 1.0
    
    # Make it symmetric
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    
    assets = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    corr_df = pd.DataFrame(corr_matrix, columns=assets, index=assets)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_df, cmap='coolwarm')
    
    # Show all ticks and label them
    ax.set_xticks(np.arange(len(assets)))
    ax.set_yticks(np.arange(len(assets)))
    ax.set_xticklabels(assets)
    ax.set_yticklabels(assets)
    
    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Loop over data dimensions and create text annotations
    for i in range(len(assets)):
        for j in range(len(assets)):
            text = ax.text(j, i, f"{corr_df.iloc[i, j]:.2f}",
                          ha="center", va="center", color="black")
    
    ax.set_title("Asset Correlation Matrix")
    fig.tight_layout()
    st.pyplot(fig)

# Reports page
elif page == "Reports":
    st.header("Reports")
    
    report_type = st.selectbox("Report Type", ["Daily", "Weekly", "Monthly", "Custom"])
    
    if report_type == "Custom":
        col1, col2 = st.columns(2)
        with col1:
            st.date_input("Start Date", datetime.date(2023, 1, 1))
        with col2:
            st.date_input("End Date", datetime.date.today())
    
    report_format = st.selectbox("Report Format", ["PDF", "PNG"])
    include_sections = st.multiselect(
        "Include Sections",
        ["Portfolio Summary", "Trade History", "Performance Metrics", "Risk Metrics", "Charts"],
        ["Portfolio Summary", "Performance Metrics", "Charts"]
    )
    
    st.button("Generate Report")
    
    # Mock report preview
    st.subheader("Report Preview")
    
    st.info("Report will include the following sections: " + ", ".join(include_sections))
    
    # Sample performance chart for the report
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='W')
    performance = [100]
    for i in range(1, len(dates)):
        change = np.random.normal(0.1, 0.5)
        performance.append(performance[-1] * (1 + change/100))
    
    benchmark = [100]
    for i in range(1, len(dates)):
        change = np.random.normal(0.08, 0.4)
        benchmark.append(benchmark[-1] * (1 + change/100))
    
    perf_data = pd.DataFrame({
        'Date': dates,
        'Strategy': performance,
        'Benchmark': benchmark
    })
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(perf_data['Date'], perf_data['Strategy'], label='Strategy')
    ax.plot(perf_data['Date'], perf_data['Benchmark'], label='Benchmark')
    ax.set_title('Performance Comparison')
    ax.set_xlabel('Date')
    ax.set_ylabel('Value (normalized)')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)