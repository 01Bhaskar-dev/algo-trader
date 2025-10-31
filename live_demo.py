import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime, timedelta
import os

# Create necessary directories
os.makedirs('reports', exist_ok=True)
os.makedirs('data', exist_ok=True)

# Set page configuration
st.set_page_config(
    page_title="Algorithmic Trading Platform - Live Demo",
    page_icon="📈",
    layout="wide"
)

# Header
st.title("Algorithmic Trading Platform - Live Demo")
st.markdown("---")

# Sidebar for configuration
st.sidebar.title("Demo Configuration")
symbol = st.sidebar.selectbox("Select Symbol", ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "BAJFINANCE", "BHARTIARTL", "HINDUNILVR", "ADANIENT"])
strategy = st.sidebar.selectbox("Select Strategy", ["SMA Crossover", "RSI", "MACD"])
initial_capital = st.sidebar.number_input("Initial Capital (₹)", 100000, 10000000, 1000000)
position_size = st.sidebar.slider("Position Size (%)", 1, 100, 10) / 100

# Initialize session state
if 'price_data' not in st.session_state:
    # Generate initial price data
    days = 30
    date_today = datetime.now()
    dates = [date_today - timedelta(days=i) for i in range(days)]
    dates.reverse()
    
    np.random.seed(42)
    # Higher base price for Indian stocks
    base_price = 1500
    prices = [base_price]
    for i in range(1, days):
        rnd_change = np.random.normal(0, 1)
        new_price = prices[-1] * (1 + rnd_change/100)
        prices.append(new_price)
    
    st.session_state.price_data = pd.DataFrame({
        'Date': dates,
        'Price': prices
    })
    
    # Initialize portfolio
    st.session_state.portfolio = initial_capital
    st.session_state.positions = 0
    st.session_state.trades = []
    st.session_state.equity_curve = [initial_capital]
    st.session_state.equity_dates = [dates[0]]

# Function to update price data with new tick
def update_price_data():
    last_price = st.session_state.price_data['Price'].iloc[-1]
    last_date = st.session_state.price_data['Date'].iloc[-1]
    
    # Generate new price tick
    rnd_change = np.random.normal(0, 0.5)
    new_price = last_price * (1 + rnd_change/100)
    new_date = last_date + timedelta(minutes=15)
    
    # Add new data point
    new_row = pd.DataFrame({'Date': [new_date], 'Price': [new_price]})
    st.session_state.price_data = pd.concat([st.session_state.price_data, new_row], ignore_index=True)
    
    # Keep only the last 100 data points
    if len(st.session_state.price_data) > 100:
        st.session_state.price_data = st.session_state.price_data.iloc[-100:]
    
    return new_price, new_date

# Function to calculate strategy signals
def calculate_signals():
    df = st.session_state.price_data.copy()
    
    if strategy == "SMA Crossover":
        # Calculate moving averages
        short_window = 5
        long_window = 20
        df['SMA_short'] = df['Price'].rolling(window=short_window).mean()
        df['SMA_long'] = df['Price'].rolling(window=long_window).mean()
        
        # Generate signals
        df['Signal'] = 0
        df.loc[df['SMA_short'] > df['SMA_long'], 'Signal'] = 1
        df.loc[df['SMA_short'] < df['SMA_long'], 'Signal'] = -1
        
    elif strategy == "RSI":
        # Calculate RSI
        window = 14
        delta = df['Price'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Generate signals
        df['Signal'] = 0
        df.loc[df['RSI'] < 30, 'Signal'] = 1  # Oversold - Buy
        df.loc[df['RSI'] > 70, 'Signal'] = -1  # Overbought - Sell
        
    elif strategy == "MACD":
        # Calculate MACD
        ema12 = df['Price'].ewm(span=12, adjust=False).mean()
        ema26 = df['Price'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema12 - ema26
        df['Signal_line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Generate signals
        df['Signal'] = 0
        df.loc[df['MACD'] > df['Signal_line'], 'Signal'] = 1
        df.loc[df['MACD'] < df['Signal_line'], 'Signal'] = -1
    
    return df

# Function to update portfolio
def update_portfolio(df, current_price, current_date):
    current_signal = df['Signal'].iloc[-1]
    prev_signal = df['Signal'].iloc[-2] if len(df) > 1 else 0
    
    # Only trade on signal changes
    if current_signal != prev_signal:
        if current_signal == 1 and st.session_state.positions == 0:  # Buy signal
            trade_size = st.session_state.portfolio * position_size
            st.session_state.positions = trade_size / current_price
            st.session_state.portfolio -= trade_size
            
            st.session_state.trades.append({
                'Date': current_date,
                'Type': 'BUY',
                'Price': current_price,
                'Quantity': st.session_state.positions,
                'Value': trade_size
            })
            
        elif current_signal == -1 and st.session_state.positions > 0:  # Sell signal
            trade_value = st.session_state.positions * current_price
            st.session_state.portfolio += trade_value
            
            st.session_state.trades.append({
                'Date': current_date,
                'Type': 'SELL',
                'Price': current_price,
                'Quantity': st.session_state.positions,
                'Value': trade_value
            })
            
            st.session_state.positions = 0
    
    # Calculate current equity
    position_value = st.session_state.positions * current_price
    total_equity = st.session_state.portfolio + position_value
    
    st.session_state.equity_curve.append(total_equity)
    st.session_state.equity_dates.append(current_date)
    
    # Keep only the last 100 data points for equity curve
    if len(st.session_state.equity_curve) > 100:
        st.session_state.equity_curve = st.session_state.equity_curve[-100:]
        st.session_state.equity_dates = st.session_state.equity_dates[-100:]
    
    return total_equity

# Create placeholders for live updates
price_chart = st.empty()
metrics_container = st.empty()
portfolio_chart = st.empty()
trade_history = st.empty()

# Start button
start_demo = st.button("Start Live Demo")

if start_demo:
    # Run the live demo
    for i in range(50):  # Simulate 50 ticks
        # Update price data
        current_price, current_date = update_price_data()
        
        # Calculate signals
        df_with_signals = calculate_signals()
        
        # Update portfolio
        current_equity = update_portfolio(df_with_signals, current_price, current_date)
        
        # Update price chart
        with price_chart.container():
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot price
            ax.plot(df_with_signals['Date'], df_with_signals['Price'], label='Price')
            
            # Plot strategy-specific indicators
            if strategy == "SMA Crossover":
                ax.plot(df_with_signals['Date'], df_with_signals['SMA_short'], label='SMA (short)')
                ax.plot(df_with_signals['Date'], df_with_signals['SMA_long'], label='SMA (long)')
            elif strategy == "RSI":
                ax2 = ax.twinx()
                ax2.plot(df_with_signals['Date'], df_with_signals['RSI'], 'r-', label='RSI')
                ax2.axhline(y=30, color='g', linestyle='--')
                ax2.axhline(y=70, color='r', linestyle='--')
                ax2.set_ylim(0, 100)
                ax2.set_ylabel('RSI')
            elif strategy == "MACD":
                ax2 = ax.twinx()
                ax2.plot(df_with_signals['Date'], df_with_signals['MACD'], 'r-', label='MACD')
                ax2.plot(df_with_signals['Date'], df_with_signals['Signal_line'], 'b-', label='Signal Line')
                ax2.set_ylabel('MACD')
            
            # Plot buy/sell signals
            buy_signals = df_with_signals[df_with_signals['Signal'] == 1]
            sell_signals = df_with_signals[df_with_signals['Signal'] == -1]
            
            ax.scatter(buy_signals['Date'], buy_signals['Price'], marker='^', color='g', s=100, label='Buy Signal')
            ax.scatter(sell_signals['Date'], sell_signals['Price'], marker='v', color='r', s=100, label='Sell Signal')
            
            ax.set_title(f'{symbol} Price Chart - {strategy} Strategy')
            ax.set_xlabel('Date')
            ax.set_ylabel('Price (₹)')
            ax.legend(loc='upper left')
            ax.grid(True)
            
            st.pyplot(fig)
        
        # Update metrics
        with metrics_container.container():
            col1, col2, col3, col4 = st.columns(4)
            
            # Calculate returns
            initial_price = st.session_state.price_data['Price'].iloc[0]
            price_return = (current_price / initial_price - 1) * 100
            
            initial_equity = initial_capital
            equity_return = (current_equity / initial_equity - 1) * 100
            
            # Calculate alpha (strategy return - market return)
            alpha = equity_return - price_return
            
            with col1:
                st.metric("Current Price", f"₹{current_price:.2f}", f"{price_return:.2f}%")
            with col2:
                st.metric("Portfolio Value", f"₹{current_equity:.2f}", f"{equity_return:.2f}%")
            with col3:
                st.metric("Alpha", f"{alpha:.2f}%")
            with col4:
                if st.session_state.positions > 0:
                    st.metric("Position", f"{st.session_state.positions:.2f} shares", "LONG")
                else:
                    st.metric("Position", "0 shares", "CASH")
        
        # Update portfolio chart
        with portfolio_chart.container():
            fig, ax = plt.subplots(figsize=(10, 4))
            
            # Plot equity curve
            ax.plot(st.session_state.equity_dates, st.session_state.equity_curve)
            
            ax.set_title('Portfolio Equity Curve')
            ax.set_xlabel('Date')
            ax.set_ylabel('Equity (₹)')
            ax.grid(True)
            
            st.pyplot(fig)
        
        # Update trade history
        with trade_history.container():
            st.subheader("Trade History")
            if st.session_state.trades:
                trades_df = pd.DataFrame(st.session_state.trades)
                trades_df['Date'] = trades_df['Date'].dt.strftime('%Y-%m-%d %H:%M')
                trades_df['Price'] = trades_df['Price'].map('₹{:.2f}'.format)
                trades_df['Value'] = trades_df['Value'].map('₹{:.2f}'.format)
                st.dataframe(trades_df)
            else:
                st.info("No trades executed yet")
        
        # Pause to simulate real-time updates
        time.sleep(0.5)

# Final summary if demo has run
if start_demo:
    st.markdown("---")
    st.subheader("Demo Summary")
    
    # Calculate performance metrics
    returns = np.diff(st.session_state.equity_curve) / st.session_state.equity_curve[:-1]
    
    # Annualized return (assuming daily data)
    annual_return = np.mean(returns) * 252 * 100
    
    # Volatility
    volatility = np.std(returns) * np.sqrt(252) * 100
    
    # Sharpe ratio (assuming 0% risk-free rate)
    sharpe_ratio = annual_return / volatility if volatility > 0 else 0
    
    # Maximum drawdown
    cumulative = np.array(st.session_state.equity_curve)
    max_drawdown = ((cumulative / np.maximum.accumulate(cumulative)) - 1).min() * 100
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Annual Return", f"{annual_return:.2f}%")
    with col2:
        st.metric("Volatility", f"{volatility:.2f}%")
    with col3:
        st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
    with col4:
        st.metric("Max Drawdown", f"{max_drawdown:.2f}%")
    
    st.success("Live demo completed successfully! The algorithmic trading platform demonstrated real-time trading with the selected strategy.")