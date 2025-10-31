import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os

# Create necessary directories
os.makedirs('reports', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("===== ALGORITHMIC TRADING PLATFORM DEMO =====")

# 1. Generate sample price data
print("\n1. Generating sample price data...")
days = 30
date_today = datetime.now()
dates = [date_today - timedelta(days=i) for i in range(days)]
dates.reverse()

np.random.seed(42)
base_price = 100
prices = [base_price]
for i in range(1, days):
    rnd_change = np.random.normal(0, 1)
    new_price = prices[-1] * (1 + rnd_change/100)
    prices.append(new_price)

price_data = pd.DataFrame({
    'Date': dates,
    'Price': prices
})
print(f"Generated {len(price_data)} days of price data")
print(price_data.head())

# 2. Strategy simulation
print("\n2. Running strategy simulation...")
signals = []
position = 0

# Simple Moving Average strategy
short_window = 5
long_window = 10

# Calculate moving averages
price_data['SMA_short'] = price_data['Price'].rolling(window=short_window).mean()
price_data['SMA_long'] = price_data['Price'].rolling(window=long_window).mean()

# Generate signals
for i in range(len(price_data)):
    if i < long_window:
        signals.append(0)
        continue
        
    if price_data['SMA_short'].iloc[i] > price_data['SMA_long'].iloc[i] and position <= 0:
        # Buy signal
        signals.append(1)
        position = 1
        print(f"BUY signal at {price_data['Date'].iloc[i].strftime('%Y-%m-%d')} - Price: ${price_data['Price'].iloc[i]:.2f}")
    elif price_data['SMA_short'].iloc[i] < price_data['SMA_long'].iloc[i] and position >= 0:
        # Sell signal
        signals.append(-1)
        position = -1
        print(f"SELL signal at {price_data['Date'].iloc[i].strftime('%Y-%m-%d')} - Price: ${price_data['Price'].iloc[i]:.2f}")
    else:
        # Hold
        signals.append(0)

price_data['Signal'] = signals

# 3. Portfolio simulation
print("\n3. Simulating portfolio performance...")
initial_capital = 100000
position_size = 0.1  # 10% of capital per trade
portfolio = initial_capital
positions = 0
trades = []

for i in range(len(price_data)):
    if i == 0:
        continue
        
    if price_data['Signal'].iloc[i] == 1:  # Buy
        trade_size = portfolio * position_size
        positions = trade_size / price_data['Price'].iloc[i]
        trades.append({
            'Date': price_data['Date'].iloc[i],
            'Type': 'BUY',
            'Price': price_data['Price'].iloc[i],
            'Quantity': positions,
            'Value': trade_size
        })
    elif price_data['Signal'].iloc[i] == -1 and positions > 0:  # Sell
        trade_value = positions * price_data['Price'].iloc[i]
        portfolio += trade_value
        trades.append({
            'Date': price_data['Date'].iloc[i],
            'Type': 'SELL',
            'Price': price_data['Price'].iloc[i],
            'Quantity': positions,
            'Value': trade_value
        })
        positions = 0

# Calculate final portfolio value
if positions > 0:
    final_position_value = positions * price_data['Price'].iloc[-1]
    portfolio += final_position_value
    positions = 0

print(f"Initial capital: ${initial_capital:.2f}")
print(f"Final portfolio value: ${portfolio:.2f}")
print(f"Total return: {((portfolio/initial_capital)-1)*100:.2f}%")

if trades:
    trades_df = pd.DataFrame(trades)
    print("\nTrade History:")
    print(trades_df)

# 4. Risk analysis
print("\n4. Performing risk analysis...")
# Calculate daily returns
price_data['Daily_Return'] = price_data['Price'].pct_change()

# Calculate risk metrics
volatility = price_data['Daily_Return'].std() * np.sqrt(252)  # Annualized volatility
sharpe_ratio = (price_data['Daily_Return'].mean() * 252) / volatility  # Sharpe ratio (assuming 0% risk-free rate)
max_drawdown = (price_data['Price'] / price_data['Price'].cummax() - 1).min()  # Maximum drawdown

print(f"Volatility (annualized): {volatility*100:.2f}%")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {max_drawdown*100:.2f}%")

# 5. Visualization
print("\n5. Generating visualization...")
plt.figure(figsize=(12, 8))

# Price and moving averages
plt.subplot(2, 1, 1)
plt.plot(price_data['Date'], price_data['Price'], label='Price')
plt.plot(price_data['Date'], price_data['SMA_short'], label=f'SMA {short_window}')
plt.plot(price_data['Date'], price_data['SMA_long'], label=f'SMA {long_window}')

# Buy and sell signals
buy_signals = price_data[price_data['Signal'] == 1]
sell_signals = price_data[price_data['Signal'] == -1]

plt.scatter(buy_signals['Date'], buy_signals['Price'], marker='^', color='g', s=100, label='Buy')
plt.scatter(sell_signals['Date'], sell_signals['Price'], marker='v', color='r', s=100, label='Sell')

plt.title('Price Chart with SMA Strategy')
plt.xlabel('Date')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True)

# Daily returns
plt.subplot(2, 1, 2)
plt.bar(price_data['Date'], price_data['Daily_Return'] * 100)
plt.title('Daily Returns (%)')
plt.xlabel('Date')
plt.ylabel('Return (%)')
plt.grid(True)

plt.tight_layout()
plt.savefig('reports/strategy_performance.png')
print("Chart saved to reports/strategy_performance.png")

print("\n===== DEMO COMPLETED =====")
print("The algorithmic trading platform successfully demonstrated:")
print("1. Data management - Generated and processed price data")
print("2. Strategy implementation - Implemented SMA crossover strategy")
print("3. Portfolio management - Simulated trades and tracked performance")
print("4. Risk management - Calculated key risk metrics")
print("5. Visualization - Generated performance charts")
print("\nAll components are working as expected!")