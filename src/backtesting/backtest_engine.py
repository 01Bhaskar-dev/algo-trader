"""
Comprehensive Backtesting Engine for Algorithmic Trading Platform
Supports 2+ years of data, advanced performance metrics, and strategy comparison
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
import json
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

from ..strategies.base_strategy import BaseStrategy, Signal
from ..portfolio.portfolio_manager import PortfolioManager, Trade
from ..data.data_manager import DataManager
from ..utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class BacktestConfig:
    """Backtesting configuration"""
    start_date: datetime
    end_date: datetime
    initial_capital: float = 100000.0
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005   # 0.05%
    max_positions: int = 10
    position_size: float = 0.1  # 10% of capital per position
    risk_free_rate: float = 0.06  # 6% annual
    benchmark_symbol: str = "NIFTY50"
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class BacktestResult:
    """Comprehensive backtest results"""
    strategy_name: str
    config: BacktestConfig
    
    # Basic metrics
    total_return: float
    annual_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    
    # Risk metrics
    var_95: float  # Value at Risk 95%
    cvar_95: float  # Conditional VaR 95%
    beta: float
    alpha: float
    
    # Time-based metrics
    best_month: float
    worst_month: float
    positive_months: int
    total_months: int
    
    # Portfolio metrics
    final_portfolio_value: float
    peak_portfolio_value: float
    
    # Detailed data
    portfolio_history: pd.DataFrame
    trades_history: List[Trade]
    monthly_returns: pd.Series
    drawdown_series: pd.Series
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        # Convert non-serializable objects
        result['portfolio_history'] = self.portfolio_history.to_dict()
        result['trades_history'] = [trade.__dict__ for trade in self.trades_history]
        result['monthly_returns'] = self.monthly_returns.to_dict()
        result['drawdown_series'] = self.drawdown_series.to_dict()
        result['config'] = self.config.to_dict()
        return result

class PerformanceAnalyzer:
    """Advanced performance analysis utilities"""
    
    @staticmethod
    def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.06) -> float:
        """Calculate Sharpe ratio"""
        if returns.std() == 0:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * excess_returns.mean() / returns.std()
    
    @staticmethod
    def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.06) -> float:
        """Calculate Sortino ratio (downside deviation)"""
        excess_returns = returns - risk_free_rate / 252
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
        
        return np.sqrt(252) * excess_returns.mean() / downside_returns.std()
    
    @staticmethod
    def calculate_max_drawdown(portfolio_values: pd.Series) -> Tuple[float, pd.Series]:
        """Calculate maximum drawdown and drawdown series"""
        peak = portfolio_values.expanding().max()
        drawdown = (portfolio_values - peak) / peak
        max_dd = drawdown.min()
        return abs(max_dd), drawdown
    
    @staticmethod
    def calculate_calmar_ratio(annual_return: float, max_drawdown: float) -> float:
        """Calculate Calmar ratio"""
        if max_drawdown == 0:
            return 0.0
        return annual_return / max_drawdown
    
    @staticmethod
    def calculate_var_cvar(returns: pd.Series, confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate Value at Risk and Conditional VaR"""
        if len(returns) == 0:
            return 0.0, 0.0
        
        var = np.percentile(returns, (1 - confidence) * 100)
        cvar = returns[returns <= var].mean()
        return abs(var), abs(cvar)
    
    @staticmethod
    def calculate_beta_alpha(portfolio_returns: pd.Series, benchmark_returns: pd.Series, 
                           risk_free_rate: float = 0.06) -> Tuple[float, float]:
        """Calculate beta and alpha vs benchmark"""
        if len(portfolio_returns) != len(benchmark_returns) or benchmark_returns.std() == 0:
            return 0.0, 0.0
        
        # Align series
        aligned_data = pd.DataFrame({
            'portfolio': portfolio_returns,
            'benchmark': benchmark_returns
        }).dropna()
        
        if len(aligned_data) < 2:
            return 0.0, 0.0
        
        covariance = np.cov(aligned_data['portfolio'], aligned_data['benchmark'])[0][1]
        benchmark_variance = aligned_data['benchmark'].var()
        
        beta = covariance / benchmark_variance if benchmark_variance != 0 else 0.0
        
        # Calculate alpha
        rf_daily = risk_free_rate / 252
        portfolio_excess = aligned_data['portfolio'].mean() - rf_daily
        benchmark_excess = aligned_data['benchmark'].mean() - rf_daily
        alpha = portfolio_excess - beta * benchmark_excess
        
        return beta, alpha * 252  # Annualize alpha

class BacktestEngine:
    """Main backtesting engine"""
    
    def __init__(self, data_manager: DataManager):
        self.data_manager = data_manager
        self.analyzer = PerformanceAnalyzer()
        
    def run_backtest(self, strategy: BaseStrategy, symbols: List[str], 
                    config: BacktestConfig) -> BacktestResult:
        """Run comprehensive backtest"""
        logger.info(f"Starting backtest for {strategy.__class__.__name__}")
        logger.info(f"Period: {config.start_date} to {config.end_date}")
        logger.info(f"Symbols: {symbols}")
        
        # Initialize portfolio manager
        portfolio_manager = PortfolioManager(
            initial_capital=config.initial_capital,
            max_positions=config.max_positions,
            commission=config.commission
        )
        
        # Get historical data for all symbols
        all_data = {}
        for symbol in symbols:
            data = self.data_manager.get_historical_data(
                symbol, config.start_date, config.end_date, '1d'
            )
            if not data.empty:
                all_data[symbol] = data
            else:
                logger.warning(f"No data available for {symbol}")
        
        if not all_data:
            raise ValueError("No data available for any symbols")
        
        # Get benchmark data
        benchmark_data = self.data_manager.get_historical_data(
            config.benchmark_symbol, config.start_date, config.end_date, '1d'
        )
        
        # Initialize strategy
        strategy.reset()
        
        # Portfolio tracking
        portfolio_history = []
        trades_history = []
        
        # Get all unique dates
        all_dates = set()
        for data in all_data.values():
            all_dates.update(data.index)
        all_dates = sorted(all_dates)
        
        logger.info(f"Processing {len(all_dates)} trading days")
        
        # Main backtesting loop
        for i, current_date in enumerate(all_dates):
            # Update portfolio with current prices
            current_prices = {}
            for symbol, data in all_data.items():
                if current_date in data.index:
                    current_prices[symbol] = data.loc[current_date, 'close']
            
            portfolio_manager.update_market_prices(current_prices)
            
            # Generate signals for each symbol
            for symbol in symbols:
                if symbol not in all_data:
                    continue
                
                symbol_data = all_data[symbol]
                if current_date not in symbol_data.index:
                    continue
                
                # Get historical data up to current date
                historical_data = symbol_data[symbol_data.index <= current_date]
                
                if len(historical_data) < strategy.get_required_data_length():
                    continue
                
                # Generate signal
                signal = strategy.generate_signal(historical_data, symbol)
                
                if signal and signal.action != 'hold':
                    # Calculate position size
                    current_price = historical_data.iloc[-1]['close']
                    portfolio_value = portfolio_manager.get_portfolio_value()
                    
                    if signal.action == 'buy':
                        max_investment = portfolio_value * config.position_size
                        quantity = int(max_investment / current_price)
                        
                        if quantity > 0 and portfolio_manager.can_add_position():
                            # Apply slippage
                            execution_price = current_price * (1 + config.slippage)
                            
                            trade = Trade(
                                symbol=symbol,
                                action='buy',
                                quantity=quantity,
                                price=execution_price,
                                timestamp=current_date,
                                commission=execution_price * quantity * config.commission
                            )
                            
                            portfolio_manager.update_position(trade)
                            trades_history.append(trade)
                            
                            logger.debug(f"BUY: {symbol} x{quantity} @ {execution_price:.2f}")
                    
                    elif signal.action == 'sell':
                        position = portfolio_manager.positions.get(symbol)
                        if position and position.quantity > 0:
                            # Apply slippage
                            execution_price = current_price * (1 - config.slippage)
                            
                            trade = Trade(
                                symbol=symbol,
                                action='sell',
                                quantity=position.quantity,
                                price=execution_price,
                                timestamp=current_date,
                                commission=execution_price * position.quantity * config.commission
                            )
                            
                            portfolio_manager.update_position(trade)
                            trades_history.append(trade)
                            
                            logger.debug(f"SELL: {symbol} x{position.quantity} @ {execution_price:.2f}")
            
            # Record portfolio state
            metrics = portfolio_manager.get_portfolio_metrics()
            portfolio_history.append({
                'date': current_date,
                'portfolio_value': metrics.total_value,
                'cash': metrics.cash,
                'positions_value': metrics.positions_value,
                'unrealized_pnl': metrics.unrealized_pnl,
                'realized_pnl': metrics.realized_pnl,
                'total_pnl': metrics.total_pnl
            })
            
            # Progress logging
            if i % 50 == 0:
                progress = (i / len(all_dates)) * 100
                logger.info(f"Progress: {progress:.1f}% - Portfolio: ${metrics.total_value:,.2f}")
        
        # Convert to DataFrame
        portfolio_df = pd.DataFrame(portfolio_history)
        portfolio_df.set_index('date', inplace=True)
        
        # Calculate performance metrics
        result = self._calculate_performance_metrics(
            strategy.__class__.__name__,
            config,
            portfolio_df,
            trades_history,
            benchmark_data
        )
        
        logger.info(f"Backtest completed. Total return: {result.total_return:.2%}")
        logger.info(f"Sharpe ratio: {result.sharpe_ratio:.2f}")
        logger.info(f"Max drawdown: {result.max_drawdown:.2%}")
        
        return result
    
    def _calculate_performance_metrics(self, strategy_name: str, config: BacktestConfig,
                                     portfolio_df: pd.DataFrame, trades_history: List[Trade],
                                     benchmark_data: pd.DataFrame) -> BacktestResult:
        """Calculate comprehensive performance metrics"""
        
        # Basic calculations
        initial_value = config.initial_capital
        final_value = portfolio_df['portfolio_value'].iloc[-1]
        total_return = (final_value - initial_value) / initial_value
        
        # Calculate returns
        portfolio_df['returns'] = portfolio_df['portfolio_value'].pct_change().fillna(0)
        
        # Time period calculations
        start_date = portfolio_df.index[0]
        end_date = portfolio_df.index[-1]
        days = (end_date - start_date).days
        years = days / 365.25
        
        # Annual return
        annual_return = (final_value / initial_value) ** (1 / years) - 1 if years > 0 else 0
        
        # Volatility
        volatility = portfolio_df['returns'].std() * np.sqrt(252)
        
        # Sharpe ratio
        sharpe_ratio = self.analyzer.calculate_sharpe_ratio(
            portfolio_df['returns'], config.risk_free_rate
        )
        
        # Sortino ratio
        sortino_ratio = self.analyzer.calculate_sortino_ratio(
            portfolio_df['returns'], config.risk_free_rate
        )
        
        # Drawdown analysis
        max_drawdown, drawdown_series = self.analyzer.calculate_max_drawdown(
            portfolio_df['portfolio_value']
        )
        
        # Calmar ratio
        calmar_ratio = self.analyzer.calculate_calmar_ratio(annual_return, max_drawdown)
        
        # Trade statistics
        winning_trades = len([t for t in trades_history if t.action == 'sell' and 
                            self._calculate_trade_pnl(t, trades_history) > 0])
        losing_trades = len([t for t in trades_history if t.action == 'sell' and 
                           self._calculate_trade_pnl(t, trades_history) <= 0])
        total_trades = winning_trades + losing_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Calculate average win/loss
        trade_pnls = []
        for trade in trades_history:
            if trade.action == 'sell':
                pnl = self._calculate_trade_pnl(trade, trades_history)
                trade_pnls.append(pnl)
        
        wins = [pnl for pnl in trade_pnls if pnl > 0]
        losses = [pnl for pnl in trade_pnls if pnl <= 0]
        
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        
        # Risk metrics
        var_95, cvar_95 = self.analyzer.calculate_var_cvar(portfolio_df['returns'])
        
        # Beta and Alpha vs benchmark
        beta, alpha = 0.0, 0.0
        if not benchmark_data.empty:
            benchmark_returns = benchmark_data['close'].pct_change().fillna(0)
            # Align dates
            common_dates = portfolio_df.index.intersection(benchmark_returns.index)
            if len(common_dates) > 1:
                portfolio_aligned = portfolio_df.loc[common_dates, 'returns']
                benchmark_aligned = benchmark_returns.loc[common_dates]
                beta, alpha = self.analyzer.calculate_beta_alpha(
                    portfolio_aligned, benchmark_aligned, config.risk_free_rate
                )
        
        # Monthly analysis
        portfolio_df['month'] = portfolio_df.index.to_period('M')
        monthly_returns = portfolio_df.groupby('month')['returns'].sum()
        
        best_month = monthly_returns.max()
        worst_month = monthly_returns.min()
        positive_months = (monthly_returns > 0).sum()
        total_months = len(monthly_returns)
        
        # Peak portfolio value
        peak_portfolio_value = portfolio_df['portfolio_value'].max()
        
        return BacktestResult(
            strategy_name=strategy_name,
            config=config,
            total_return=total_return,
            annual_return=annual_return,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown=max_drawdown,
            calmar_ratio=calmar_ratio,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            var_95=var_95,
            cvar_95=cvar_95,
            beta=beta,
            alpha=alpha,
            best_month=best_month,
            worst_month=worst_month,
            positive_months=positive_months,
            total_months=total_months,
            final_portfolio_value=final_value,
            peak_portfolio_value=peak_portfolio_value,
            portfolio_history=portfolio_df,
            trades_history=trades_history,
            monthly_returns=monthly_returns,
            drawdown_series=drawdown_series
        )
    
    def _calculate_trade_pnl(self, sell_trade: Trade, all_trades: List[Trade]) -> float:
        """Calculate P&L for a completed trade"""
        # Find corresponding buy trade
        buy_trades = [t for t in all_trades if 
                     t.symbol == sell_trade.symbol and 
                     t.action == 'buy' and 
                     t.timestamp <= sell_trade.timestamp]
        
        if not buy_trades:
            return 0.0
        
        # Use FIFO (First In, First Out)
        buy_trade = buy_trades[-1]  # Most recent buy
        
        # Calculate P&L
        buy_value = buy_trade.price * sell_trade.quantity
        sell_value = sell_trade.price * sell_trade.quantity
        commissions = buy_trade.commission + sell_trade.commission
        
        return sell_value - buy_value - commissions
    
    def compare_strategies(self, strategies: List[BaseStrategy], symbols: List[str],
                          config: BacktestConfig) -> Dict[str, BacktestResult]:
        """Compare multiple strategies"""
        logger.info(f"Comparing {len(strategies)} strategies")
        
        results = {}
        
        for strategy in strategies:
            try:
                result = self.run_backtest(strategy, symbols, config)
                results[strategy.__class__.__name__] = result
            except Exception as e:
                logger.error(f"Error backtesting {strategy.__class__.__name__}: {e}")
        
        return results
    
    def generate_comparison_report(self, results: Dict[str, BacktestResult]) -> pd.DataFrame:
        """Generate strategy comparison report"""
        comparison_data = []
        
        for strategy_name, result in results.items():
            comparison_data.append({
                'Strategy': strategy_name,
                'Total Return': f"{result.total_return:.2%}",
                'Annual Return': f"{result.annual_return:.2%}",
                'Volatility': f"{result.volatility:.2%}",
                'Sharpe Ratio': f"{result.sharpe_ratio:.2f}",
                'Max Drawdown': f"{result.max_drawdown:.2%}",
                'Win Rate': f"{result.win_rate:.2%}",
                'Total Trades': result.total_trades,
                'Profit Factor': f"{result.profit_factor:.2f}",
                'Final Value': f"${result.final_portfolio_value:,.2f}"
            })
        
        return pd.DataFrame(comparison_data)
    
    def save_results(self, results: Union[BacktestResult, Dict[str, BacktestResult]], 
                    filepath: str):
        """Save backtest results to file"""
        if isinstance(results, BacktestResult):
            data = results.to_dict()
        else:
            data = {name: result.to_dict() for name, result in results.items()}
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str) -> Dict[str, Any]:
        """Load backtest results from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        logger.info(f"Results loaded from {filepath}")
        return data