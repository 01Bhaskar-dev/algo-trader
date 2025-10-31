"""
Portfolio Manager for tracking positions, P&L, and risk management
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from decimal import Decimal, ROUND_HALF_UP

from config import config
from src.utils import get_logger, trading_logger
from src.brokers.base_broker import BaseBroker, Position, Order

@dataclass
class PortfolioMetrics:
    """Portfolio performance metrics"""
    total_value: float = 0.0
    total_pnl: float = 0.0
    daily_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    total_investment: float = 0.0
    available_margin: float = 0.0
    used_margin: float = 0.0
    margin_utilization: float = 0.0
    
    # Risk metrics
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    
    # Position metrics
    long_positions: int = 0
    short_positions: int = 0
    total_positions: int = 0
    
    # Performance over time
    returns_1d: float = 0.0
    returns_7d: float = 0.0
    returns_30d: float = 0.0
    returns_ytd: float = 0.0

@dataclass
class Trade:
    """Individual trade record"""
    symbol: str
    action: str  # BUY/SELL
    quantity: int
    price: float
    timestamp: datetime
    order_id: str
    strategy: str
    commission: float = 0.0
    taxes: float = 0.0
    net_amount: float = 0.0
    
    def __post_init__(self):
        if self.net_amount == 0.0:
            self.net_amount = (self.quantity * self.price) + self.commission + self.taxes

@dataclass
class PositionSummary:
    """Summary of a position across multiple trades"""
    symbol: str
    net_quantity: int = 0
    average_price: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    total_investment: float = 0.0
    trades: List[Trade] = field(default_factory=list)
    
    @property
    def market_value(self) -> float:
        """Current market value of the position"""
        return abs(self.net_quantity) * self.current_price
    
    @property
    def pnl_percentage(self) -> float:
        """P&L as percentage of investment"""
        if self.total_investment == 0:
            return 0.0
        return (self.unrealized_pnl / self.total_investment) * 100

class PortfolioManager:
    """Manages portfolio positions, P&L tracking, and risk management"""
    
    def __init__(self, broker: BaseBroker):
        self.broker = broker
        self.logger = get_logger(__name__)
        
        # Portfolio data
        self.positions: Dict[str, PositionSummary] = {}
        self.trades: List[Trade] = []
        self.daily_pnl_history: List[Tuple[datetime, float]] = []
        
        # Risk management
        self.max_position_size = config.risk.max_position_size
        self.max_daily_loss = config.risk.max_daily_loss
        self.max_portfolio_risk = config.risk.max_portfolio_risk
        
        # Performance tracking
        self.initial_capital = 0.0
        self.peak_portfolio_value = 0.0
        self.last_update = datetime.now()
        
        # Cache for performance
        self._metrics_cache: Optional[PortfolioMetrics] = None
        self._cache_timestamp = datetime.now()
        self._cache_duration = timedelta(seconds=30)  # Cache for 30 seconds
    
    async def initialize(self):
        """Initialize portfolio with current broker positions"""
        try:
            # Get current positions from broker
            broker_positions = await self.broker.get_positions()
            
            # Get account balance
            balance = await self.broker.get_balance()
            self.initial_capital = balance.get('total', 0.0)
            
            # Initialize positions
            for pos in broker_positions:
                if pos.quantity != 0:
                    position_summary = PositionSummary(
                        symbol=pos.symbol,
                        net_quantity=pos.quantity,
                        average_price=pos.average_price,
                        current_price=pos.ltp,
                        unrealized_pnl=pos.pnl,
                        total_investment=abs(pos.quantity) * pos.average_price
                    )
                    self.positions[pos.symbol] = position_summary
            
            self.logger.info(f"Portfolio initialized with {len(self.positions)} positions")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize portfolio: {e}")
            raise
    
    async def update_position(self, trade: Trade):
        """Update position based on a new trade"""
        try:
            symbol = trade.symbol
            
            # Add trade to history
            self.trades.append(trade)
            
            # Update position summary
            if symbol not in self.positions:
                self.positions[symbol] = PositionSummary(symbol=symbol)
            
            position = self.positions[symbol]
            position.trades.append(trade)
            
            # Calculate new average price and quantity
            if trade.action.upper() == 'BUY':
                new_quantity = position.net_quantity + trade.quantity
                if new_quantity != 0:
                    total_cost = (position.net_quantity * position.average_price) + (trade.quantity * trade.price)
                    position.average_price = total_cost / new_quantity
                position.net_quantity = new_quantity
                position.total_investment += trade.quantity * trade.price
                
            elif trade.action.upper() == 'SELL':
                # Calculate realized P&L for the sold quantity
                if position.net_quantity > 0:
                    sold_quantity = min(trade.quantity, position.net_quantity)
                    realized_pnl = sold_quantity * (trade.price - position.average_price)
                    position.realized_pnl += realized_pnl
                    
                    # Update position
                    position.net_quantity -= trade.quantity
                    if position.net_quantity < 0:
                        # Short position
                        position.average_price = trade.price
                    
                    position.total_investment = max(0, position.total_investment - (sold_quantity * position.average_price))
            
            # Remove position if quantity is zero
            if position.net_quantity == 0:
                del self.positions[symbol]
            
            # Log the trade
            trading_logger.log_trade({
                'symbol': trade.symbol,
                'action': trade.action,
                'quantity': trade.quantity,
                'price': trade.price,
                'strategy': trade.strategy,
                'order_id': trade.order_id
            })
            
            # Clear metrics cache
            self._metrics_cache = None
            
        except Exception as e:
            self.logger.error(f"Failed to update position for {trade.symbol}: {e}")
            raise
    
    async def update_market_prices(self):
        """Update current market prices for all positions"""
        try:
            if not self.positions:
                return
            
            symbols = list(self.positions.keys())
            
            # Get current prices from broker
            for symbol in symbols:
                try:
                    ltp_data = await self.broker.get_ltp([symbol])
                    if symbol in ltp_data:
                        current_price = ltp_data[symbol]['last_price']
                        position = self.positions[symbol]
                        position.current_price = current_price
                        
                        # Calculate unrealized P&L
                        if position.net_quantity != 0:
                            position.unrealized_pnl = position.net_quantity * (current_price - position.average_price)
                
                except Exception as e:
                    self.logger.warning(f"Failed to update price for {symbol}: {e}")
            
            # Clear metrics cache
            self._metrics_cache = None
            
        except Exception as e:
            self.logger.error(f"Failed to update market prices: {e}")
    
    async def get_portfolio_metrics(self, force_refresh: bool = False) -> PortfolioMetrics:
        """Get comprehensive portfolio metrics"""
        try:
            # Check cache
            if (not force_refresh and 
                self._metrics_cache and 
                datetime.now() - self._cache_timestamp < self._cache_duration):
                return self._metrics_cache
            
            # Update market prices first
            await self.update_market_prices()
            
            # Calculate metrics
            metrics = PortfolioMetrics()
            
            # Position metrics
            total_unrealized_pnl = 0.0
            total_realized_pnl = 0.0
            total_investment = 0.0
            total_market_value = 0.0
            
            long_positions = 0
            short_positions = 0
            
            for position in self.positions.values():
                total_unrealized_pnl += position.unrealized_pnl
                total_realized_pnl += position.realized_pnl
                total_investment += position.total_investment
                total_market_value += position.market_value
                
                if position.net_quantity > 0:
                    long_positions += 1
                elif position.net_quantity < 0:
                    short_positions += 1
            
            # Get account balance
            balance = await self.broker.get_balance()
            available_margin = balance.get('available_margin', 0.0)
            used_margin = balance.get('used_margin', 0.0)
            
            # Update metrics
            metrics.total_value = total_market_value + available_margin
            metrics.total_pnl = total_unrealized_pnl + total_realized_pnl
            metrics.unrealized_pnl = total_unrealized_pnl
            metrics.realized_pnl = total_realized_pnl
            metrics.total_investment = total_investment
            metrics.available_margin = available_margin
            metrics.used_margin = used_margin
            
            if available_margin + used_margin > 0:
                metrics.margin_utilization = (used_margin / (available_margin + used_margin)) * 100
            
            metrics.long_positions = long_positions
            metrics.short_positions = short_positions
            metrics.total_positions = long_positions + short_positions
            
            # Calculate daily P&L
            today = datetime.now().date()
            daily_trades = [t for t in self.trades if t.timestamp.date() == today]
            metrics.daily_pnl = sum(t.net_amount for t in daily_trades if t.action.upper() == 'SELL') - \
                               sum(t.net_amount for t in daily_trades if t.action.upper() == 'BUY')
            
            # Calculate performance metrics
            if self.initial_capital > 0:
                total_return = (metrics.total_value - self.initial_capital) / self.initial_capital
                metrics.returns_ytd = total_return * 100
            
            # Update peak value and max drawdown
            if metrics.total_value > self.peak_portfolio_value:
                self.peak_portfolio_value = metrics.total_value
            
            if self.peak_portfolio_value > 0:
                current_drawdown = (self.peak_portfolio_value - metrics.total_value) / self.peak_portfolio_value
                metrics.max_drawdown = max(metrics.max_drawdown, current_drawdown * 100)
            
            # Calculate win rate
            if len(self.trades) > 0:
                profitable_trades = sum(1 for t in self.trades if t.net_amount > 0)
                metrics.win_rate = (profitable_trades / len(self.trades)) * 100
            
            # Cache the metrics
            self._metrics_cache = metrics
            self._cache_timestamp = datetime.now()
            
            # Log P&L update
            trading_logger.log_pnl({
                'total_pnl': metrics.total_pnl,
                'daily_pnl': metrics.daily_pnl,
                'unrealized_pnl': metrics.unrealized_pnl
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Failed to calculate portfolio metrics: {e}")
            return PortfolioMetrics()
    
    def check_risk_limits(self, symbol: str, quantity: int, price: float) -> Tuple[bool, str]:
        """Check if a trade violates risk limits"""
        try:
            # Check position size limit
            position_value = abs(quantity) * price
            if position_value > self.max_position_size:
                return False, f"Position size ₹{position_value:,.0f} exceeds limit ₹{self.max_position_size:,.0f}"
            
            # Check daily loss limit
            current_metrics = self._metrics_cache or PortfolioMetrics()
            if current_metrics.daily_pnl < -self.max_daily_loss:
                return False, f"Daily loss ₹{abs(current_metrics.daily_pnl):,.0f} exceeds limit ₹{self.max_daily_loss:,.0f}"
            
            # Check portfolio risk (margin utilization)
            if current_metrics.margin_utilization > self.max_portfolio_risk:
                return False, f"Margin utilization {current_metrics.margin_utilization:.1f}% exceeds limit {self.max_portfolio_risk:.1f}%"
            
            return True, "Risk check passed"
            
        except Exception as e:
            self.logger.error(f"Risk check failed: {e}")
            return False, f"Risk check error: {e}"
    
    def get_position_summary(self, symbol: str) -> Optional[PositionSummary]:
        """Get position summary for a specific symbol"""
        return self.positions.get(symbol)
    
    def get_all_positions(self) -> Dict[str, PositionSummary]:
        """Get all current positions"""
        return self.positions.copy()
    
    def get_trade_history(self, symbol: Optional[str] = None, days: int = 30) -> List[Trade]:
        """Get trade history, optionally filtered by symbol and time period"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        filtered_trades = [
            t for t in self.trades 
            if t.timestamp >= cutoff_date and (symbol is None or t.symbol == symbol)
        ]
        
        return sorted(filtered_trades, key=lambda x: x.timestamp, reverse=True)
    
    async def close_all_positions(self, reason: str = "Manual close"):
        """Close all open positions (emergency function)"""
        try:
            self.logger.warning(f"Closing all positions: {reason}")
            
            for symbol, position in self.positions.items():
                if position.net_quantity != 0:
                    # Determine action (opposite of current position)
                    action = "SELL" if position.net_quantity > 0 else "BUY"
                    quantity = abs(position.net_quantity)
                    
                    try:
                        # Place market order to close position
                        order_params = {
                            'symbol': symbol,
                            'action': action,
                            'quantity': quantity,
                            'order_type': 'MARKET',
                            'product': 'MIS'  # Intraday
                        }
                        
                        order_id = await self.broker.place_order(order_params)
                        self.logger.info(f"Placed close order for {symbol}: {order_id}")
                        
                    except Exception as e:
                        self.logger.error(f"Failed to close position for {symbol}: {e}")
            
            trading_logger.log_risk_event({
                'event_type': 'CLOSE_ALL_POSITIONS',
                'details': reason
            })
            
        except Exception as e:
            self.logger.error(f"Failed to close all positions: {e}")
            raise