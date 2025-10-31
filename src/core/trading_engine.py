"""
Core Trading Engine - Heart of the Algorithmic Trading Platform
"""
import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, time
import pandas as pd
from dataclasses import dataclass
from enum import Enum

from config import config, TradingMode
from src.brokers.broker_factory import BrokerFactory
from src.strategies.strategy_manager import StrategyManager
from src.risk.risk_manager import RiskManager
from src.portfolio.portfolio_manager import PortfolioManager
from src.notifications.telegram_bot import TelegramBot
from src.data.market_data import MarketDataManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

class EngineState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"

@dataclass
class TradeSignal:
    symbol: str
    action: str  # BUY, SELL, HOLD
    quantity: int
    price: float
    strategy: str
    confidence: float
    timestamp: datetime
    metadata: Dict[str, Any] = None

class TradingEngine:
    """
    Production-grade trading engine with comprehensive features:
    - Multi-broker support (Upstox + Zerodha)
    - Real-time strategy execution
    - Risk management
    - Portfolio tracking
    - Live notifications
    """
    
    def __init__(self):
        self.state = EngineState.STOPPED
        self.broker = None
        self.strategy_manager = StrategyManager()
        self.risk_manager = RiskManager()
        self.portfolio_manager = PortfolioManager()
        self.market_data = MarketDataManager()
        self.telegram_bot = TelegramBot() if config.TELEGRAM.enabled else None
        
        # Trading session data
        self.active_positions = {}
        self.pending_orders = {}
        self.daily_pnl = 0.0
        self.total_trades = 0
        
        # Performance metrics
        self.metrics = {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0
        }
        
        logger.info(f"Trading Engine initialized in {config.TRADING_MODE.value} mode")
    
    async def initialize(self) -> bool:
        """Initialize all components"""
        try:
            self.state = EngineState.STARTING
            logger.info("Initializing Trading Engine...")
            
            # Initialize broker connection
            self.broker = BrokerFactory.create_broker()
            if not await self.broker.connect():
                raise Exception("Failed to connect to broker")
            
            # Initialize market data
            await self.market_data.initialize()
            
            # Initialize portfolio manager
            await self.portfolio_manager.initialize(self.broker)
            
            # Load active strategies
            self.strategy_manager.load_strategies()
            
            # Send startup notification
            if self.telegram_bot:
                await self.telegram_bot.send_message(
                    f"🚀 Trading Engine Started\n"
                    f"Mode: {config.TRADING_MODE.value.upper()}\n"
                    f"Broker: {self.broker.name}\n"
                    f"Strategies: {len(self.strategy_manager.active_strategies)}"
                )
            
            logger.info("Trading Engine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize trading engine: {e}")
            self.state = EngineState.ERROR
            return False
    
    async def start(self):
        """Start the trading engine"""
        if not await self.initialize():
            return False
        
        self.state = EngineState.RUNNING
        logger.info("Trading Engine started")
        
        # Start main trading loop
        await self._main_trading_loop()
    
    async def stop(self):
        """Stop the trading engine gracefully"""
        logger.info("Stopping Trading Engine...")
        self.state = EngineState.STOPPING
        
        # Close all positions if in live mode
        if config.TRADING_MODE == TradingMode.LIVE:
            await self._close_all_positions()
        
        # Disconnect broker
        if self.broker:
            await self.broker.disconnect()
        
        # Send shutdown notification
        if self.telegram_bot:
            await self.telegram_bot.send_message(
                f"🛑 Trading Engine Stopped\n"
                f"Session P&L: ₹{self.daily_pnl:.2f}\n"
                f"Total Trades: {self.total_trades}"
            )
        
        self.state = EngineState.STOPPED
        logger.info("Trading Engine stopped")
    
    async def _main_trading_loop(self):
        """Main trading loop - heart of the engine"""
        logger.info("Starting main trading loop")
        
        while self.state == EngineState.RUNNING:
            try:
                # Check if market is open
                if not self._is_market_open():
                    await asyncio.sleep(60)  # Check every minute
                    continue
                
                # Get market data for all symbols
                market_data = await self.market_data.get_live_data()
                
                # Generate signals from all strategies
                signals = await self._generate_signals(market_data)
                
                # Process each signal
                for signal in signals:
                    await self._process_signal(signal)
                
                # Update portfolio and risk metrics
                await self._update_metrics()
                
                # Sleep before next iteration
                await asyncio.sleep(1)  # 1-second intervals for live trading
                
            except Exception as e:
                logger.error(f"Error in main trading loop: {e}")
                await asyncio.sleep(5)  # Wait before retrying
    
    async def _generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        """Generate trading signals from all active strategies"""
        signals = []
        
        for strategy in self.strategy_manager.active_strategies:
            try:
                strategy_signals = await strategy.generate_signals(market_data)
                signals.extend(strategy_signals)
            except Exception as e:
                logger.error(f"Error generating signals for {strategy.name}: {e}")
        
        return signals
    
    async def _process_signal(self, signal: TradeSignal):
        """Process a trading signal with risk management"""
        try:
            # Risk management check
            if not self.risk_manager.validate_signal(signal, self.portfolio_manager):
                logger.warning(f"Signal rejected by risk manager: {signal.symbol} {signal.action}")
                return
            
            # Calculate position size
            position_size = self.risk_manager.calculate_position_size(
                signal, self.portfolio_manager.get_available_capital()
            )
            
            if position_size <= 0:
                return
            
            # Execute trade
            order_result = await self._execute_trade(signal, position_size)
            
            if order_result:
                # Update portfolio
                await self.portfolio_manager.update_position(signal.symbol, signal.action, position_size, signal.price)
                
                # Send notification
                if self.telegram_bot:
                    await self._send_trade_notification(signal, order_result)
                
                # Update metrics
                self.total_trades += 1
                
                logger.info(f"Trade executed: {signal.symbol} {signal.action} {position_size} @ {signal.price}")
            
        except Exception as e:
            logger.error(f"Error processing signal: {e}")
    
    async def _execute_trade(self, signal: TradeSignal, quantity: int) -> Optional[Dict]:
        """Execute trade through broker"""
        try:
            if config.TRADING_MODE == TradingMode.PAPER:
                # Paper trading - simulate execution
                return {
                    "order_id": f"PAPER_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    "status": "COMPLETE",
                    "price": signal.price,
                    "quantity": quantity
                }
            
            elif config.TRADING_MODE == TradingMode.LIVE:
                # Live trading - actual execution
                order_params = {
                    "symbol": signal.symbol,
                    "action": signal.action,
                    "quantity": quantity,
                    "order_type": "MARKET",
                    "price": signal.price
                }
                
                return await self.broker.place_order(order_params)
            
        except Exception as e:
            logger.error(f"Failed to execute trade: {e}")
            return None
    
    async def _send_trade_notification(self, signal: TradeSignal, order_result: Dict):
        """Send trade notification via Telegram"""
        message = (
            f"📊 TRADE EXECUTED\n"
            f"Symbol: {signal.symbol}\n"
            f"Action: {signal.action}\n"
            f"Quantity: {order_result['quantity']}\n"
            f"Price: ₹{order_result['price']:.2f}\n"
            f"Strategy: {signal.strategy}\n"
            f"Confidence: {signal.confidence:.2%}\n"
            f"Order ID: {order_result['order_id']}"
        )
        
        await self.telegram_bot.send_message(message)
    
    async def _update_metrics(self):
        """Update performance metrics"""
        try:
            # Get current portfolio value
            portfolio_value = await self.portfolio_manager.get_total_value()
            
            # Calculate daily P&L
            self.daily_pnl = portfolio_value - config.BACKTEST_CONFIG["initial_capital"]
            
            # Update other metrics
            self.metrics["total_pnl"] = self.daily_pnl
            
            # Check for risk limits
            if abs(self.daily_pnl) > config.RISK.max_daily_loss:
                logger.warning(f"Daily loss limit exceeded: {self.daily_pnl}")
                if self.telegram_bot:
                    await self.telegram_bot.send_message(
                        f"⚠️ RISK ALERT\nDaily loss limit exceeded: ₹{self.daily_pnl:.2f}"
                    )
            
        except Exception as e:
            logger.error(f"Error updating metrics: {e}")
    
    def _is_market_open(self) -> bool:
        """Check if market is currently open"""
        now = datetime.now()
        current_time = now.time()
        
        # Market hours: 9:15 AM to 3:30 PM IST
        market_start = time(9, 15)
        market_end = time(15, 30)
        
        # Check if it's a weekday and within market hours
        is_weekday = now.weekday() < 5  # Monday = 0, Sunday = 6
        is_market_hours = market_start <= current_time <= market_end
        
        return is_weekday and is_market_hours
    
    async def _close_all_positions(self):
        """Close all open positions"""
        try:
            positions = await self.portfolio_manager.get_open_positions()
            
            for position in positions:
                # Create exit signal
                exit_signal = TradeSignal(
                    symbol=position["symbol"],
                    action="SELL" if position["side"] == "BUY" else "BUY",
                    quantity=abs(position["quantity"]),
                    price=position["current_price"],
                    strategy="EXIT_ALL",
                    confidence=1.0,
                    timestamp=datetime.now()
                )
                
                await self._execute_trade(exit_signal, exit_signal.quantity)
                
            logger.info(f"Closed {len(positions)} positions")
            
        except Exception as e:
            logger.error(f"Error closing positions: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current engine status"""
        return {
            "state": self.state.value,
            "mode": config.TRADING_MODE.value,
            "broker": self.broker.name if self.broker else None,
            "active_strategies": len(self.strategy_manager.active_strategies),
            "daily_pnl": self.daily_pnl,
            "total_trades": self.total_trades,
            "metrics": self.metrics,
            "market_open": self._is_market_open()
        }

# Global engine instance
trading_engine = TradingEngine()