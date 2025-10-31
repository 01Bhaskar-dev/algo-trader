"""
Logging utility for the Algorithmic Trading Platform
"""
import logging
import logging.handlers
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import config

def setup_logging():
    """Setup logging configuration for the entire application"""
    
    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.LOG_LEVEL.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(getattr(logging, config.LOG_LEVEL.upper()))
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)
    
    # Trading-specific log file
    trading_handler = logging.handlers.RotatingFileHandler(
        "logs/trading.log",
        maxBytes=5*1024*1024,  # 5MB
        backupCount=10
    )
    trading_handler.setLevel(logging.INFO)
    trading_handler.setFormatter(detailed_formatter)
    
    # Add trading handler to trading-related loggers
    trading_loggers = [
        'src.core.trading_engine',
        'src.brokers',
        'src.strategies',
        'src.portfolio'
    ]
    
    for logger_name in trading_loggers:
        logger = logging.getLogger(logger_name)
        logger.addHandler(trading_handler)
    
    # Error log file
    error_handler = logging.handlers.RotatingFileHandler(
        "logs/errors.log",
        maxBytes=5*1024*1024,  # 5MB
        backupCount=5
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(error_handler)

def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the specified name"""
    return logging.getLogger(name)

class TradingLogger:
    """Specialized logger for trading operations"""
    
    def __init__(self, name: str):
        self.logger = get_logger(name)
        self.trade_file = "logs/trades.log"
        
        # Ensure trades log directory exists
        Path(self.trade_file).parent.mkdir(exist_ok=True)
    
    def log_trade(self, trade_data: dict):
        """Log trade execution details"""
        trade_msg = (
            f"TRADE: {trade_data.get('symbol')} | "
            f"{trade_data.get('action')} | "
            f"Qty: {trade_data.get('quantity')} | "
            f"Price: ₹{trade_data.get('price', 0):.2f} | "
            f"Strategy: {trade_data.get('strategy')} | "
            f"Order ID: {trade_data.get('order_id')}"
        )
        
        self.logger.info(trade_msg)
        
        # Also log to trades file
        with open(self.trade_file, 'a') as f:
            f.write(f"{datetime.now().isoformat()} - {trade_msg}\n")
    
    def log_signal(self, signal_data: dict):
        """Log trading signal generation"""
        signal_msg = (
            f"SIGNAL: {signal_data.get('symbol')} | "
            f"{signal_data.get('action')} | "
            f"Confidence: {signal_data.get('confidence', 0):.2%} | "
            f"Strategy: {signal_data.get('strategy')} | "
            f"Price: ₹{signal_data.get('price', 0):.2f}"
        )
        
        self.logger.info(signal_msg)
    
    def log_pnl(self, pnl_data: dict):
        """Log P&L updates"""
        pnl_msg = (
            f"P&L UPDATE: Total: ₹{pnl_data.get('total_pnl', 0):.2f} | "
            f"Daily: ₹{pnl_data.get('daily_pnl', 0):.2f} | "
            f"Unrealized: ₹{pnl_data.get('unrealized_pnl', 0):.2f}"
        )
        
        self.logger.info(pnl_msg)
    
    def log_risk_event(self, risk_data: dict):
        """Log risk management events"""
        risk_msg = (
            f"RISK EVENT: {risk_data.get('event_type')} | "
            f"Symbol: {risk_data.get('symbol', 'N/A')} | "
            f"Details: {risk_data.get('details', 'N/A')}"
        )
        
        self.logger.warning(risk_msg)

class PerformanceLogger:
    """Logger for performance metrics and system monitoring"""
    
    def __init__(self):
        self.logger = get_logger("performance")
        self.metrics_file = "logs/performance.log"
        
        # Ensure performance log directory exists
        Path(self.metrics_file).parent.mkdir(exist_ok=True)
    
    def log_execution_time(self, operation: str, execution_time: float):
        """Log operation execution time"""
        if execution_time > 1.0:  # Log slow operations
            self.logger.warning(f"SLOW OPERATION: {operation} took {execution_time:.3f}s")
        else:
            self.logger.debug(f"OPERATION: {operation} took {execution_time:.3f}s")
    
    def log_system_metrics(self, metrics: dict):
        """Log system performance metrics"""
        metrics_msg = (
            f"SYSTEM METRICS: "
            f"CPU: {metrics.get('cpu_percent', 0):.1f}% | "
            f"Memory: {metrics.get('memory_percent', 0):.1f}% | "
            f"Active Positions: {metrics.get('active_positions', 0)} | "
            f"Orders/min: {metrics.get('orders_per_minute', 0)}"
        )
        
        self.logger.info(metrics_msg)
        
        # Also log to metrics file for analysis
        with open(self.metrics_file, 'a') as f:
            f.write(f"{datetime.now().isoformat()} - {metrics_msg}\n")

# Initialize logging when module is imported
setup_logging()

# Create global logger instances
trading_logger = TradingLogger("trading")
performance_logger = PerformanceLogger()