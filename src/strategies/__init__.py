"""
Trading Strategies Package

This package contains various trading strategies and the strategy manager
for orchestrating multiple strategies in the algorithmic trading platform.
"""

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from .rsi_strategy import RSIStrategy
from .sma_strategy import SMAStrategy
from .macd_strategy import MACDStrategy
from .supertrend_strategy import SupertrendStrategy
from .vwap_strategy import VWAPStrategy
from .strategy_manager import StrategyManager

__all__ = [
    'BaseStrategy',
    'Signal', 
    'StrategyConfig',
    'RSIStrategy',
    'SMAStrategy',
    'MACDStrategy',
    'SupertrendStrategy',
    'VWAPStrategy',
    'StrategyManager'
]