"""
Configuration module for the Algorithmic Trading Platform
"""
import os
from typing import Dict, Any
from dotenv import load_dotenv
from dataclasses import dataclass
from enum import Enum

# Load environment variables
load_dotenv()

class TradingMode(Enum):
    PAPER = "paper"
    LIVE = "live"
    BACKTEST = "backtest"

class Broker(Enum):
    UPSTOX = "upstox"
    ZERODHA = "zerodha"

@dataclass
class RiskConfig:
    max_position_size: float = float(os.getenv("MAX_POSITION_SIZE", 100000))
    max_daily_loss: float = float(os.getenv("MAX_DAILY_LOSS", 5000))
    max_drawdown: float = float(os.getenv("MAX_DRAWDOWN", 0.15))
    position_sizing: str = "fixed"  # fixed, percentage, kelly
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04

@dataclass
class BrokerConfig:
    # Upstox Configuration
    upstox_api_key: str = os.getenv("UPSTOX_API_KEY", "")
    upstox_api_secret: str = os.getenv("UPSTOX_API_SECRET", "")
    upstox_redirect_uri: str = os.getenv("UPSTOX_REDIRECT_URI", "http://localhost:8080/callback")
    upstox_access_token: str = os.getenv("UPSTOX_ACCESS_TOKEN", "")
    
    # Zerodha Configuration
    zerodha_api_key: str = os.getenv("ZERODHA_API_KEY", "")
    zerodha_api_secret: str = os.getenv("ZERODHA_API_SECRET", "")
    zerodha_access_token: str = os.getenv("ZERODHA_ACCESS_TOKEN", "")

@dataclass
class TelegramConfig:
    bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    enabled: bool = bool(bot_token and chat_id)

@dataclass
class TwitterConfig:
    bearer_token: str = os.getenv("TWITTER_BEARER_TOKEN", "")
    api_key: str = os.getenv("TWITTER_API_KEY", "")
    api_secret: str = os.getenv("TWITTER_API_SECRET", "")
    access_token: str = os.getenv("TWITTER_ACCESS_TOKEN", "")
    access_token_secret: str = os.getenv("TWITTER_ACCESS_TOKEN_SECRET", "")
    enabled: bool = bool(bearer_token)

@dataclass
class DatabaseConfig:
    url: str = os.getenv("DATABASE_URL", "sqlite:///trading_platform.db")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

@dataclass
class StreamlitConfig:
    port: int = int(os.getenv("STREAMLIT_SERVER_PORT", 8501))
    address: str = os.getenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")

class Config:
    """Main configuration class"""
    
    # Core Settings
    TRADING_MODE = TradingMode(os.getenv("TRADING_MODE", "paper"))
    SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-this")
    ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", "your-encryption-key")
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = os.getenv("LOG_FILE", "logs/trading_platform.log")
    
    # Component Configurations
    RISK = RiskConfig()
    BROKER = BrokerConfig()
    TELEGRAM = TelegramConfig()
    TWITTER = TwitterConfig()
    DATABASE = DatabaseConfig()
    STREAMLIT = StreamlitConfig()
    
    # Market Configuration
    MARKET_HOURS = {
        "start": "09:15",
        "end": "15:30",
        "timezone": "Asia/Kolkata"
    }
    
    # Strategy Parameters
    STRATEGY_PARAMS = {
        "rsi": {"period": 14, "overbought": 70, "oversold": 30},
        "sma": {"short_period": 20, "long_period": 50},
        "macd": {"fast": 12, "slow": 26, "signal": 9},
        "supertrend": {"period": 10, "multiplier": 3.0},
        "vwap": {"period": 20}
    }
    
    # Backtesting Configuration
    BACKTEST_CONFIG = {
        "initial_capital": 100000,
        "commission": 0.001,  # 0.1%
        "slippage": 0.0005,   # 0.05%
        "start_date": "2022-01-01",
        "end_date": "2024-12-31"
    }
    
    @classmethod
    def validate_config(cls) -> Dict[str, Any]:
        """Validate configuration and return status"""
        issues = []
        
        if not cls.BROKER.upstox_api_key and not cls.BROKER.zerodha_api_key:
            issues.append("No broker API keys configured")
        
        if cls.TRADING_MODE == TradingMode.LIVE and not cls.TELEGRAM.enabled:
            issues.append("Telegram notifications recommended for live trading")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "mode": cls.TRADING_MODE.value,
            "telegram_enabled": cls.TELEGRAM.enabled,
            "twitter_enabled": cls.TWITTER.enabled
        }

# Global config instance
config = Config()