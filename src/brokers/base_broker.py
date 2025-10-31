"""
Base Broker Interface - Abstract class for all broker implementations
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import pandas as pd

@dataclass
class OrderParams:
    symbol: str
    action: str  # BUY, SELL
    quantity: int
    order_type: str  # MARKET, LIMIT, SL, SL-M
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    disclosed_quantity: int = 0
    validity: str = "DAY"  # DAY, IOC
    product: str = "MIS"  # MIS, CNC, NRML

@dataclass
class Position:
    symbol: str
    quantity: int
    average_price: float
    current_price: float
    pnl: float
    product: str
    side: str  # LONG, SHORT

@dataclass
class Order:
    order_id: str
    symbol: str
    action: str
    quantity: int
    price: float
    status: str
    order_type: str
    timestamp: datetime

class BaseBroker(ABC):
    """
    Abstract base class for all broker implementations
    Provides a unified interface for different brokers (Upstox, Zerodha, etc.)
    """
    
    def __init__(self, name: str):
        self.name = name
        self.is_connected = False
        self.access_token = None
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection with broker API"""
        pass
    
    @abstractmethod
    async def disconnect(self):
        """Disconnect from broker API"""
        pass
    
    @abstractmethod
    async def get_profile(self) -> Dict[str, Any]:
        """Get user profile information"""
        pass
    
    @abstractmethod
    async def get_balance(self) -> Dict[str, float]:
        """Get account balance and margins"""
        pass
    
    @abstractmethod
    async def place_order(self, params: OrderParams) -> Dict[str, Any]:
        """Place a new order"""
        pass
    
    @abstractmethod
    async def modify_order(self, order_id: str, params: OrderParams) -> Dict[str, Any]:
        """Modify an existing order"""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel an order"""
        pass
    
    @abstractmethod
    async def get_orders(self) -> List[Order]:
        """Get all orders for the day"""
        pass
    
    @abstractmethod
    async def get_positions(self) -> List[Position]:
        """Get current positions"""
        pass
    
    @abstractmethod
    async def get_holdings(self) -> List[Dict[str, Any]]:
        """Get long-term holdings"""
        pass
    
    @abstractmethod
    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        """Get Last Traded Price for symbols"""
        pass
    
    @abstractmethod
    async def get_historical_data(
        self, 
        symbol: str, 
        interval: str, 
        from_date: str, 
        to_date: str
    ) -> pd.DataFrame:
        """Get historical OHLCV data"""
        pass
    
    @abstractmethod
    async def subscribe_live_data(self, symbols: List[str], callback):
        """Subscribe to live market data"""
        pass
    
    @abstractmethod
    async def unsubscribe_live_data(self, symbols: List[str]):
        """Unsubscribe from live market data"""
        pass
    
    # Utility methods
    def format_symbol(self, symbol: str) -> str:
        """Format symbol according to broker requirements"""
        return symbol.upper()
    
    def validate_order_params(self, params: OrderParams) -> bool:
        """Validate order parameters"""
        if not params.symbol or not params.action or params.quantity <= 0:
            return False
        
        if params.order_type in ["LIMIT", "SL"] and not params.price:
            return False
        
        if params.order_type in ["SL", "SL-M"] and not params.trigger_price:
            return False
        
        return True
    
    def calculate_order_value(self, params: OrderParams) -> float:
        """Calculate total order value"""
        price = params.price or 0
        return price * params.quantity
    
    async def get_margin_required(self, params: OrderParams) -> float:
        """Calculate margin required for order (to be implemented by subclasses)"""
        return 0.0
    
    def is_market_order(self, order_type: str) -> bool:
        """Check if order type is market order"""
        return order_type.upper() == "MARKET"
    
    def get_order_status_mapping(self) -> Dict[str, str]:
        """Get broker-specific order status mapping"""
        return {
            "PENDING": "PENDING",
            "OPEN": "OPEN", 
            "COMPLETE": "COMPLETE",
            "CANCELLED": "CANCELLED",
            "REJECTED": "REJECTED"
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on broker connection"""
        try:
            if not self.is_connected:
                return {"status": "disconnected", "message": "Not connected to broker"}
            
            # Try to get profile as a connectivity test
            profile = await self.get_profile()
            
            return {
                "status": "healthy",
                "broker": self.name,
                "user_id": profile.get("user_id", "unknown"),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "timestamp": datetime.now().isoformat()
            }