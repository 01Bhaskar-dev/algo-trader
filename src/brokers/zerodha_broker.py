"""
Zerodha KiteConnect Broker Implementation - Fallback Option
"""
import asyncio
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import logging
from kiteconnect import KiteConnect

from .base_broker import BaseBroker, OrderParams, Position, Order
from config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ZerodhaBroker(BaseBroker):
    """
    Zerodha KiteConnect API Implementation
    Fallback broker with comprehensive features
    """
    
    def __init__(self):
        super().__init__("Zerodha")
        self.api_key = config.BROKER.zerodha_api_key
        self.api_secret = config.BROKER.zerodha_api_secret
        self.access_token = config.BROKER.zerodha_access_token
        self.kite = None
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.25  # 250ms between requests (stricter than Upstox)
    
    async def connect(self) -> bool:
        """Connect to Zerodha KiteConnect"""
        try:
            self.kite = KiteConnect(api_key=self.api_key)
            
            if not self.access_token:
                logger.warning("No access token found for Zerodha. Manual authentication required.")
                return False
            
            self.kite.set_access_token(self.access_token)
            
            # Validate connection
            profile = await self.get_profile()
            if profile:
                self.is_connected = True
                logger.info(f"Connected to Zerodha - User: {profile.get('user_name', 'Unknown')}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to connect to Zerodha: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from Zerodha"""
        try:
            self.is_connected = False
            self.kite = None
            logger.info("Disconnected from Zerodha")
            
        except Exception as e:
            logger.error(f"Error disconnecting from Zerodha: {e}")
    
    async def _rate_limit(self):
        """Apply rate limiting"""
        current_time = asyncio.get_event_loop().time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            await asyncio.sleep(self.min_request_interval - time_since_last)
        self.last_request_time = asyncio.get_event_loop().time()
    
    async def get_profile(self) -> Dict[str, Any]:
        """Get user profile"""
        try:
            await self._rate_limit()
            return self.kite.profile()
        except Exception as e:
            logger.error(f"Failed to get profile: {e}")
            return {}
    
    async def get_balance(self) -> Dict[str, float]:
        """Get account balance and margins"""
        try:
            await self._rate_limit()
            margins = self.kite.margins()
            
            equity = margins.get("equity", {})
            return {
                "available_margin": float(equity.get("available", {}).get("cash", 0)),
                "used_margin": float(equity.get("utilised", {}).get("debits", 0)),
                "total_balance": float(equity.get("net", 0)),
                "opening_balance": float(equity.get("available", {}).get("opening_balance", 0))
            }
            
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            return {}
    
    async def place_order(self, params: OrderParams) -> Dict[str, Any]:
        """Place order on Zerodha"""
        try:
            if not self.validate_order_params(params):
                raise ValueError("Invalid order parameters")
            
            await self._rate_limit()
            
            # Convert to Zerodha format
            order_params = {
                "tradingsymbol": params.symbol,
                "exchange": "NSE",
                "transaction_type": params.action,
                "quantity": params.quantity,
                "order_type": params.order_type,
                "product": params.product,
                "validity": params.validity,
                "tag": "algo_trading"
            }
            
            if params.price:
                order_params["price"] = params.price
            
            if params.trigger_price:
                order_params["trigger_price"] = params.trigger_price
            
            if params.disclosed_quantity:
                order_params["disclosed_quantity"] = params.disclosed_quantity
            
            order_id = self.kite.place_order(**order_params)
            
            return {
                "order_id": order_id,
                "status": "PENDING",
                "message": "Order placed successfully"
            }
            
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return {"error": str(e)}
    
    async def modify_order(self, order_id: str, params: OrderParams) -> Dict[str, Any]:
        """Modify existing order"""
        try:
            await self._rate_limit()
            
            modify_params = {
                "order_id": order_id,
                "quantity": params.quantity,
                "order_type": params.order_type,
                "validity": params.validity
            }
            
            if params.price:
                modify_params["price"] = params.price
            
            if params.trigger_price:
                modify_params["trigger_price"] = params.trigger_price
            
            self.kite.modify_order(**modify_params)
            return {"status": "success", "order_id": order_id}
            
        except Exception as e:
            logger.error(f"Failed to modify order: {e}")
            return {"error": str(e)}
    
    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel order"""
        try:
            await self._rate_limit()
            self.kite.cancel_order(order_id=order_id)
            return {"status": "success", "order_id": order_id}
            
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return {"error": str(e)}
    
    async def get_orders(self) -> List[Order]:
        """Get all orders for the day"""
        try:
            await self._rate_limit()
            orders_data = self.kite.orders()
            orders = []
            
            for order in orders_data:
                orders.append(Order(
                    order_id=order.get("order_id"),
                    symbol=order.get("tradingsymbol"),
                    action=order.get("transaction_type"),
                    quantity=int(order.get("quantity", 0)),
                    price=float(order.get("price", 0)),
                    status=order.get("status"),
                    order_type=order.get("order_type"),
                    timestamp=datetime.strptime(order.get("order_timestamp", ""), "%Y-%m-%d %H:%M:%S")
                ))
            
            return orders
            
        except Exception as e:
            logger.error(f"Failed to get orders: {e}")
            return []
    
    async def get_positions(self) -> List[Position]:
        """Get current positions"""
        try:
            await self._rate_limit()
            positions_data = self.kite.positions()
            positions = []
            
            # Check both day and net positions
            all_positions = positions_data.get("day", []) + positions_data.get("net", [])
            
            for pos in all_positions:
                quantity = int(pos.get("quantity", 0))
                if quantity != 0:
                    positions.append(Position(
                        symbol=pos.get("tradingsymbol"),
                        quantity=quantity,
                        average_price=float(pos.get("average_price", 0)),
                        current_price=float(pos.get("last_price", 0)),
                        pnl=float(pos.get("pnl", 0)),
                        product=pos.get("product"),
                        side="LONG" if quantity > 0 else "SHORT"
                    ))
            
            return positions
            
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []
    
    async def get_holdings(self) -> List[Dict[str, Any]]:
        """Get long-term holdings"""
        try:
            await self._rate_limit()
            return self.kite.holdings()
        except Exception as e:
            logger.error(f"Failed to get holdings: {e}")
            return []
    
    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        """Get Last Traded Price"""
        try:
            await self._rate_limit()
            
            # Format symbols for Zerodha (NSE:SYMBOL)
            formatted_symbols = [f"NSE:{symbol}" for symbol in symbols]
            
            ltp_data = self.kite.ltp(formatted_symbols)
            
            result = {}
            for symbol in symbols:
                key = f"NSE:{symbol}"
                if key in ltp_data:
                    result[symbol] = float(ltp_data[key].get("last_price", 0))
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to get LTP: {e}")
            return {}
    
    async def get_historical_data(
        self, 
        symbol: str, 
        interval: str, 
        from_date: str, 
        to_date: str
    ) -> pd.DataFrame:
        """Get historical OHLCV data"""
        try:
            await self._rate_limit()
            
            # Get instrument token (simplified - in production use instrument dump)
            instrument_token = await self._get_instrument_token(symbol)
            
            # Convert date strings to datetime objects
            from_dt = datetime.strptime(from_date, "%Y-%m-%d")
            to_dt = datetime.strptime(to_date, "%Y-%m-%d")
            
            # Get historical data
            data = self.kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_dt,
                to_date=to_dt,
                interval=interval
            )
            
            if not data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            df.set_index("date", inplace=True)
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to get historical data: {e}")
            return pd.DataFrame()
    
    async def subscribe_live_data(self, symbols: List[str], callback):
        """Subscribe to live market data"""
        try:
            # KiteTicker implementation would go here
            logger.info(f"Live data subscription for {symbols} - KiteTicker implementation needed")
            
        except Exception as e:
            logger.error(f"Failed to subscribe to live data: {e}")
    
    async def unsubscribe_live_data(self, symbols: List[str]):
        """Unsubscribe from live market data"""
        try:
            logger.info(f"Unsubscribing from live data for {symbols}")
            
        except Exception as e:
            logger.error(f"Failed to unsubscribe from live data: {e}")
    
    async def _get_instrument_token(self, symbol: str) -> int:
        """Get instrument token for symbol"""
        # Simplified mapping - in production, download and use instruments dump
        symbol_mapping = {
            "RELIANCE": 738561,
            "TCS": 694273,
            "INFY": 408065,
            "HDFCBANK": 341249,
            "ICICIBANK": 467745,
            "SBIN": 779521,
            "BHARTIARTL": 315393,
            "ITC": 424961,
            "KOTAKBANK": 492033,
            "LT": 2939649
        }
        
        return symbol_mapping.get(symbol.upper(), 738561)  # Default to RELIANCE
    
    def get_login_url(self) -> str:
        """Get Zerodha login URL for authentication"""
        return self.kite.login_url()
    
    async def get_access_token(self, request_token: str) -> str:
        """Generate access token from request token"""
        try:
            data = self.kite.generate_session(request_token, api_secret=self.api_secret)
            self.access_token = data["access_token"]
            return self.access_token
            
        except Exception as e:
            logger.error(f"Failed to get access token: {e}")
            raise