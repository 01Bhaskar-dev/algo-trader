"""
Broker Factory - Manages broker selection and initialization
"""
from typing import Optional
import logging

from .base_broker import BaseBroker
from .upstox_broker import UpstoxBroker
from .zerodha_broker import ZerodhaBroker
from config import config, Broker
from src.utils.logger import get_logger

logger = get_logger(__name__)

class BrokerFactory:
    """
    Factory class for creating and managing broker instances
    Handles fallback logic and broker selection
    """
    
    @staticmethod
    def create_broker(preferred_broker: Optional[str] = None) -> BaseBroker:
        """
        Create broker instance with fallback logic
        
        Args:
            preferred_broker: Preferred broker name ('upstox' or 'zerodha')
            
        Returns:
            BaseBroker: Initialized broker instance
        """
        
        # Determine broker priority
        brokers_to_try = []
        
        if preferred_broker:
            if preferred_broker.lower() == "upstox":
                brokers_to_try = ["upstox", "zerodha"]
            elif preferred_broker.lower() == "zerodha":
                brokers_to_try = ["zerodha", "upstox"]
        else:
            # Default priority: Upstox first (free API), then Zerodha
            brokers_to_try = ["upstox", "zerodha"]
        
        # Try to create broker instances in order
        for broker_name in brokers_to_try:
            try:
                broker = BrokerFactory._create_broker_instance(broker_name)
                if broker and BrokerFactory._validate_broker_config(broker):
                    logger.info(f"Selected broker: {broker.name}")
                    return broker
                    
            except Exception as e:
                logger.warning(f"Failed to create {broker_name} broker: {e}")
                continue
        
        # If no broker could be created, raise exception
        raise Exception("No valid broker configuration found")
    
    @staticmethod
    def _create_broker_instance(broker_name: str) -> Optional[BaseBroker]:
        """Create specific broker instance"""
        
        if broker_name.lower() == "upstox":
            return UpstoxBroker()
        elif broker_name.lower() == "zerodha":
            return ZerodhaBroker()
        else:
            raise ValueError(f"Unknown broker: {broker_name}")
    
    @staticmethod
    def _validate_broker_config(broker: BaseBroker) -> bool:
        """Validate broker configuration"""
        
        if isinstance(broker, UpstoxBroker):
            return bool(
                config.BROKER.upstox_api_key and 
                config.BROKER.upstox_api_secret
            )
        
        elif isinstance(broker, ZerodhaBroker):
            return bool(
                config.BROKER.zerodha_api_key and 
                config.BROKER.zerodha_api_secret
            )
        
        return False
    
    @staticmethod
    def get_available_brokers() -> list:
        """Get list of available brokers with their configuration status"""
        
        brokers = []
        
        # Check Upstox
        upstox_configured = bool(
            config.BROKER.upstox_api_key and 
            config.BROKER.upstox_api_secret
        )
        brokers.append({
            "name": "Upstox",
            "id": "upstox",
            "configured": upstox_configured,
            "features": ["Free API", "F&O Support", "Live Data", "Paper Trading"],
            "status": "Primary" if upstox_configured else "Not Configured"
        })
        
        # Check Zerodha
        zerodha_configured = bool(
            config.BROKER.zerodha_api_key and 
            config.BROKER.zerodha_api_secret
        )
        brokers.append({
            "name": "Zerodha",
            "id": "zerodha", 
            "configured": zerodha_configured,
            "features": ["KiteConnect API", "F&O Support", "Live Data", "Paper Trading"],
            "status": "Fallback" if zerodha_configured else "Not Configured"
        })
        
        return brokers
    
    @staticmethod
    async def test_broker_connection(broker_name: str) -> dict:
        """Test broker connection and return status"""
        
        try:
            broker = BrokerFactory._create_broker_instance(broker_name)
            
            if not BrokerFactory._validate_broker_config(broker):
                return {
                    "broker": broker_name,
                    "status": "error",
                    "message": "Broker not configured properly"
                }
            
            # Test connection
            connected = await broker.connect()
            
            if connected:
                # Get additional info
                profile = await broker.get_profile()
                balance = await broker.get_balance()
                
                await broker.disconnect()
                
                return {
                    "broker": broker_name,
                    "status": "success",
                    "message": "Connection successful",
                    "user_id": profile.get("user_id", "Unknown"),
                    "user_name": profile.get("user_name", "Unknown"),
                    "available_margin": balance.get("available_margin", 0)
                }
            else:
                return {
                    "broker": broker_name,
                    "status": "error", 
                    "message": "Failed to connect"
                }
                
        except Exception as e:
            return {
                "broker": broker_name,
                "status": "error",
                "message": str(e)
            }
    
    @staticmethod
    def get_broker_comparison() -> dict:
        """Get detailed comparison of available brokers"""
        
        return {
            "upstox": {
                "name": "Upstox",
                "api_cost": "Free",
                "features": {
                    "equity_trading": True,
                    "fo_trading": True,
                    "live_data": True,
                    "historical_data": True,
                    "paper_trading": True,
                    "websocket": True
                },
                "rate_limits": {
                    "orders_per_second": 10,
                    "api_calls_per_minute": 1000
                },
                "pros": [
                    "Completely free API",
                    "Good documentation",
                    "Active support",
                    "Modern REST API"
                ],
                "cons": [
                    "Newer platform",
                    "Smaller user base"
                ]
            },
            "zerodha": {
                "name": "Zerodha KiteConnect",
                "api_cost": "₹2000/month",
                "features": {
                    "equity_trading": True,
                    "fo_trading": True,
                    "live_data": True,
                    "historical_data": True,
                    "paper_trading": True,
                    "websocket": True
                },
                "rate_limits": {
                    "orders_per_second": 10,
                    "api_calls_per_minute": 3000
                },
                "pros": [
                    "Established platform",
                    "Large user base",
                    "Excellent documentation",
                    "Reliable infrastructure"
                ],
                "cons": [
                    "Paid API",
                    "Monthly subscription required"
                ]
            }
        }