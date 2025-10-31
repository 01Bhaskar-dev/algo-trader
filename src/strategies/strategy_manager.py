"""
Strategy Manager - Orchestrates multiple trading strategies
"""
from typing import Dict, List, Optional, Any
import asyncio
import pandas as pd
from datetime import datetime, timedelta
import json
from concurrent.futures import ThreadPoolExecutor
import threading

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from .rsi_strategy import RSIStrategy
from .sma_strategy import SMAStrategy
from .macd_strategy import MACDStrategy
from .supertrend_strategy import SupertrendStrategy
from .vwap_strategy import VWAPStrategy
from ..utils.logger import get_logger

class StrategyManager:
    """
    Manages multiple trading strategies and coordinates signal generation
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.strategies: Dict[str, BaseStrategy] = {}
        self.active_strategies: List[str] = []
        self.strategy_weights: Dict[str, float] = {}
        self.signal_history: List[Signal] = []
        self.performance_metrics: Dict[str, Dict] = {}
        self.is_running = False
        self.executor = ThreadPoolExecutor(max_workers=5)
        self._lock = threading.Lock()
        
        # Strategy registry
        self.strategy_classes = {
            'RSI': RSIStrategy,
            'SMA': SMAStrategy,
            'MACD': MACDStrategy,
            'Supertrend': SupertrendStrategy,
            'VWAP': VWAPStrategy
        }
        
        self.logger.info("Strategy Manager initialized")
    
    def register_strategy(self, strategy_name: str, config: StrategyConfig, weight: float = 1.0) -> bool:
        """Register a new trading strategy"""
        try:
            if strategy_name in self.strategies:
                self.logger.warning(f"Strategy {strategy_name} already registered, updating...")
            
            # Get strategy class
            strategy_type = config.strategy_type
            if strategy_type not in self.strategy_classes:
                self.logger.error(f"Unknown strategy type: {strategy_type}")
                return False
            
            # Create strategy instance
            strategy_class = self.strategy_classes[strategy_type]
            strategy = strategy_class(config)
            
            # Register strategy
            with self._lock:
                self.strategies[strategy_name] = strategy
                self.strategy_weights[strategy_name] = weight
                self.performance_metrics[strategy_name] = {
                    'total_signals': 0,
                    'successful_signals': 0,
                    'total_pnl': 0.0,
                    'win_rate': 0.0,
                    'avg_confidence': 0.0,
                    'last_signal_time': None
                }
            
            self.logger.info(f"Strategy {strategy_name} registered successfully with weight {weight}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register strategy {strategy_name}: {e}")
            return False
    
    def activate_strategy(self, strategy_name: str) -> bool:
        """Activate a registered strategy"""
        try:
            if strategy_name not in self.strategies:
                self.logger.error(f"Strategy {strategy_name} not registered")
                return False
            
            with self._lock:
                if strategy_name not in self.active_strategies:
                    self.active_strategies.append(strategy_name)
                    self.strategies[strategy_name].start()
            
            self.logger.info(f"Strategy {strategy_name} activated")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to activate strategy {strategy_name}: {e}")
            return False
    
    def deactivate_strategy(self, strategy_name: str) -> bool:
        """Deactivate an active strategy"""
        try:
            with self._lock:
                if strategy_name in self.active_strategies:
                    self.active_strategies.remove(strategy_name)
                    if strategy_name in self.strategies:
                        self.strategies[strategy_name].stop()
            
            self.logger.info(f"Strategy {strategy_name} deactivated")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to deactivate strategy {strategy_name}: {e}")
            return False
    
    def update_strategy_weight(self, strategy_name: str, weight: float) -> bool:
        """Update strategy weight for signal aggregation"""
        try:
            if strategy_name not in self.strategies:
                self.logger.error(f"Strategy {strategy_name} not registered")
                return False
            
            with self._lock:
                self.strategy_weights[strategy_name] = weight
            
            self.logger.info(f"Strategy {strategy_name} weight updated to {weight}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update strategy weight for {strategy_name}: {e}")
            return False
    
    async def generate_signals(self, market_data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate signals from all active strategies"""
        try:
            if not self.active_strategies:
                return []
            
            all_signals = []
            
            # Generate signals from each active strategy concurrently
            tasks = []
            for strategy_name in self.active_strategies:
                if strategy_name in self.strategies:
                    strategy = self.strategies[strategy_name]
                    task = asyncio.create_task(
                        strategy.generate_signals(market_data),
                        name=f"signals_{strategy_name}"
                    )
                    tasks.append((strategy_name, task))
            
            # Wait for all strategies to complete
            for strategy_name, task in tasks:
                try:
                    signals = await asyncio.wait_for(task, timeout=30.0)  # 30 second timeout
                    
                    # Apply strategy weight to confidence
                    weight = self.strategy_weights.get(strategy_name, 1.0)
                    for signal in signals:
                        signal.confidence *= weight
                        signal.metadata['strategy_weight'] = weight
                    
                    all_signals.extend(signals)
                    
                    # Update performance metrics
                    self._update_strategy_metrics(strategy_name, signals)
                    
                except asyncio.TimeoutError:
                    self.logger.warning(f"Strategy {strategy_name} signal generation timed out")
                except Exception as e:
                    self.logger.error(f"Error generating signals from {strategy_name}: {e}")
            
            # Aggregate and filter signals
            aggregated_signals = self._aggregate_signals(all_signals)
            
            # Store signal history
            with self._lock:
                self.signal_history.extend(aggregated_signals)
                # Keep only last 1000 signals
                if len(self.signal_history) > 1000:
                    self.signal_history = self.signal_history[-1000:]
            
            self.logger.info(f"Generated {len(aggregated_signals)} aggregated signals from {len(self.active_strategies)} strategies")
            return aggregated_signals
            
        except Exception as e:
            self.logger.error(f"Failed to generate signals: {e}")
            return []
    
    def _aggregate_signals(self, signals: List[Signal]) -> List[Signal]:
        """Aggregate signals from multiple strategies for the same symbol"""
        try:
            if not signals:
                return []
            
            # Group signals by symbol and action
            signal_groups = {}
            for signal in signals:
                key = f"{signal.symbol}_{signal.action}"
                if key not in signal_groups:
                    signal_groups[key] = []
                signal_groups[key].append(signal)
            
            aggregated_signals = []
            
            for key, group_signals in signal_groups.items():
                if len(group_signals) == 1:
                    # Single signal, no aggregation needed
                    aggregated_signals.append(group_signals[0])
                else:
                    # Multiple signals for same symbol/action, aggregate them
                    aggregated_signal = self._merge_signals(group_signals)
                    if aggregated_signal:
                        aggregated_signals.append(aggregated_signal)
            
            # Sort by confidence (highest first)
            aggregated_signals.sort(key=lambda x: x.confidence, reverse=True)
            
            return aggregated_signals
            
        except Exception as e:
            self.logger.error(f"Failed to aggregate signals: {e}")
            return signals
    
    def _merge_signals(self, signals: List[Signal]) -> Optional[Signal]:
        """Merge multiple signals for the same symbol/action"""
        try:
            if not signals:
                return None
            
            # Use the signal with highest confidence as base
            base_signal = max(signals, key=lambda x: x.confidence)
            
            # Calculate weighted average confidence
            total_weight = sum(s.confidence for s in signals)
            weighted_confidence = total_weight / len(signals)
            
            # Combine strategy names
            strategy_names = [s.strategy_name for s in signals]
            combined_strategy_name = f"COMBINED_{'+'.join(strategy_names)}"
            
            # Merge metadata
            merged_metadata = base_signal.metadata.copy()
            merged_metadata.update({
                'contributing_strategies': strategy_names,
                'individual_confidences': [s.confidence for s in signals],
                'signal_count': len(signals),
                'aggregation_method': 'weighted_average'
            })
            
            # Create merged signal
            merged_signal = Signal(
                symbol=base_signal.symbol,
                action=base_signal.action,
                confidence=min(weighted_confidence, 1.0),  # Cap at 1.0
                price=base_signal.price,
                quantity=base_signal.quantity,
                timestamp=base_signal.timestamp,
                strategy_name=combined_strategy_name,
                metadata=merged_metadata
            )
            
            return merged_signal
            
        except Exception as e:
            self.logger.error(f"Failed to merge signals: {e}")
            return signals[0] if signals else None
    
    def _update_strategy_metrics(self, strategy_name: str, signals: List[Signal]):
        """Update performance metrics for a strategy"""
        try:
            if strategy_name not in self.performance_metrics:
                return
            
            metrics = self.performance_metrics[strategy_name]
            
            # Update signal count
            metrics['total_signals'] += len(signals)
            
            # Update average confidence
            if signals:
                avg_confidence = sum(s.confidence for s in signals) / len(signals)
                current_avg = metrics['avg_confidence']
                total_signals = metrics['total_signals']
                
                # Running average
                metrics['avg_confidence'] = (
                    (current_avg * (total_signals - len(signals)) + avg_confidence * len(signals)) / total_signals
                )
                
                metrics['last_signal_time'] = datetime.now()
            
        except Exception as e:
            self.logger.error(f"Failed to update metrics for {strategy_name}: {e}")
    
    def update_positions(self, symbol: str, trade_data: Dict[str, Any]):
        """Update positions across all strategies"""
        try:
            with self._lock:
                for strategy in self.strategies.values():
                    strategy.update_position(symbol, trade_data)
            
        except Exception as e:
            self.logger.error(f"Failed to update positions: {e}")
    
    def get_strategy_performance(self, strategy_name: Optional[str] = None) -> Dict[str, Any]:
        """Get performance metrics for strategies"""
        try:
            if strategy_name:
                if strategy_name in self.performance_metrics:
                    return {strategy_name: self.performance_metrics[strategy_name]}
                else:
                    return {}
            else:
                return self.performance_metrics.copy()
                
        except Exception as e:
            self.logger.error(f"Failed to get strategy performance: {e}")
            return {}
    
    def get_active_strategies(self) -> List[str]:
        """Get list of active strategy names"""
        with self._lock:
            return self.active_strategies.copy()
    
    def get_strategy_config(self, strategy_name: str) -> Optional[StrategyConfig]:
        """Get configuration for a specific strategy"""
        try:
            if strategy_name in self.strategies:
                return self.strategies[strategy_name].config
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to get strategy config for {strategy_name}: {e}")
            return None
    
    def get_signal_history(self, limit: int = 100) -> List[Signal]:
        """Get recent signal history"""
        with self._lock:
            return self.signal_history[-limit:] if self.signal_history else []
    
    def reset_strategy(self, strategy_name: str) -> bool:
        """Reset a specific strategy"""
        try:
            if strategy_name not in self.strategies:
                self.logger.error(f"Strategy {strategy_name} not found")
                return False
            
            with self._lock:
                self.strategies[strategy_name].reset()
                # Reset performance metrics
                self.performance_metrics[strategy_name] = {
                    'total_signals': 0,
                    'successful_signals': 0,
                    'total_pnl': 0.0,
                    'win_rate': 0.0,
                    'avg_confidence': 0.0,
                    'last_signal_time': None
                }
            
            self.logger.info(f"Strategy {strategy_name} reset successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to reset strategy {strategy_name}: {e}")
            return False
    
    def start(self):
        """Start the strategy manager"""
        try:
            self.is_running = True
            
            # Start all registered strategies
            with self._lock:
                for strategy_name, strategy in self.strategies.items():
                    if strategy_name in self.active_strategies:
                        strategy.start()
            
            self.logger.info("Strategy Manager started")
            
        except Exception as e:
            self.logger.error(f"Failed to start Strategy Manager: {e}")
    
    def stop(self):
        """Stop the strategy manager"""
        try:
            self.is_running = False
            
            # Stop all strategies
            with self._lock:
                for strategy in self.strategies.values():
                    strategy.stop()
            
            # Shutdown executor
            self.executor.shutdown(wait=True)
            
            self.logger.info("Strategy Manager stopped")
            
        except Exception as e:
            self.logger.error(f"Failed to stop Strategy Manager: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status of strategy manager"""
        try:
            with self._lock:
                return {
                    'is_running': self.is_running,
                    'total_strategies': len(self.strategies),
                    'active_strategies': len(self.active_strategies),
                    'strategy_list': list(self.strategies.keys()),
                    'active_strategy_list': self.active_strategies.copy(),
                    'total_signals_generated': len(self.signal_history),
                    'strategy_weights': self.strategy_weights.copy(),
                    'performance_summary': {
                        name: {
                            'total_signals': metrics['total_signals'],
                            'avg_confidence': metrics['avg_confidence'],
                            'last_signal_time': metrics['last_signal_time']
                        }
                        for name, metrics in self.performance_metrics.items()
                    }
                }
                
        except Exception as e:
            self.logger.error(f"Failed to get strategy manager status: {e}")
            return {'error': str(e)}
    
    def export_configuration(self) -> Dict[str, Any]:
        """Export current strategy configuration"""
        try:
            config_data = {
                'strategies': {},
                'weights': self.strategy_weights.copy(),
                'active_strategies': self.active_strategies.copy()
            }
            
            for name, strategy in self.strategies.items():
                config_data['strategies'][name] = {
                    'strategy_type': strategy.config.strategy_type,
                    'parameters': strategy.config.parameters,
                    'position_size': strategy.config.position_size,
                    'stop_loss': strategy.config.stop_loss,
                    'take_profit': strategy.config.take_profit,
                    'enabled': strategy.config.enabled
                }
            
            return config_data
            
        except Exception as e:
            self.logger.error(f"Failed to export configuration: {e}")
            return {}
    
    def import_configuration(self, config_data: Dict[str, Any]) -> bool:
        """Import strategy configuration"""
        try:
            # Clear existing strategies
            self.stop()
            with self._lock:
                self.strategies.clear()
                self.active_strategies.clear()
                self.strategy_weights.clear()
                self.performance_metrics.clear()
            
            # Import strategies
            strategies_config = config_data.get('strategies', {})
            weights = config_data.get('weights', {})
            active_strategies = config_data.get('active_strategies', [])
            
            for name, strategy_config in strategies_config.items():
                config = StrategyConfig(
                    name=name,
                    strategy_type=strategy_config['strategy_type'],
                    parameters=strategy_config['parameters'],
                    position_size=strategy_config.get('position_size', 10000),
                    stop_loss=strategy_config.get('stop_loss', 0.02),
                    take_profit=strategy_config.get('take_profit', 0.04),
                    enabled=strategy_config.get('enabled', True)
                )
                
                weight = weights.get(name, 1.0)
                self.register_strategy(name, config, weight)
                
                if name in active_strategies:
                    self.activate_strategy(name)
            
            self.logger.info(f"Configuration imported successfully: {len(strategies_config)} strategies")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to import configuration: {e}")
            return False