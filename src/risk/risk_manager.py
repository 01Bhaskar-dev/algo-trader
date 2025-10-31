"""
Comprehensive Risk Management System for Algorithmic Trading Platform
Handles position sizing, drawdown limits, portfolio rebalancing, and risk monitoring
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from enum import Enum
import logging
import json
from threading import Lock
import warnings
warnings.filterwarnings('ignore')

from ..portfolio.portfolio_manager import PortfolioManager, Trade, Position
from ..utils.logger import get_logger

logger = get_logger(__name__)

class RiskLevel(Enum):
    """Risk level enumeration"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class AlertType(Enum):
    """Alert type enumeration"""
    DRAWDOWN_WARNING = "drawdown_warning"
    DRAWDOWN_LIMIT = "drawdown_limit"
    POSITION_LIMIT = "position_limit"
    CONCENTRATION_RISK = "concentration_risk"
    VOLATILITY_SPIKE = "volatility_spike"
    MARGIN_CALL = "margin_call"
    CORRELATION_RISK = "correlation_risk"

@dataclass
class RiskLimits:
    """Risk limits configuration"""
    max_portfolio_risk: float = 0.02  # 2% portfolio risk per trade
    max_position_size: float = 0.1    # 10% max position size
    max_sector_exposure: float = 0.3   # 30% max sector exposure
    max_drawdown_warning: float = 0.05 # 5% drawdown warning
    max_drawdown_limit: float = 0.1    # 10% max drawdown limit
    max_correlation: float = 0.7       # Max correlation between positions
    max_leverage: float = 2.0          # Max leverage ratio
    min_liquidity_ratio: float = 0.1   # Min cash ratio
    var_limit: float = 0.05           # 5% VaR limit
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class RiskMetrics:
    """Current risk metrics"""
    portfolio_var: float
    portfolio_volatility: float
    max_drawdown: float
    current_drawdown: float
    leverage_ratio: float
    concentration_risk: float
    liquidity_ratio: float
    correlation_risk: float
    risk_level: RiskLevel
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        result['risk_level'] = self.risk_level.value
        return result

@dataclass
class RiskAlert:
    """Risk alert structure"""
    timestamp: datetime
    alert_type: AlertType
    severity: RiskLevel
    message: str
    current_value: float
    limit_value: float
    symbol: Optional[str] = None
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        result['alert_type'] = self.alert_type.value
        result['severity'] = self.severity.value
        return result

class PositionSizer:
    """Advanced position sizing algorithms"""
    
    @staticmethod
    def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly Criterion position size"""
        if avg_loss <= 0 or win_rate <= 0:
            return 0.0
        
        win_loss_ratio = avg_win / abs(avg_loss)
        kelly_fraction = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        # Cap at 25% for safety
        return max(0, min(kelly_fraction, 0.25))
    
    @staticmethod
    def fixed_fractional(portfolio_value: float, risk_per_trade: float, 
                        entry_price: float, stop_loss: float) -> int:
        """Fixed fractional position sizing"""
        if stop_loss >= entry_price or risk_per_trade <= 0:
            return 0
        
        risk_amount = portfolio_value * risk_per_trade
        risk_per_share = entry_price - stop_loss
        
        return int(risk_amount / risk_per_share)
    
    @staticmethod
    def volatility_adjusted(portfolio_value: float, target_volatility: float,
                          price_volatility: float, price: float) -> int:
        """Volatility-adjusted position sizing"""
        if price_volatility <= 0:
            return 0
        
        position_value = portfolio_value * (target_volatility / price_volatility)
        return int(position_value / price)
    
    @staticmethod
    def atr_based(portfolio_value: float, atr: float, price: float,
                 atr_multiplier: float = 2.0, risk_percent: float = 0.02) -> int:
        """ATR-based position sizing"""
        if atr <= 0:
            return 0
        
        risk_amount = portfolio_value * risk_percent
        risk_per_share = atr * atr_multiplier
        
        return int(risk_amount / risk_per_share)

class CorrelationAnalyzer:
    """Portfolio correlation analysis"""
    
    def __init__(self, lookback_days: int = 30):
        self.lookback_days = lookback_days
        self.price_history: Dict[str, List[float]] = {}
        self.correlation_matrix: Optional[pd.DataFrame] = None
    
    def update_prices(self, symbol: str, price: float):
        """Update price history for correlation calculation"""
        if symbol not in self.price_history:
            self.price_history[symbol] = []
        
        self.price_history[symbol].append(price)
        
        # Keep only recent history
        if len(self.price_history[symbol]) > self.lookback_days:
            self.price_history[symbol] = self.price_history[symbol][-self.lookback_days:]
    
    def calculate_correlations(self) -> pd.DataFrame:
        """Calculate correlation matrix"""
        if len(self.price_history) < 2:
            return pd.DataFrame()
        
        # Create DataFrame from price history
        min_length = min(len(prices) for prices in self.price_history.values())
        if min_length < 10:  # Need minimum data points
            return pd.DataFrame()
        
        data = {}
        for symbol, prices in self.price_history.items():
            data[symbol] = prices[-min_length:]
        
        df = pd.DataFrame(data)
        returns = df.pct_change().dropna()
        
        if len(returns) < 5:
            return pd.DataFrame()
        
        self.correlation_matrix = returns.corr()
        return self.correlation_matrix
    
    def get_max_correlation(self, exclude_symbol: Optional[str] = None) -> float:
        """Get maximum correlation in portfolio"""
        if self.correlation_matrix is None or self.correlation_matrix.empty:
            return 0.0
        
        # Create a copy and exclude diagonal and specified symbol
        corr_copy = self.correlation_matrix.copy()
        np.fill_diagonal(corr_copy.values, 0)
        
        if exclude_symbol and exclude_symbol in corr_copy.columns:
            corr_copy = corr_copy.drop(exclude_symbol, axis=0).drop(exclude_symbol, axis=1)
        
        if corr_copy.empty:
            return 0.0
        
        return corr_copy.abs().max().max()

class RiskManager:
    """Main risk management class"""
    
    def __init__(self, portfolio_manager: PortfolioManager, risk_limits: RiskLimits):
        self.portfolio_manager = portfolio_manager
        self.risk_limits = risk_limits
        self.position_sizer = PositionSizer()
        self.correlation_analyzer = CorrelationAnalyzer()
        
        # Risk tracking
        self.alerts: List[RiskAlert] = []
        self.risk_history: List[RiskMetrics] = []
        self.lock = Lock()
        
        # Portfolio tracking for risk calculations
        self.portfolio_values: List[float] = []
        self.returns: List[float] = []
        
        logger.info("RiskManager initialized")
    
    def check_pre_trade_risk(self, symbol: str, action: str, quantity: int, 
                           price: float) -> Tuple[bool, List[str]]:
        """Check if trade passes risk checks before execution"""
        warnings = []
        
        # Get current portfolio metrics
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        
        if action == 'buy':
            # Position size check
            trade_value = quantity * price
            position_size_ratio = trade_value / portfolio_metrics.total_value
            
            if position_size_ratio > self.risk_limits.max_position_size:
                warnings.append(f"Position size {position_size_ratio:.2%} exceeds limit {self.risk_limits.max_position_size:.2%}")
                return False, warnings
            
            # Portfolio risk check
            portfolio_risk = self._calculate_portfolio_risk_impact(symbol, quantity, price)
            if portfolio_risk > self.risk_limits.max_portfolio_risk:
                warnings.append(f"Portfolio risk {portfolio_risk:.2%} exceeds limit {self.risk_limits.max_portfolio_risk:.2%}")
                return False, warnings
            
            # Liquidity check
            remaining_cash = portfolio_metrics.cash - trade_value
            liquidity_ratio = remaining_cash / portfolio_metrics.total_value
            
            if liquidity_ratio < self.risk_limits.min_liquidity_ratio:
                warnings.append(f"Liquidity ratio {liquidity_ratio:.2%} below minimum {self.risk_limits.min_liquidity_ratio:.2%}")
                return False, warnings
            
            # Correlation check
            self.correlation_analyzer.update_prices(symbol, price)
            max_correlation = self.correlation_analyzer.get_max_correlation(symbol)
            
            if max_correlation > self.risk_limits.max_correlation:
                warnings.append(f"Portfolio correlation {max_correlation:.2f} exceeds limit {self.risk_limits.max_correlation:.2f}")
        
        return True, warnings
    
    def calculate_position_size(self, symbol: str, entry_price: float, 
                              stop_loss: Optional[float] = None,
                              method: str = 'fixed_fractional') -> int:
        """Calculate optimal position size"""
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        
        if method == 'fixed_fractional' and stop_loss:
            return self.position_sizer.fixed_fractional(
                portfolio_metrics.total_value,
                self.risk_limits.max_portfolio_risk,
                entry_price,
                stop_loss
            )
        
        elif method == 'volatility_adjusted':
            # Use historical volatility (simplified)
            target_vol = 0.02  # 2% target volatility
            price_vol = 0.03   # Assume 3% price volatility (should be calculated from data)
            
            return self.position_sizer.volatility_adjusted(
                portfolio_metrics.total_value,
                target_vol,
                price_vol,
                entry_price
            )
        
        else:
            # Default: fixed percentage
            max_position_value = portfolio_metrics.total_value * self.risk_limits.max_position_size
            return int(max_position_value / entry_price)
    
    def update_risk_metrics(self) -> RiskMetrics:
        """Update and return current risk metrics"""
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        
        # Update portfolio value history
        self.portfolio_values.append(portfolio_metrics.total_value)
        if len(self.portfolio_values) > 252:  # Keep 1 year of data
            self.portfolio_values = self.portfolio_values[-252:]
        
        # Calculate returns
        if len(self.portfolio_values) > 1:
            daily_return = (self.portfolio_values[-1] - self.portfolio_values[-2]) / self.portfolio_values[-2]
            self.returns.append(daily_return)
            if len(self.returns) > 252:
                self.returns = self.returns[-252:]
        
        # Calculate risk metrics
        portfolio_var = self._calculate_var() if len(self.returns) > 10 else 0.0
        portfolio_volatility = np.std(self.returns) * np.sqrt(252) if len(self.returns) > 1 else 0.0
        max_drawdown, current_drawdown = self._calculate_drawdown()
        leverage_ratio = self._calculate_leverage_ratio()
        concentration_risk = self._calculate_concentration_risk()
        liquidity_ratio = portfolio_metrics.cash / portfolio_metrics.total_value
        correlation_risk = self.correlation_analyzer.get_max_correlation()
        
        # Determine risk level
        risk_level = self._determine_risk_level(
            current_drawdown, portfolio_var, concentration_risk, correlation_risk
        )
        
        risk_metrics = RiskMetrics(
            portfolio_var=portfolio_var,
            portfolio_volatility=portfolio_volatility,
            max_drawdown=max_drawdown,
            current_drawdown=current_drawdown,
            leverage_ratio=leverage_ratio,
            concentration_risk=concentration_risk,
            liquidity_ratio=liquidity_ratio,
            correlation_risk=correlation_risk,
            risk_level=risk_level
        )
        
        # Store in history
        with self.lock:
            self.risk_history.append(risk_metrics)
            if len(self.risk_history) > 1000:  # Keep last 1000 records
                self.risk_history = self.risk_history[-1000:]
        
        # Check for alerts
        self._check_risk_alerts(risk_metrics)
        
        return risk_metrics
    
    def _calculate_portfolio_risk_impact(self, symbol: str, quantity: int, price: float) -> float:
        """Calculate impact of new position on portfolio risk"""
        # Simplified risk calculation - in practice, would use more sophisticated models
        trade_value = quantity * price
        portfolio_value = self.portfolio_manager.get_portfolio_metrics().total_value
        
        # Assume 2% daily volatility for new position
        position_risk = trade_value * 0.02
        return position_risk / portfolio_value
    
    def _calculate_var(self, confidence: float = 0.95) -> float:
        """Calculate Value at Risk"""
        if len(self.returns) < 10:
            return 0.0
        
        return abs(np.percentile(self.returns, (1 - confidence) * 100))
    
    def _calculate_drawdown(self) -> Tuple[float, float]:
        """Calculate maximum and current drawdown"""
        if len(self.portfolio_values) < 2:
            return 0.0, 0.0
        
        values = np.array(self.portfolio_values)
        peak = np.maximum.accumulate(values)
        drawdown = (values - peak) / peak
        
        max_drawdown = abs(drawdown.min())
        current_drawdown = abs(drawdown[-1])
        
        return max_drawdown, current_drawdown
    
    def _calculate_leverage_ratio(self) -> float:
        """Calculate current leverage ratio"""
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        
        if portfolio_metrics.cash <= 0:
            return float('inf')
        
        return portfolio_metrics.total_value / portfolio_metrics.cash
    
    def _calculate_concentration_risk(self) -> float:
        """Calculate portfolio concentration risk"""
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        
        if not self.portfolio_manager.positions:
            return 0.0
        
        # Calculate Herfindahl-Hirschman Index
        total_value = portfolio_metrics.positions_value
        if total_value <= 0:
            return 0.0
        
        hhi = 0.0
        for position in self.portfolio_manager.positions.values():
            if position.quantity > 0:
                weight = (position.quantity * position.avg_price) / total_value
                hhi += weight ** 2
        
        return hhi
    
    def _determine_risk_level(self, drawdown: float, var: float, 
                            concentration: float, correlation: float) -> RiskLevel:
        """Determine overall risk level"""
        risk_score = 0
        
        # Drawdown risk
        if drawdown > self.risk_limits.max_drawdown_limit:
            risk_score += 3
        elif drawdown > self.risk_limits.max_drawdown_warning:
            risk_score += 2
        elif drawdown > self.risk_limits.max_drawdown_warning * 0.5:
            risk_score += 1
        
        # VaR risk
        if var > self.risk_limits.var_limit:
            risk_score += 2
        elif var > self.risk_limits.var_limit * 0.7:
            risk_score += 1
        
        # Concentration risk
        if concentration > 0.5:  # High concentration
            risk_score += 2
        elif concentration > 0.3:
            risk_score += 1
        
        # Correlation risk
        if correlation > self.risk_limits.max_correlation:
            risk_score += 1
        
        # Determine level
        if risk_score >= 6:
            return RiskLevel.CRITICAL
        elif risk_score >= 4:
            return RiskLevel.HIGH
        elif risk_score >= 2:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def _check_risk_alerts(self, metrics: RiskMetrics):
        """Check for risk alerts and generate notifications"""
        current_time = datetime.now()
        
        # Drawdown alerts
        if metrics.current_drawdown > self.risk_limits.max_drawdown_limit:
            alert = RiskAlert(
                timestamp=current_time,
                alert_type=AlertType.DRAWDOWN_LIMIT,
                severity=RiskLevel.CRITICAL,
                message=f"Portfolio drawdown {metrics.current_drawdown:.2%} exceeds limit {self.risk_limits.max_drawdown_limit:.2%}",
                current_value=metrics.current_drawdown,
                limit_value=self.risk_limits.max_drawdown_limit
            )
            self._add_alert(alert)
        
        elif metrics.current_drawdown > self.risk_limits.max_drawdown_warning:
            alert = RiskAlert(
                timestamp=current_time,
                alert_type=AlertType.DRAWDOWN_WARNING,
                severity=RiskLevel.HIGH,
                message=f"Portfolio drawdown {metrics.current_drawdown:.2%} exceeds warning level {self.risk_limits.max_drawdown_warning:.2%}",
                current_value=metrics.current_drawdown,
                limit_value=self.risk_limits.max_drawdown_warning
            )
            self._add_alert(alert)
        
        # Concentration risk alert
        if metrics.concentration_risk > 0.5:
            alert = RiskAlert(
                timestamp=current_time,
                alert_type=AlertType.CONCENTRATION_RISK,
                severity=RiskLevel.HIGH,
                message=f"High portfolio concentration detected: {metrics.concentration_risk:.2f}",
                current_value=metrics.concentration_risk,
                limit_value=0.5
            )
            self._add_alert(alert)
        
        # Correlation risk alert
        if metrics.correlation_risk > self.risk_limits.max_correlation:
            alert = RiskAlert(
                timestamp=current_time,
                alert_type=AlertType.CORRELATION_RISK,
                severity=RiskLevel.MEDIUM,
                message=f"High portfolio correlation: {metrics.correlation_risk:.2f}",
                current_value=metrics.correlation_risk,
                limit_value=self.risk_limits.max_correlation
            )
            self._add_alert(alert)
        
        # Liquidity alert
        if metrics.liquidity_ratio < self.risk_limits.min_liquidity_ratio:
            alert = RiskAlert(
                timestamp=current_time,
                alert_type=AlertType.MARGIN_CALL,
                severity=RiskLevel.HIGH,
                message=f"Low liquidity ratio: {metrics.liquidity_ratio:.2%}",
                current_value=metrics.liquidity_ratio,
                limit_value=self.risk_limits.min_liquidity_ratio
            )
            self._add_alert(alert)
    
    def _add_alert(self, alert: RiskAlert):
        """Add alert to the list"""
        with self.lock:
            self.alerts.append(alert)
            # Keep only recent alerts (last 100)
            if len(self.alerts) > 100:
                self.alerts = self.alerts[-100:]
        
        logger.warning(f"Risk Alert: {alert.message}")
    
    def get_recent_alerts(self, hours: int = 24) -> List[RiskAlert]:
        """Get recent alerts"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with self.lock:
            return [alert for alert in self.alerts if alert.timestamp >= cutoff_time]
    
    def should_close_positions(self) -> bool:
        """Determine if positions should be closed due to risk"""
        metrics = self.update_risk_metrics()
        
        # Close positions if critical risk level or severe drawdown
        return (metrics.risk_level == RiskLevel.CRITICAL or 
                metrics.current_drawdown > self.risk_limits.max_drawdown_limit)
    
    def rebalance_portfolio(self, target_weights: Dict[str, float]) -> List[Trade]:
        """Rebalance portfolio to target weights"""
        portfolio_metrics = self.portfolio_manager.get_portfolio_metrics()
        current_positions = self.portfolio_manager.positions
        
        rebalance_trades = []
        total_value = portfolio_metrics.total_value
        
        for symbol, target_weight in target_weights.items():
            target_value = total_value * target_weight
            
            current_position = current_positions.get(symbol)
            current_value = 0.0
            
            if current_position and current_position.quantity > 0:
                current_value = current_position.quantity * current_position.avg_price
            
            value_diff = target_value - current_value
            
            # Only rebalance if difference is significant (>1% of portfolio)
            if abs(value_diff) > total_value * 0.01:
                # This would need current market price - simplified here
                # In practice, would get current price from data manager
                current_price = current_position.avg_price if current_position else 100.0
                
                if value_diff > 0:  # Need to buy
                    quantity = int(value_diff / current_price)
                    if quantity > 0:
                        trade = Trade(
                            symbol=symbol,
                            action='buy',
                            quantity=quantity,
                            price=current_price,
                            timestamp=datetime.now()
                        )
                        rebalance_trades.append(trade)
                
                else:  # Need to sell
                    quantity = int(abs(value_diff) / current_price)
                    if current_position and quantity <= current_position.quantity:
                        trade = Trade(
                            symbol=symbol,
                            action='sell',
                            quantity=quantity,
                            price=current_price,
                            timestamp=datetime.now()
                        )
                        rebalance_trades.append(trade)
        
        return rebalance_trades
    
    def get_risk_report(self) -> Dict[str, Any]:
        """Generate comprehensive risk report"""
        metrics = self.update_risk_metrics()
        recent_alerts = self.get_recent_alerts()
        
        return {
            'current_metrics': metrics.to_dict(),
            'risk_limits': self.risk_limits.to_dict(),
            'recent_alerts': [alert.to_dict() for alert in recent_alerts],
            'alert_count_24h': len(recent_alerts),
            'recommendations': self._generate_risk_recommendations(metrics)
        }
    
    def _generate_risk_recommendations(self, metrics: RiskMetrics) -> List[str]:
        """Generate risk management recommendations"""
        recommendations = []
        
        if metrics.current_drawdown > self.risk_limits.max_drawdown_warning:
            recommendations.append("Consider reducing position sizes due to high drawdown")
        
        if metrics.concentration_risk > 0.4:
            recommendations.append("Diversify portfolio to reduce concentration risk")
        
        if metrics.correlation_risk > self.risk_limits.max_correlation:
            recommendations.append("Reduce correlated positions to lower portfolio correlation")
        
        if metrics.liquidity_ratio < self.risk_limits.min_liquidity_ratio * 1.5:
            recommendations.append("Increase cash reserves for better liquidity")
        
        if metrics.portfolio_var > self.risk_limits.var_limit:
            recommendations.append("Reduce portfolio risk exposure")
        
        if not recommendations:
            recommendations.append("Risk levels are within acceptable limits")
        
        return recommendations
    
    def export_risk_data(self, filepath: str):
        """Export risk data to file"""
        data = {
            'risk_history': [metrics.to_dict() for metrics in self.risk_history],
            'alerts': [alert.to_dict() for alert in self.alerts],
            'risk_limits': self.risk_limits.to_dict()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Risk data exported to {filepath}")