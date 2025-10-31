"""
RSI (Relative Strength Index) Trading Strategy
"""
from typing import Dict, List
import pandas as pd
import numpy as np
import talib

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from datetime import datetime

class RSIStrategy(BaseStrategy):
    """
    RSI-based trading strategy
    
    Strategy Logic:
    - Buy when RSI < oversold_threshold (default: 30) and trending up
    - Sell when RSI > overbought_threshold (default: 70) and trending down
    - Use additional filters like volume and price action confirmation
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # RSI-specific parameters
        self.rsi_period = config.parameters.get('rsi_period', 14)
        self.oversold_threshold = config.parameters.get('oversold_threshold', 30)
        self.overbought_threshold = config.parameters.get('overbought_threshold', 70)
        self.rsi_smoothing = config.parameters.get('rsi_smoothing', 3)  # SMA of RSI
        
        # Additional filters
        self.volume_filter = config.parameters.get('volume_filter', True)
        self.volume_multiplier = config.parameters.get('volume_multiplier', 1.5)
        self.price_confirmation = config.parameters.get('price_confirmation', True)
        
        # Signal strength parameters
        self.min_confidence = config.parameters.get('min_confidence', 0.6)
        self.extreme_oversold = config.parameters.get('extreme_oversold', 20)
        self.extreme_overbought = config.parameters.get('extreme_overbought', 80)
        
        self.logger.info(f"RSI Strategy initialized with period={self.rsi_period}, "
                        f"oversold={self.oversold_threshold}, overbought={self.overbought_threshold}")
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate RSI and related indicators"""
        try:
            df = data.copy()
            
            # Calculate RSI
            df['rsi'] = talib.RSI(df['close'].values, timeperiod=self.rsi_period)
            
            # Calculate smoothed RSI
            df['rsi_smooth'] = df['rsi'].rolling(window=self.rsi_smoothing).mean()
            
            # RSI momentum (rate of change)
            df['rsi_momentum'] = df['rsi'].diff()
            df['rsi_momentum_smooth'] = df['rsi_momentum'].rolling(window=3).mean()
            
            # Volume indicators
            if self.volume_filter:
                df['volume_sma'] = df['volume'].rolling(window=20).mean()
                df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Price action indicators
            if self.price_confirmation:
                # Higher highs and lower lows
                df['high_20'] = df['high'].rolling(window=20).max()
                df['low_20'] = df['low'].rolling(window=20).min()
                
                # Price momentum
                df['price_momentum'] = df['close'].pct_change(periods=5)
                
                # Bollinger Bands for volatility context
                df['bb_middle'] = df['close'].rolling(window=20).mean()
                df['bb_std'] = df['close'].rolling(window=20).std()
                df['bb_upper'] = df['bb_middle'] + (2 * df['bb_std'])
                df['bb_lower'] = df['bb_middle'] - (2 * df['bb_std'])
                df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            
            # Support and resistance levels
            df['resistance'] = df['high'].rolling(window=10).max()
            df['support'] = df['low'].rolling(window=10).min()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to calculate RSI indicators: {e}")
            return data
    
    async def generate_signals(self, market_data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate RSI-based trading signals"""
        signals = []
        
        try:
            for symbol, data in market_data.items():
                if len(data) < self.get_required_data_length():
                    continue
                
                # Preprocess and calculate indicators
                processed_data = self.preprocess_data(data)
                df = self.calculate_indicators(processed_data)
                
                # Get latest values
                latest = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else latest
                
                # Skip if RSI is NaN
                if pd.isna(latest['rsi']) or pd.isna(prev['rsi']):
                    continue
                
                # Generate signals
                signal = self._analyze_rsi_signal(symbol, df, latest, prev)
                
                if signal and self.validate_signal(signal):
                    signals.append(signal)
                    self.signals_history.append(signal)
            
            return signals
            
        except Exception as e:
            self.logger.error(f"Failed to generate RSI signals: {e}")
            return []
    
    def _analyze_rsi_signal(self, symbol: str, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> Signal:
        """Analyze RSI conditions and generate signal"""
        try:
            current_rsi = latest['rsi']
            prev_rsi = prev['rsi']
            rsi_momentum = latest['rsi_momentum_smooth']
            
            current_price = latest['close']
            
            # Initialize signal parameters
            action = 'HOLD'
            confidence = 0.0
            quantity = 0
            metadata = {
                'rsi': current_rsi,
                'rsi_momentum': rsi_momentum,
                'price': current_price
            }
            
            # Check for BUY conditions
            if self._check_buy_conditions(df, latest, prev):
                action = 'BUY'
                confidence = self._calculate_buy_confidence(df, latest, prev)
                quantity = self._calculate_position_size(symbol, current_price)
                
                metadata.update({
                    'signal_type': 'RSI_OVERSOLD_REVERSAL',
                    'rsi_level': 'oversold',
                    'entry_reason': self._get_buy_reason(latest, prev)
                })
            
            # Check for SELL conditions
            elif self._check_sell_conditions(df, latest, prev):
                action = 'SELL'
                confidence = self._calculate_sell_confidence(df, latest, prev)
                
                # Check if we have a position to sell
                position = self.positions.get(symbol, {})
                if position.get('quantity', 0) > 0:
                    quantity = position['quantity']
                else:
                    # No position to sell, skip signal
                    return None
                
                metadata.update({
                    'signal_type': 'RSI_OVERBOUGHT_REVERSAL',
                    'rsi_level': 'overbought',
                    'exit_reason': self._get_sell_reason(latest, prev)
                })
            
            # Only return signal if confidence meets minimum threshold
            if confidence >= self.min_confidence and action != 'HOLD':
                return Signal(
                    symbol=symbol,
                    action=action,
                    confidence=confidence,
                    price=current_price,
                    quantity=quantity,
                    timestamp=datetime.now(),
                    strategy_name=self.config.name,
                    metadata=metadata
                )
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to analyze RSI signal for {symbol}: {e}")
            return None
    
    def _check_buy_conditions(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if RSI buy conditions are met"""
        try:
            current_rsi = latest['rsi']
            prev_rsi = prev['rsi']
            rsi_momentum = latest['rsi_momentum_smooth']
            
            # Primary condition: RSI in oversold territory and turning up
            rsi_oversold = current_rsi < self.oversold_threshold
            rsi_turning_up = rsi_momentum > 0 and current_rsi > prev_rsi
            
            if not (rsi_oversold or (current_rsi < 40 and rsi_turning_up)):
                return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # Price confirmation
            if self.price_confirmation:
                # Price should be near support or showing bullish momentum
                near_support = latest['close'] <= latest['support'] * 1.02
                bullish_momentum = latest['price_momentum'] > -0.02  # Not falling too fast
                
                if not (near_support or bullish_momentum):
                    return False
            
            # Additional filters
            # Don't buy if already in a strong downtrend
            if len(df) >= 10:
                recent_trend = (latest['close'] - df.iloc[-10]['close']) / df.iloc[-10]['close']
                if recent_trend < -0.05:  # More than 5% down in 10 periods
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking buy conditions: {e}")
            return False
    
    def _check_sell_conditions(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if RSI sell conditions are met"""
        try:
            current_rsi = latest['rsi']
            prev_rsi = prev['rsi']
            rsi_momentum = latest['rsi_momentum_smooth']
            
            # Primary condition: RSI in overbought territory and turning down
            rsi_overbought = current_rsi > self.overbought_threshold
            rsi_turning_down = rsi_momentum < 0 and current_rsi < prev_rsi
            
            if not (rsi_overbought or (current_rsi > 60 and rsi_turning_down)):
                return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # Price confirmation
            if self.price_confirmation:
                # Price should be near resistance or showing bearish momentum
                near_resistance = latest['close'] >= latest['resistance'] * 0.98
                bearish_momentum = latest['price_momentum'] < 0.02  # Not rising too fast
                
                if not (near_resistance or bearish_momentum):
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking sell conditions: {e}")
            return False
    
    def _calculate_buy_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for buy signal"""
        try:
            confidence = 0.0
            
            current_rsi = latest['rsi']
            rsi_momentum = latest['rsi_momentum_smooth']
            
            # Base confidence from RSI level
            if current_rsi <= self.extreme_oversold:
                confidence += 0.4  # Very oversold
            elif current_rsi <= self.oversold_threshold:
                confidence += 0.3  # Oversold
            else:
                confidence += 0.2  # Approaching oversold
            
            # RSI momentum confirmation
            if rsi_momentum > 2:
                confidence += 0.2  # Strong upward momentum
            elif rsi_momentum > 0:
                confidence += 0.1  # Positive momentum
            
            # Volume confirmation
            if self.volume_filter and latest.get('volume_ratio', 1.0) > 2.0:
                confidence += 0.15  # High volume
            elif self.volume_filter and latest.get('volume_ratio', 1.0) > self.volume_multiplier:
                confidence += 0.1  # Above average volume
            
            # Price action confirmation
            if self.price_confirmation:
                if latest.get('bb_position', 0.5) < 0.2:  # Near lower Bollinger Band
                    confidence += 0.1
                if latest['close'] <= latest['support'] * 1.01:  # Near support
                    confidence += 0.1
            
            # Trend context
            if len(df) >= 20:
                medium_trend = (latest['close'] - df.iloc[-20]['close']) / df.iloc[-20]['close']
                if medium_trend > 0:  # Overall uptrend
                    confidence += 0.05
            
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating buy confidence: {e}")
            return 0.0
    
    def _calculate_sell_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for sell signal"""
        try:
            confidence = 0.0
            
            current_rsi = latest['rsi']
            rsi_momentum = latest['rsi_momentum_smooth']
            
            # Base confidence from RSI level
            if current_rsi >= self.extreme_overbought:
                confidence += 0.4  # Very overbought
            elif current_rsi >= self.overbought_threshold:
                confidence += 0.3  # Overbought
            else:
                confidence += 0.2  # Approaching overbought
            
            # RSI momentum confirmation
            if rsi_momentum < -2:
                confidence += 0.2  # Strong downward momentum
            elif rsi_momentum < 0:
                confidence += 0.1  # Negative momentum
            
            # Volume confirmation
            if self.volume_filter and latest.get('volume_ratio', 1.0) > 2.0:
                confidence += 0.15  # High volume
            elif self.volume_filter and latest.get('volume_ratio', 1.0) > self.volume_multiplier:
                confidence += 0.1  # Above average volume
            
            # Price action confirmation
            if self.price_confirmation:
                if latest.get('bb_position', 0.5) > 0.8:  # Near upper Bollinger Band
                    confidence += 0.1
                if latest['close'] >= latest['resistance'] * 0.99:  # Near resistance
                    confidence += 0.1
            
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating sell confidence: {e}")
            return 0.0
    
    def _calculate_position_size(self, symbol: str, price: float) -> int:
        """Calculate position size based on available capital and risk management"""
        try:
            # Use configured position size
            position_value = self.config.position_size
            
            # Calculate quantity
            quantity = int(position_value / price)
            
            # Ensure minimum quantity
            return max(quantity, 1)
            
        except Exception as e:
            self.logger.error(f"Error calculating position size for {symbol}: {e}")
            return 1
    
    def _get_buy_reason(self, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for buy signal"""
        reasons = []
        
        if latest['rsi'] <= self.extreme_oversold:
            reasons.append("Extremely oversold RSI")
        elif latest['rsi'] <= self.oversold_threshold:
            reasons.append("Oversold RSI")
        
        if latest['rsi_momentum_smooth'] > 0:
            reasons.append("RSI turning up")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume")
        
        return ", ".join(reasons) if reasons else "RSI buy conditions met"
    
    def _get_sell_reason(self, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for sell signal"""
        reasons = []
        
        if latest['rsi'] >= self.extreme_overbought:
            reasons.append("Extremely overbought RSI")
        elif latest['rsi'] >= self.overbought_threshold:
            reasons.append("Overbought RSI")
        
        if latest['rsi_momentum_smooth'] < 0:
            reasons.append("RSI turning down")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume")
        
        return ", ".join(reasons) if reasons else "RSI sell conditions met"
    
    def get_required_data_length(self) -> int:
        """Return minimum data length required for RSI calculation"""
        return max(50, self.rsi_period + 20)  # RSI period + buffer for other indicators