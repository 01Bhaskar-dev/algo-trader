"""
SMA (Simple Moving Average) Crossover Trading Strategy
"""
from typing import Dict, List
import pandas as pd
import numpy as np
import talib

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from datetime import datetime

class SMAStrategy(BaseStrategy):
    """
    SMA Crossover trading strategy
    
    Strategy Logic:
    - Buy when fast SMA crosses above slow SMA (Golden Cross)
    - Sell when fast SMA crosses below slow SMA (Death Cross)
    - Use additional filters like volume, trend strength, and momentum
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # SMA-specific parameters
        self.fast_period = config.parameters.get('fast_period', 20)
        self.slow_period = config.parameters.get('slow_period', 50)
        self.signal_period = config.parameters.get('signal_period', 9)  # Signal line SMA
        
        # Trend filters
        self.trend_filter = config.parameters.get('trend_filter', True)
        self.trend_period = config.parameters.get('trend_period', 200)  # Long-term trend
        
        # Volume and momentum filters
        self.volume_filter = config.parameters.get('volume_filter', True)
        self.volume_period = config.parameters.get('volume_period', 20)
        self.volume_multiplier = config.parameters.get('volume_multiplier', 1.2)
        
        self.momentum_filter = config.parameters.get('momentum_filter', True)
        self.momentum_period = config.parameters.get('momentum_period', 14)
        
        # Signal strength parameters
        self.min_confidence = config.parameters.get('min_confidence', 0.65)
        self.crossover_strength = config.parameters.get('crossover_strength', 0.005)  # Minimum % difference
        
        self.logger.info(f"SMA Strategy initialized with fast={self.fast_period}, "
                        f"slow={self.slow_period}, trend={self.trend_period}")
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate SMA and related indicators"""
        try:
            df = data.copy()
            
            # Calculate SMAs
            df['sma_fast'] = talib.SMA(df['close'].values, timeperiod=self.fast_period)
            df['sma_slow'] = talib.SMA(df['close'].values, timeperiod=self.slow_period)
            df['sma_signal'] = talib.SMA(df['close'].values, timeperiod=self.signal_period)
            
            # Trend filter
            if self.trend_filter:
                df['sma_trend'] = talib.SMA(df['close'].values, timeperiod=self.trend_period)
            
            # Calculate crossover signals
            df['sma_diff'] = df['sma_fast'] - df['sma_slow']
            df['sma_diff_pct'] = (df['sma_fast'] - df['sma_slow']) / df['sma_slow'] * 100
            
            # Crossover detection
            df['golden_cross'] = (df['sma_fast'] > df['sma_slow']) & (df['sma_fast'].shift(1) <= df['sma_slow'].shift(1))
            df['death_cross'] = (df['sma_fast'] < df['sma_slow']) & (df['sma_fast'].shift(1) >= df['sma_slow'].shift(1))
            
            # SMA slope (momentum)
            df['sma_fast_slope'] = df['sma_fast'].diff()
            df['sma_slow_slope'] = df['sma_slow'].diff()
            
            # Volume indicators
            if self.volume_filter:
                df['volume_sma'] = df['volume'].rolling(window=self.volume_period).mean()
                df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Momentum indicators
            if self.momentum_filter:
                df['rsi'] = talib.RSI(df['close'].values, timeperiod=self.momentum_period)
                df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(df['close'].values)
            
            # Price position relative to SMAs
            df['price_above_fast'] = df['close'] > df['sma_fast']
            df['price_above_slow'] = df['close'] > df['sma_slow']
            
            # Volatility context
            df['atr'] = talib.ATR(df['high'].values, df['low'].values, df['close'].values, timeperiod=14)
            df['volatility'] = df['close'].rolling(window=20).std()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to calculate SMA indicators: {e}")
            return data
    
    async def generate_signals(self, market_data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate SMA crossover trading signals"""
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
                
                # Skip if SMAs are NaN
                if pd.isna(latest['sma_fast']) or pd.isna(latest['sma_slow']):
                    continue
                
                # Generate signals
                signal = self._analyze_sma_signal(symbol, df, latest, prev)
                
                if signal and self.validate_signal(signal):
                    signals.append(signal)
                    self.signals_history.append(signal)
            
            return signals
            
        except Exception as e:
            self.logger.error(f"Failed to generate SMA signals: {e}")
            return []
    
    def _analyze_sma_signal(self, symbol: str, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> Signal:
        """Analyze SMA conditions and generate signal"""
        try:
            fast_sma = latest['sma_fast']
            slow_sma = latest['sma_slow']
            current_price = latest['close']
            
            # Initialize signal parameters
            action = 'HOLD'
            confidence = 0.0
            quantity = 0
            metadata = {
                'fast_sma': fast_sma,
                'slow_sma': slow_sma,
                'sma_diff_pct': latest['sma_diff_pct'],
                'price': current_price
            }
            
            # Check for Golden Cross (BUY signal)
            if self._check_golden_cross(df, latest, prev):
                action = 'BUY'
                confidence = self._calculate_buy_confidence(df, latest, prev)
                quantity = self._calculate_position_size(symbol, current_price)
                
                metadata.update({
                    'signal_type': 'GOLDEN_CROSS',
                    'crossover_strength': abs(latest['sma_diff_pct']),
                    'entry_reason': self._get_buy_reason(df, latest, prev)
                })
            
            # Check for Death Cross (SELL signal)
            elif self._check_death_cross(df, latest, prev):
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
                    'signal_type': 'DEATH_CROSS',
                    'crossover_strength': abs(latest['sma_diff_pct']),
                    'exit_reason': self._get_sell_reason(df, latest, prev)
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
            self.logger.error(f"Failed to analyze SMA signal for {symbol}: {e}")
            return None
    
    def _check_golden_cross(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if Golden Cross conditions are met"""
        try:
            # Primary condition: Fast SMA crosses above Slow SMA
            crossover = latest['golden_cross']
            
            if not crossover:
                return False
            
            # Ensure crossover strength is significant
            crossover_strength = abs(latest['sma_diff_pct'])
            if crossover_strength < self.crossover_strength * 100:
                return False
            
            # Trend filter: Price should be above long-term trend
            if self.trend_filter and 'sma_trend' in latest:
                if latest['close'] < latest['sma_trend']:
                    return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # Momentum filter
            if self.momentum_filter:
                # RSI should not be overbought
                if latest.get('rsi', 50) > 70:
                    return False
                
                # MACD should be positive or turning positive
                if latest.get('macd', 0) < latest.get('macd_signal', 0):
                    return False
            
            # SMA slopes should be positive (upward momentum)
            if latest['sma_fast_slope'] < 0 or latest['sma_slow_slope'] < -0.1:
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking golden cross conditions: {e}")
            return False
    
    def _check_death_cross(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if Death Cross conditions are met"""
        try:
            # Primary condition: Fast SMA crosses below Slow SMA
            crossover = latest['death_cross']
            
            if not crossover:
                return False
            
            # Ensure crossover strength is significant
            crossover_strength = abs(latest['sma_diff_pct'])
            if crossover_strength < self.crossover_strength * 100:
                return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # Momentum filter
            if self.momentum_filter:
                # RSI should not be oversold (avoid selling in oversold conditions)
                if latest.get('rsi', 50) < 30:
                    return False
                
                # MACD should be negative or turning negative
                if latest.get('macd', 0) > latest.get('macd_signal', 0) and latest.get('macd', 0) > 0:
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking death cross conditions: {e}")
            return False
    
    def _calculate_buy_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for buy signal"""
        try:
            confidence = 0.0
            
            # Base confidence from crossover strength
            crossover_strength = abs(latest['sma_diff_pct'])
            if crossover_strength > 2.0:
                confidence += 0.3  # Strong crossover
            elif crossover_strength > 1.0:
                confidence += 0.25  # Moderate crossover
            else:
                confidence += 0.2  # Weak crossover
            
            # SMA slope confirmation
            if latest['sma_fast_slope'] > 0 and latest['sma_slow_slope'] > 0:
                confidence += 0.2  # Both SMAs trending up
            elif latest['sma_fast_slope'] > 0:
                confidence += 0.1  # Fast SMA trending up
            
            # Trend alignment
            if self.trend_filter and 'sma_trend' in latest:
                if latest['close'] > latest['sma_trend'] * 1.02:
                    confidence += 0.15  # Strong uptrend
                elif latest['close'] > latest['sma_trend']:
                    confidence += 0.1  # Uptrend
            
            # Volume confirmation
            if self.volume_filter:
                volume_ratio = latest.get('volume_ratio', 1.0)
                if volume_ratio > 2.0:
                    confidence += 0.15  # High volume
                elif volume_ratio > self.volume_multiplier:
                    confidence += 0.1  # Above average volume
            
            # Momentum confirmation
            if self.momentum_filter:
                rsi = latest.get('rsi', 50)
                if 40 <= rsi <= 60:
                    confidence += 0.1  # Neutral RSI (good for entry)
                
                macd_hist = latest.get('macd_hist', 0)
                if macd_hist > 0:
                    confidence += 0.05  # Positive MACD histogram
            
            # Price position
            if latest['price_above_fast'] and latest['price_above_slow']:
                confidence += 0.05  # Price above both SMAs
            
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating buy confidence: {e}")
            return 0.0
    
    def _calculate_sell_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for sell signal"""
        try:
            confidence = 0.0
            
            # Base confidence from crossover strength
            crossover_strength = abs(latest['sma_diff_pct'])
            if crossover_strength > 2.0:
                confidence += 0.3  # Strong crossover
            elif crossover_strength > 1.0:
                confidence += 0.25  # Moderate crossover
            else:
                confidence += 0.2  # Weak crossover
            
            # SMA slope confirmation
            if latest['sma_fast_slope'] < 0 and latest['sma_slow_slope'] < 0:
                confidence += 0.2  # Both SMAs trending down
            elif latest['sma_fast_slope'] < 0:
                confidence += 0.1  # Fast SMA trending down
            
            # Volume confirmation
            if self.volume_filter:
                volume_ratio = latest.get('volume_ratio', 1.0)
                if volume_ratio > 2.0:
                    confidence += 0.15  # High volume
                elif volume_ratio > self.volume_multiplier:
                    confidence += 0.1  # Above average volume
            
            # Momentum confirmation
            if self.momentum_filter:
                rsi = latest.get('rsi', 50)
                if rsi > 60:
                    confidence += 0.1  # Overbought RSI (good for exit)
                
                macd_hist = latest.get('macd_hist', 0)
                if macd_hist < 0:
                    confidence += 0.05  # Negative MACD histogram
            
            # Price position
            if not latest['price_above_fast'] and not latest['price_above_slow']:
                confidence += 0.05  # Price below both SMAs
            
            # Trend context
            if self.trend_filter and 'sma_trend' in latest:
                if latest['close'] < latest['sma_trend']:
                    confidence += 0.1  # Downtrend confirmation
            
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
    
    def _get_buy_reason(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for buy signal"""
        reasons = []
        
        reasons.append("Golden Cross (Fast SMA > Slow SMA)")
        
        if latest['sma_fast_slope'] > 0 and latest['sma_slow_slope'] > 0:
            reasons.append("Both SMAs trending up")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume confirmation")
        
        if self.trend_filter and 'sma_trend' in latest and latest['close'] > latest['sma_trend']:
            reasons.append("Above long-term trend")
        
        return ", ".join(reasons)
    
    def _get_sell_reason(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for sell signal"""
        reasons = []
        
        reasons.append("Death Cross (Fast SMA < Slow SMA)")
        
        if latest['sma_fast_slope'] < 0 and latest['sma_slow_slope'] < 0:
            reasons.append("Both SMAs trending down")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume confirmation")
        
        return ", ".join(reasons)
    
    def get_required_data_length(self) -> int:
        """Return minimum data length required for SMA calculation"""
        return max(self.slow_period + 20, self.trend_period + 10 if self.trend_filter else 0)