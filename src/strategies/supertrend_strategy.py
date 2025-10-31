"""
Supertrend Trading Strategy
"""
from typing import Dict, List
import pandas as pd
import numpy as np
import talib

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from datetime import datetime

class SupertrendStrategy(BaseStrategy):
    """
    Supertrend trading strategy
    
    Strategy Logic:
    - Buy when price closes above Supertrend line (trend reversal to bullish)
    - Sell when price closes below Supertrend line (trend reversal to bearish)
    - Use ATR-based dynamic support/resistance levels
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # Supertrend parameters
        self.atr_period = config.parameters.get('atr_period', 10)
        self.multiplier = config.parameters.get('multiplier', 3.0)
        
        # Additional filters
        self.volume_filter = config.parameters.get('volume_filter', True)
        self.volume_multiplier = config.parameters.get('volume_multiplier', 1.2)
        self.trend_strength_filter = config.parameters.get('trend_strength_filter', True)
        self.min_trend_strength = config.parameters.get('min_trend_strength', 0.5)
        
        # Signal confirmation
        self.rsi_filter = config.parameters.get('rsi_filter', True)
        self.rsi_period = config.parameters.get('rsi_period', 14)
        self.rsi_oversold = config.parameters.get('rsi_oversold', 30)
        self.rsi_overbought = config.parameters.get('rsi_overbought', 70)
        
        # Position sizing
        self.min_confidence = config.parameters.get('min_confidence', 0.6)
        
        self.logger.info(f"Supertrend Strategy initialized with ATR period={self.atr_period}, "
                        f"multiplier={self.multiplier}")
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate Supertrend and related indicators"""
        try:
            df = data.copy()
            
            # Calculate ATR
            df['atr'] = talib.ATR(df['high'].values, df['low'].values, df['close'].values, 
                                 timeperiod=self.atr_period)
            
            # Calculate Supertrend
            df = self._calculate_supertrend(df)
            
            # Volume indicators
            if self.volume_filter:
                df['volume_sma'] = df['volume'].rolling(window=20).mean()
                df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # RSI for confirmation
            if self.rsi_filter:
                df['rsi'] = talib.RSI(df['close'].values, timeperiod=self.rsi_period)
            
            # Trend strength
            if self.trend_strength_filter:
                df['price_change'] = df['close'].pct_change()
                df['trend_strength'] = df['price_change'].rolling(window=5).std()
            
            # Additional momentum indicators
            df['ema_fast'] = talib.EMA(df['close'].values, timeperiod=12)
            df['ema_slow'] = talib.EMA(df['close'].values, timeperiod=26)
            
            # Support and resistance levels
            df['resistance'] = df['high'].rolling(window=20).max()
            df['support'] = df['low'].rolling(window=20).min()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to calculate Supertrend indicators: {e}")
            return data
    
    def _calculate_supertrend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate Supertrend indicator"""
        try:
            # Basic Upper and Lower Bands
            hl2 = (df['high'] + df['low']) / 2
            df['basic_upper_band'] = hl2 + (self.multiplier * df['atr'])
            df['basic_lower_band'] = hl2 - (self.multiplier * df['atr'])
            
            # Initialize arrays
            final_upper_band = np.zeros(len(df))
            final_lower_band = np.zeros(len(df))
            supertrend = np.zeros(len(df))
            trend = np.zeros(len(df))
            
            # Calculate Final Upper and Lower Bands
            for i in range(len(df)):
                if i == 0:
                    final_upper_band[i] = df['basic_upper_band'].iloc[i]
                    final_lower_band[i] = df['basic_lower_band'].iloc[i]
                else:
                    # Final Upper Band
                    if (df['basic_upper_band'].iloc[i] < final_upper_band[i-1] or 
                        df['close'].iloc[i-1] > final_upper_band[i-1]):
                        final_upper_band[i] = df['basic_upper_band'].iloc[i]
                    else:
                        final_upper_band[i] = final_upper_band[i-1]
                    
                    # Final Lower Band
                    if (df['basic_lower_band'].iloc[i] > final_lower_band[i-1] or 
                        df['close'].iloc[i-1] < final_lower_band[i-1]):
                        final_lower_band[i] = df['basic_lower_band'].iloc[i]
                    else:
                        final_lower_band[i] = final_lower_band[i-1]
            
            df['final_upper_band'] = final_upper_band
            df['final_lower_band'] = final_lower_band
            
            # Calculate Supertrend and Trend
            for i in range(len(df)):
                if i == 0:
                    supertrend[i] = final_upper_band[i]
                    trend[i] = 1
                else:
                    if supertrend[i-1] == final_upper_band[i-1] and df['close'].iloc[i] <= final_upper_band[i]:
                        supertrend[i] = final_upper_band[i]
                        trend[i] = 1
                    elif supertrend[i-1] == final_upper_band[i-1] and df['close'].iloc[i] > final_upper_band[i]:
                        supertrend[i] = final_lower_band[i]
                        trend[i] = -1
                    elif supertrend[i-1] == final_lower_band[i-1] and df['close'].iloc[i] >= final_lower_band[i]:
                        supertrend[i] = final_lower_band[i]
                        trend[i] = -1
                    elif supertrend[i-1] == final_lower_band[i-1] and df['close'].iloc[i] < final_lower_band[i]:
                        supertrend[i] = final_upper_band[i]
                        trend[i] = 1
                    else:
                        supertrend[i] = supertrend[i-1]
                        trend[i] = trend[i-1]
            
            df['supertrend'] = supertrend
            df['trend'] = trend
            
            # Signal detection
            df['trend_change'] = df['trend'].diff()
            df['bullish_signal'] = df['trend_change'] == -2  # From 1 to -1
            df['bearish_signal'] = df['trend_change'] == 2   # From -1 to 1
            
            # Price position relative to Supertrend
            df['price_above_st'] = df['close'] > df['supertrend']
            df['price_below_st'] = df['close'] < df['supertrend']
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error calculating Supertrend: {e}")
            return df
    
    async def generate_signals(self, market_data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate Supertrend-based trading signals"""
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
                
                # Skip if Supertrend is NaN
                if pd.isna(latest['supertrend']) or pd.isna(latest['trend']):
                    continue
                
                # Generate signals
                signal = self._analyze_supertrend_signal(symbol, df, latest, prev)
                
                if signal and self.validate_signal(signal):
                    signals.append(signal)
                    self.signals_history.append(signal)
            
            return signals
            
        except Exception as e:
            self.logger.error(f"Failed to generate Supertrend signals: {e}")
            return []
    
    def _analyze_supertrend_signal(self, symbol: str, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> Signal:
        """Analyze Supertrend conditions and generate signal"""
        try:
            current_price = latest['close']
            supertrend = latest['supertrend']
            trend = latest['trend']
            
            # Initialize signal parameters
            action = 'HOLD'
            confidence = 0.0
            quantity = 0
            metadata = {
                'supertrend': supertrend,
                'trend': trend,
                'price': current_price,
                'atr': latest['atr']
            }
            
            # Check for bullish signal (trend change from bearish to bullish)
            if self._check_bullish_signal(df, latest, prev):
                action = 'BUY'
                confidence = self._calculate_buy_confidence(df, latest, prev)
                quantity = self._calculate_position_size(symbol, current_price)
                
                metadata.update({
                    'signal_type': 'SUPERTREND_BULLISH',
                    'distance_from_st': current_price - supertrend,
                    'entry_reason': self._get_buy_reason(df, latest, prev)
                })
            
            # Check for bearish signal (trend change from bullish to bearish)
            elif self._check_bearish_signal(df, latest, prev):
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
                    'signal_type': 'SUPERTREND_BEARISH',
                    'distance_from_st': supertrend - current_price,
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
            self.logger.error(f"Failed to analyze Supertrend signal for {symbol}: {e}")
            return None
    
    def _check_bullish_signal(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if bullish Supertrend signal conditions are met"""
        try:
            # Primary condition: trend change to bullish or price above Supertrend
            bullish_condition = (latest['trend'] == -1 and prev['trend'] == 1) or \
                               (latest['price_above_st'] and not prev['price_above_st'])
            
            if not bullish_condition:
                return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # RSI filter: avoid overbought conditions
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if rsi > self.rsi_overbought:
                    return False
            
            # Trend strength filter
            if self.trend_strength_filter:
                trend_strength = latest.get('trend_strength', 0)
                if trend_strength < self.min_trend_strength:
                    return False
            
            # Price should be reasonably close to Supertrend
            price_distance = abs(latest['close'] - latest['supertrend']) / latest['close']
            if price_distance > 0.05:  # More than 5% away
                return False
            
            # EMA confirmation
            if latest['ema_fast'] > latest['ema_slow']:
                return True  # Additional bullish confirmation
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking bullish signal conditions: {e}")
            return False
    
    def _check_bearish_signal(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if bearish Supertrend signal conditions are met"""
        try:
            # Primary condition: trend change to bearish or price below Supertrend
            bearish_condition = (latest['trend'] == 1 and prev['trend'] == -1) or \
                               (latest['price_below_st'] and not prev['price_below_st'])
            
            if not bearish_condition:
                return False
            
            # Volume filter
            if self.volume_filter:
                volume_confirmed = latest.get('volume_ratio', 1.0) > self.volume_multiplier
                if not volume_confirmed:
                    return False
            
            # RSI filter: avoid oversold conditions for selling
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if rsi < self.rsi_oversold:
                    return False
            
            # Price should be reasonably close to Supertrend
            price_distance = abs(latest['close'] - latest['supertrend']) / latest['close']
            if price_distance > 0.05:  # More than 5% away
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking bearish signal conditions: {e}")
            return False
    
    def _calculate_buy_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for buy signal"""
        try:
            confidence = 0.0
            
            # Base confidence from trend change
            if latest['trend'] == -1 and prev['trend'] == 1:
                confidence += 0.4  # Strong trend reversal
            elif latest['price_above_st']:
                confidence += 0.3  # Price above Supertrend
            
            # Distance from Supertrend (closer is better for entry)
            price_distance = abs(latest['close'] - latest['supertrend']) / latest['close']
            if price_distance < 0.01:
                confidence += 0.15  # Very close to Supertrend
            elif price_distance < 0.02:
                confidence += 0.1   # Close to Supertrend
            
            # Volume confirmation
            if self.volume_filter:
                volume_ratio = latest.get('volume_ratio', 1.0)
                if volume_ratio > 2.0:
                    confidence += 0.1  # High volume
                elif volume_ratio > self.volume_multiplier:
                    confidence += 0.05  # Above average volume
            
            # RSI context
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if 30 <= rsi <= 60:
                    confidence += 0.1  # Good RSI range for buying
                elif rsi < 30:
                    confidence += 0.05  # Oversold (potential reversal)
            
            # EMA alignment
            if latest['ema_fast'] > latest['ema_slow']:
                confidence += 0.1  # Bullish EMA crossover
            
            # Trend strength
            if self.trend_strength_filter:
                trend_strength = latest.get('trend_strength', 0)
                if trend_strength > self.min_trend_strength:
                    confidence += 0.05
            
            # ATR context (volatility)
            atr_pct = latest['atr'] / latest['close']
            if 0.01 <= atr_pct <= 0.03:  # Moderate volatility
                confidence += 0.05
            
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating buy confidence: {e}")
            return 0.0
    
    def _calculate_sell_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for sell signal"""
        try:
            confidence = 0.0
            
            # Base confidence from trend change
            if latest['trend'] == 1 and prev['trend'] == -1:
                confidence += 0.4  # Strong trend reversal
            elif latest['price_below_st']:
                confidence += 0.3  # Price below Supertrend
            
            # Distance from Supertrend
            price_distance = abs(latest['close'] - latest['supertrend']) / latest['close']
            if price_distance < 0.01:
                confidence += 0.15  # Very close to Supertrend
            elif price_distance < 0.02:
                confidence += 0.1   # Close to Supertrend
            
            # Volume confirmation
            if self.volume_filter:
                volume_ratio = latest.get('volume_ratio', 1.0)
                if volume_ratio > 2.0:
                    confidence += 0.1  # High volume
                elif volume_ratio > self.volume_multiplier:
                    confidence += 0.05  # Above average volume
            
            # RSI context
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if 40 <= rsi <= 70:
                    confidence += 0.1  # Good RSI range for selling
                elif rsi > 70:
                    confidence += 0.05  # Overbought (good for selling)
            
            # EMA alignment
            if latest['ema_fast'] < latest['ema_slow']:
                confidence += 0.1  # Bearish EMA crossover
            
            # ATR context
            atr_pct = latest['atr'] / latest['close']
            if 0.01 <= atr_pct <= 0.03:  # Moderate volatility
                confidence += 0.05
            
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
        
        if latest['trend'] == -1 and prev['trend'] == 1:
            reasons.append("Supertrend bullish reversal")
        elif latest['price_above_st']:
            reasons.append("Price above Supertrend")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume confirmation")
        
        if latest['ema_fast'] > latest['ema_slow']:
            reasons.append("Bullish EMA alignment")
        
        if self.rsi_filter:
            rsi = latest.get('rsi', 50)
            if rsi < 40:
                reasons.append("RSI oversold recovery")
        
        return ", ".join(reasons) if reasons else "Supertrend bullish signal"
    
    def _get_sell_reason(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for sell signal"""
        reasons = []
        
        if latest['trend'] == 1 and prev['trend'] == -1:
            reasons.append("Supertrend bearish reversal")
        elif latest['price_below_st']:
            reasons.append("Price below Supertrend")
        
        if latest.get('volume_ratio', 1.0) > self.volume_multiplier:
            reasons.append("High volume confirmation")
        
        if latest['ema_fast'] < latest['ema_slow']:
            reasons.append("Bearish EMA alignment")
        
        return ", ".join(reasons) if reasons else "Supertrend bearish signal"
    
    def get_required_data_length(self) -> int:
        """Return minimum data length required for Supertrend calculation"""
        return max(self.atr_period + 30, 50)