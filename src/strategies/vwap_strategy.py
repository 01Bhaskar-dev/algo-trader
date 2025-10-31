"""
VWAP (Volume Weighted Average Price) Trading Strategy
"""
from typing import Dict, List
import pandas as pd
import numpy as np
import talib

from .base_strategy import BaseStrategy, Signal, StrategyConfig
from datetime import datetime

class VWAPStrategy(BaseStrategy):
    """
    VWAP trading strategy
    
    Strategy Logic:
    - Buy when price crosses above VWAP with volume confirmation
    - Sell when price crosses below VWAP or hits profit targets
    - Use VWAP bands for additional support/resistance levels
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # VWAP parameters
        self.vwap_period = config.parameters.get('vwap_period', 20)
        self.band_multiplier = config.parameters.get('band_multiplier', 1.5)
        
        # Signal filters
        self.volume_threshold = config.parameters.get('volume_threshold', 1.5)
        self.price_deviation_threshold = config.parameters.get('price_deviation_threshold', 0.02)
        
        # Momentum filters
        self.rsi_filter = config.parameters.get('rsi_filter', True)
        self.rsi_period = config.parameters.get('rsi_period', 14)
        self.rsi_oversold = config.parameters.get('rsi_oversold', 30)
        self.rsi_overbought = config.parameters.get('rsi_overbought', 70)
        
        # Trend filters
        self.trend_filter = config.parameters.get('trend_filter', True)
        self.trend_period = config.parameters.get('trend_period', 50)
        
        # Position management
        self.min_confidence = config.parameters.get('min_confidence', 0.65)
        self.profit_target_pct = config.parameters.get('profit_target_pct', 0.02)
        
        self.logger.info(f"VWAP Strategy initialized with period={self.vwap_period}, "
                        f"band_multiplier={self.band_multiplier}")
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate VWAP and related indicators"""
        try:
            df = data.copy()
            
            # Calculate VWAP
            df = self._calculate_vwap(df)
            
            # Calculate VWAP bands
            df = self._calculate_vwap_bands(df)
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            df['volume_weighted_price'] = (df['high'] + df['low'] + df['close']) / 3
            
            # Price position relative to VWAP
            df['price_above_vwap'] = df['close'] > df['vwap']
            df['price_below_vwap'] = df['close'] < df['vwap']
            df['vwap_distance'] = (df['close'] - df['vwap']) / df['vwap']
            
            # VWAP crossover signals
            df['vwap_bullish_cross'] = (df['close'] > df['vwap']) & (df['close'].shift(1) <= df['vwap'].shift(1))
            df['vwap_bearish_cross'] = (df['close'] < df['vwap']) & (df['close'].shift(1) >= df['vwap'].shift(1))
            
            # RSI for momentum confirmation
            if self.rsi_filter:
                df['rsi'] = talib.RSI(df['close'].values, timeperiod=self.rsi_period)
            
            # Trend context
            if self.trend_filter:
                df['sma_trend'] = talib.SMA(df['close'].values, timeperiod=self.trend_period)
                df['price_above_trend'] = df['close'] > df['sma_trend']
            
            # Additional momentum indicators
            df['ema_fast'] = talib.EMA(df['close'].values, timeperiod=12)
            df['ema_slow'] = talib.EMA(df['close'].values, timeperiod=26)
            
            # Volatility indicators
            df['atr'] = talib.ATR(df['high'].values, df['low'].values, df['close'].values, timeperiod=14)
            df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(
                df['close'].values, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
            )
            
            # Volume profile approximation
            df['volume_profile'] = df['volume'] * df['volume_weighted_price']
            df['cumulative_volume'] = df['volume'].cumsum()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to calculate VWAP indicators: {e}")
            return data
    
    def _calculate_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate Volume Weighted Average Price"""
        try:
            # Typical price
            df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
            
            # Volume * Typical Price
            df['volume_price'] = df['volume'] * df['typical_price']
            
            # Rolling VWAP calculation
            df['cumulative_volume_price'] = df['volume_price'].rolling(window=self.vwap_period).sum()
            df['cumulative_volume'] = df['volume'].rolling(window=self.vwap_period).sum()
            
            # VWAP
            df['vwap'] = df['cumulative_volume_price'] / df['cumulative_volume']
            
            # Intraday VWAP (session-based) - simplified daily reset
            df['date'] = pd.to_datetime(df.index).date if hasattr(df.index, 'date') else pd.to_datetime(df['timestamp']).dt.date
            
            # Calculate daily VWAP
            daily_groups = df.groupby('date')
            df['daily_vwap'] = daily_groups['volume_price'].cumsum() / daily_groups['volume'].cumsum()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error calculating VWAP: {e}")
            return df
    
    def _calculate_vwap_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate VWAP bands for support/resistance"""
        try:
            # Calculate standard deviation of price from VWAP
            df['vwap_deviation'] = df['close'] - df['vwap']
            df['vwap_std'] = df['vwap_deviation'].rolling(window=self.vwap_period).std()
            
            # VWAP bands
            df['vwap_upper_band'] = df['vwap'] + (self.band_multiplier * df['vwap_std'])
            df['vwap_lower_band'] = df['vwap'] - (self.band_multiplier * df['vwap_std'])
            
            # Band position
            df['band_position'] = (df['close'] - df['vwap_lower_band']) / (df['vwap_upper_band'] - df['vwap_lower_band'])
            
            # Band squeeze detection
            df['band_width'] = (df['vwap_upper_band'] - df['vwap_lower_band']) / df['vwap']
            df['band_squeeze'] = df['band_width'] < df['band_width'].rolling(window=20).mean() * 0.8
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error calculating VWAP bands: {e}")
            return df
    
    async def generate_signals(self, market_data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate VWAP-based trading signals"""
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
                
                # Skip if VWAP is NaN
                if pd.isna(latest['vwap']):
                    continue
                
                # Generate signals
                signal = self._analyze_vwap_signal(symbol, df, latest, prev)
                
                if signal and self.validate_signal(signal):
                    signals.append(signal)
                    self.signals_history.append(signal)
            
            return signals
            
        except Exception as e:
            self.logger.error(f"Failed to generate VWAP signals: {e}")
            return []
    
    def _analyze_vwap_signal(self, symbol: str, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> Signal:
        """Analyze VWAP conditions and generate signal"""
        try:
            current_price = latest['close']
            vwap = latest['vwap']
            
            # Initialize signal parameters
            action = 'HOLD'
            confidence = 0.0
            quantity = 0
            metadata = {
                'vwap': vwap,
                'price': current_price,
                'vwap_distance': latest['vwap_distance'],
                'volume_ratio': latest['volume_ratio']
            }
            
            # Check for bullish VWAP signal
            if self._check_bullish_vwap_signal(df, latest, prev):
                action = 'BUY'
                confidence = self._calculate_buy_confidence(df, latest, prev)
                quantity = self._calculate_position_size(symbol, current_price)
                
                metadata.update({
                    'signal_type': 'VWAP_BULLISH_CROSS',
                    'band_position': latest.get('band_position', 0.5),
                    'entry_reason': self._get_buy_reason(df, latest, prev)
                })
            
            # Check for bearish VWAP signal
            elif self._check_bearish_vwap_signal(df, latest, prev):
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
                    'signal_type': 'VWAP_BEARISH_CROSS',
                    'band_position': latest.get('band_position', 0.5),
                    'exit_reason': self._get_sell_reason(df, latest, prev)
                })
            
            # Check for profit target exit
            elif self._check_profit_target(symbol, latest):
                action = 'SELL'
                confidence = 0.8  # High confidence for profit taking
                
                position = self.positions.get(symbol, {})
                if position.get('quantity', 0) > 0:
                    quantity = position['quantity']
                    
                    metadata.update({
                        'signal_type': 'PROFIT_TARGET',
                        'exit_reason': 'Profit target reached'
                    })
                else:
                    return None
            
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
            self.logger.error(f"Failed to analyze VWAP signal for {symbol}: {e}")
            return None
    
    def _check_bullish_vwap_signal(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if bullish VWAP signal conditions are met"""
        try:
            # Primary condition: VWAP bullish crossover
            vwap_cross = latest['vwap_bullish_cross']
            
            if not vwap_cross:
                # Alternative: price significantly above VWAP with momentum
                if not (latest['price_above_vwap'] and latest['vwap_distance'] > 0.005):
                    return False
            
            # Volume confirmation
            volume_confirmed = latest['volume_ratio'] > self.volume_threshold
            if not volume_confirmed:
                return False
            
            # Price deviation check (not too far from VWAP)
            if abs(latest['vwap_distance']) > self.price_deviation_threshold:
                return False
            
            # RSI filter
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if rsi > self.rsi_overbought:
                    return False
                # Prefer RSI in oversold to neutral range for buying
                if rsi > 60:
                    return False
            
            # Trend filter
            if self.trend_filter and 'sma_trend' in latest:
                if not latest['price_above_trend']:
                    return False
            
            # Band position (prefer lower band for entry)
            band_position = latest.get('band_position', 0.5)
            if band_position > 0.7:  # Too close to upper band
                return False
            
            # EMA confirmation
            if latest['ema_fast'] <= latest['ema_slow']:
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking bullish VWAP signal conditions: {e}")
            return False
    
    def _check_bearish_vwap_signal(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> bool:
        """Check if bearish VWAP signal conditions are met"""
        try:
            # Primary condition: VWAP bearish crossover
            vwap_cross = latest['vwap_bearish_cross']
            
            if not vwap_cross:
                # Alternative: price significantly below VWAP
                if not (latest['price_below_vwap'] and latest['vwap_distance'] < -0.005):
                    return False
            
            # Volume confirmation
            volume_confirmed = latest['volume_ratio'] > self.volume_threshold
            if not volume_confirmed:
                return False
            
            # RSI filter (avoid oversold for selling)
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if rsi < self.rsi_oversold:
                    return False
            
            # Band position (prefer upper band for exit)
            band_position = latest.get('band_position', 0.5)
            if band_position < 0.3:  # Too close to lower band
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking bearish VWAP signal conditions: {e}")
            return False
    
    def _check_profit_target(self, symbol: str, latest: pd.Series) -> bool:
        """Check if profit target is reached"""
        try:
            position = self.positions.get(symbol, {})
            if not position or position.get('quantity', 0) <= 0:
                return False
            
            entry_price = position.get('avg_price', 0)
            current_price = latest['close']
            
            if entry_price <= 0:
                return False
            
            # Calculate profit percentage
            profit_pct = (current_price - entry_price) / entry_price
            
            return profit_pct >= self.profit_target_pct
            
        except Exception as e:
            self.logger.error(f"Error checking profit target for {symbol}: {e}")
            return False
    
    def _calculate_buy_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for buy signal"""
        try:
            confidence = 0.0
            
            # Base confidence from VWAP crossover
            if latest['vwap_bullish_cross']:
                confidence += 0.3  # Strong signal
            elif latest['price_above_vwap']:
                confidence += 0.25  # Price above VWAP
            
            # Volume confirmation
            volume_ratio = latest['volume_ratio']
            if volume_ratio > 3.0:
                confidence += 0.15  # Very high volume
            elif volume_ratio > 2.0:
                confidence += 0.1   # High volume
            elif volume_ratio > self.volume_threshold:
                confidence += 0.05  # Above threshold
            
            # VWAP distance (closer is better for entry)
            vwap_distance = abs(latest['vwap_distance'])
            if vwap_distance < 0.005:
                confidence += 0.1   # Very close to VWAP
            elif vwap_distance < 0.01:
                confidence += 0.05  # Close to VWAP
            
            # Band position
            band_position = latest.get('band_position', 0.5)
            if 0.2 <= band_position <= 0.4:
                confidence += 0.1   # Good entry zone
            elif 0.4 < band_position <= 0.6:
                confidence += 0.05  # Neutral zone
            
            # RSI context
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if 30 <= rsi <= 50:
                    confidence += 0.1   # Good RSI range for buying
                elif rsi < 30:
                    confidence += 0.05  # Oversold recovery
            
            # Trend alignment
            if self.trend_filter and latest.get('price_above_trend', False):
                confidence += 0.1
            
            # EMA alignment
            if latest['ema_fast'] > latest['ema_slow']:
                confidence += 0.05
            
            # Band squeeze (volatility expansion expected)
            if latest.get('band_squeeze', False):
                confidence += 0.05
            
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating buy confidence: {e}")
            return 0.0
    
    def _calculate_sell_confidence(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> float:
        """Calculate confidence score for sell signal"""
        try:
            confidence = 0.0
            
            # Base confidence from VWAP crossover
            if latest['vwap_bearish_cross']:
                confidence += 0.3  # Strong signal
            elif latest['price_below_vwap']:
                confidence += 0.25  # Price below VWAP
            
            # Volume confirmation
            volume_ratio = latest['volume_ratio']
            if volume_ratio > 3.0:
                confidence += 0.15  # Very high volume
            elif volume_ratio > 2.0:
                confidence += 0.1   # High volume
            elif volume_ratio > self.volume_threshold:
                confidence += 0.05  # Above threshold
            
            # Band position (higher is better for selling)
            band_position = latest.get('band_position', 0.5)
            if band_position >= 0.8:
                confidence += 0.15  # Near upper band
            elif band_position >= 0.6:
                confidence += 0.1   # Upper zone
            
            # RSI context
            if self.rsi_filter:
                rsi = latest.get('rsi', 50)
                if rsi > 60:
                    confidence += 0.1   # Good for selling
                elif rsi > 70:
                    confidence += 0.05  # Overbought
            
            # EMA alignment
            if latest['ema_fast'] < latest['ema_slow']:
                confidence += 0.1   # Bearish EMA
            
            # Distance from VWAP
            if latest['vwap_distance'] < -0.01:
                confidence += 0.05  # Well below VWAP
            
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
        
        if latest['vwap_bullish_cross']:
            reasons.append("VWAP bullish crossover")
        elif latest['price_above_vwap']:
            reasons.append("Price above VWAP")
        
        if latest['volume_ratio'] > 2.0:
            reasons.append("High volume confirmation")
        
        if self.trend_filter and latest.get('price_above_trend', False):
            reasons.append("Above trend line")
        
        band_position = latest.get('band_position', 0.5)
        if band_position < 0.4:
            reasons.append("Near VWAP lower band")
        
        if self.rsi_filter:
            rsi = latest.get('rsi', 50)
            if rsi < 40:
                reasons.append("RSI oversold recovery")
        
        return ", ".join(reasons) if reasons else "VWAP bullish signal"
    
    def _get_sell_reason(self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series) -> str:
        """Get human-readable reason for sell signal"""
        reasons = []
        
        if latest['vwap_bearish_cross']:
            reasons.append("VWAP bearish crossover")
        elif latest['price_below_vwap']:
            reasons.append("Price below VWAP")
        
        if latest['volume_ratio'] > 2.0:
            reasons.append("High volume confirmation")
        
        band_position = latest.get('band_position', 0.5)
        if band_position > 0.7:
            reasons.append("Near VWAP upper band")
        
        if self.rsi_filter:
            rsi = latest.get('rsi', 50)
            if rsi > 60:
                reasons.append("RSI overbought")
        
        return ", ".join(reasons) if reasons else "VWAP bearish signal"
    
    def get_required_data_length(self) -> int:
        """Return minimum data length required for VWAP calculation"""
        return max(self.vwap_period + 30, 60)