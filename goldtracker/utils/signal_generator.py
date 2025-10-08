"""Enhanced multi-strategy signal generator with advanced features.
#"https://chat.deepseek.com/share/zyy6bjc6h307kjqxa2"
This generator includes:
- Better entry logic with price action confirmation
- Dynamic position sizing based on volatility
- Market regime detection
- Strategy correlation management
- Ichimoku strategy
- Enhanced risk management
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class MarketRegimeDetector:
    """Detect current market regime for strategy adaptation."""
    
    def __init__(self):
        self.regimes = ['trending_bull', 'trending_bear', 'ranging', 'high_vol', 'low_vol']
    
    def detect_regime(self, df: pd.DataFrame, lookback: int = 50) -> str:
        """Detect current market regime."""
        if len(df) < lookback:
            return 'unknown'
        
        recent_data = df.tail(lookback)
        
        # Trend detection
        price_change = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[0] - 1) * 100
        sma_alignment = self._check_sma_alignment(recent_data)
        
        # Volatility detection
        volatility = self._calculate_volatility(recent_data)
        
        # Determine regime
        if abs(price_change) > 8:  # Strong trend
            if price_change > 0 and sma_alignment == 'bullish':
                return 'trending_bull'
            elif price_change < 0 and sma_alignment == 'bearish':
                return 'trending_bear'
        
        if volatility > 0.04:  # High volatility
            return 'high_vol'
        elif volatility < 0.01:  # Low volatility
            return 'low_vol'
        else:
            return 'ranging'
    
    def _check_sma_alignment(self, df: pd.DataFrame) -> str:
        """Check if SMAs are aligned for trend."""
        if 'sma_20' in df.columns and 'sma_50' in df.columns and 'sma_200' in df.columns:
            if df['sma_20'].iloc[-1] > df['sma_50'].iloc[-1] > df['sma_200'].iloc[-1]:
                return 'bullish'
            elif df['sma_20'].iloc[-1] < df['sma_50'].iloc[-1] < df['sma_200'].iloc[-1]:
                return 'bearish'
        return 'neutral'
    
    def _calculate_volatility(self, df: pd.DataFrame) -> float:
        """Calculate volatility as average true range percentage."""
        if 'atr' in df.columns and not df.empty:
            ratios = (df['atr'] / df['close']).dropna()
            if not ratios.empty:
                return float(ratios.mean())
        return 0.02


class PositionSizer:
    """Dynamic position sizing based on volatility and risk."""
    
    def __init__(self, account_size: float = 10000, max_risk_per_trade: float = 0.02):
        self.account_size = account_size
        self.max_risk_per_trade = max_risk_per_trade
    
    def calculate_position_size(self, entry_price: float, stop_loss: float, current_volatility: float) -> float:
        """Calculate position size based on volatility and risk."""
        # Risk per trade in dollars
        risk_amount = self.account_size * self.max_risk_per_trade
        
        # Stop distance in price
        stop_distance = abs(entry_price - stop_loss)
        
        if stop_distance == 0:
            return 0
        
        # Base position size
        base_size = risk_amount / stop_distance
        
        # Adjust for current market volatility
        volatility_adjustment = self._get_volatility_adjustment(current_volatility)
        
        # Final position size
        position_size = base_size * volatility_adjustment
        
        return max(0, int(position_size))
    
    def _get_volatility_adjustment(self, current_volatility: float) -> float:
        """Reduce position size in high volatility regimes."""
        if current_volatility > 0.05:  # Very high volatility (>5%)
            return 0.5  # Reduce position by 50%
        elif current_volatility > 0.03:  # High volatility
            return 0.7
        elif current_volatility < 0.01:  # Very low volatility
            return 1.2  # Increase position slightly
        else:
            return 1.0  # Normal conditions
    
    def calculate_volatility(self, df: pd.DataFrame) -> float:
        """Calculate current market volatility as ATR percentage."""
        if 'atr' not in df.columns or df.empty:
            return 0.02  # Default 2% volatility
        
        current_atr = df['atr'].iloc[-1]
        current_price = df['close'].iloc[-1]
        
        return current_atr / current_price


class StrategyCorrelationManager:
    """Manage strategy correlation and avoid overlapping signals."""
    
    def __init__(self):
        self.strategy_groups = {
            'trend_following': ['sma_enhanced', 'ichimoku', 'macd_enhanced'],
            'mean_reversion': ['bollinger_reversion'],
            'breakout': ['bollinger_breakout']
        }
    
    def filter_correlated_signals(self, signals: List[Dict], max_same_direction: int = 2, max_same_group: int = 1) -> List[Dict]:
        """Filter out highly correlated signals on same bar."""
        if not signals:
            return []
        
        # Group signals by datetime
        signals_by_time = {}
        for signal in signals:
            dt = signal['datetime']
            if dt not in signals_by_time:
                signals_by_time[dt] = []
            signals_by_time[dt].append(signal)
        
        filtered_signals = []
        
        for dt, same_time_signals in signals_by_time.items():
            # Count signals by direction
            buy_signals = [s for s in same_time_signals if s['signal'] == 'buy']
            sell_signals = [s for s in same_time_signals if s['signal'] == 'sell']
            
            # Limit same-direction signals
            selected_buys = self._select_best_signals(buy_signals, max_same_direction)
            selected_sells = self._select_best_signals(sell_signals, max_same_direction)
            
            # Avoid conflicting signals (buy and sell at same time)
            if selected_buys and selected_sells:
                # Keep only the higher confidence direction
                buy_confidence = max([s['confidence'] for s in selected_buys])
                sell_confidence = max([s['confidence'] for s in selected_sells])
                
                if buy_confidence > sell_confidence:
                    filtered_signals.extend(selected_buys)
                else:
                    filtered_signals.extend(selected_sells)
            else:
                filtered_signals.extend(selected_buys + selected_sells)
        
        return filtered_signals
    
    def _select_best_signals(self, signals: List[Dict], max_count: int) -> List[Dict]:
        """Select best signals avoiding same strategy group."""
        if not signals:
            return []
        
        # Sort by confidence
        signals.sort(key=lambda x: x['confidence'], reverse=True)
        
        selected = []
        groups_used = set()
        
        for signal in signals:
            strategy_group = self._get_strategy_group(signal['strategy'])
            
            # Don't take multiple signals from same group
            if strategy_group in groups_used:
                continue
                
            if len(selected) < max_count:
                selected.append(signal)
                groups_used.add(strategy_group)
        
        return selected
    
    def _get_strategy_group(self, strategy_name: str) -> str:
        """Map strategy to its group."""
        for group, strategies in self.strategy_groups.items():
            if strategy_name in strategies:
                return group
        return 'other'


class EnhancedSignalGenerator:
    """Enhanced signal generator with all advanced features."""
    
    def __init__(self, params: Optional[Dict] = None, account_size: float = 10000):
        self.params = params or {}
        self.account_size = account_size
        self.regime_detector = MarketRegimeDetector()
        self.position_sizer = PositionSizer(account_size)
        self.correlation_manager = StrategyCorrelationManager()
        
        self.strat_cfg = self.params.get('strategies', {})
        self.conf_cfg = self.params.get('confirmation', {})
        # Allow callers to relax the strict entry confirmation (wick/volume) to increase signal throughput
        self.strict_entries = bool(self.strat_cfg.get('strict_entries', True))
    
    def generate_signals(self, df: pd.DataFrame, htf_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate enhanced trading signals with all improvements."""
        self._validate_dataframe(df)
        df = df.copy().sort_values('datetime').reset_index(drop=True)
        
        # Detect market regime
        current_regime = self.regime_detector.detect_regime(df)
        logger.info(f"Detected market regime: {current_regime}")
        
        # Get regime-aware signals
        raw_signals = self._regime_aware_signals(df, current_regime, htf_df)
        
        if not raw_signals:
            return pd.DataFrame()
        
        # Add position sizing
        volatility = self.position_sizer.calculate_volatility(df)
        for signal in raw_signals:
            signal['position_size'] = self.position_sizer.calculate_position_size(
                signal['entry'], signal['stop'], volatility
            )
        
        # Filter correlated signals
        final_signals = self.correlation_manager.filter_correlated_signals(raw_signals)
        
        return pd.DataFrame(final_signals)
    
    def _validate_dataframe(self, df: pd.DataFrame) -> None:
        """Validate input DataFrame has required columns."""
        required_cols = ['datetime', 'open', 'high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    def _regime_aware_signals(self, df: pd.DataFrame, regime: str, htf_df: Optional[pd.DataFrame]) -> List[Dict]:
        """Generate signals adapted to current market regime."""
        signals = []
        
        # Adapt strategies based on regime
        if regime in ['trending_bull', 'trending_bear']:
            # Focus on trend-following strategies
            signals.extend(self._enhanced_sma_signals(df, htf_df))  # SMA signals
            signals.extend(self._ichimoku_signals(df, htf_df))  # Ichimoku signals
            signals.extend(self._enhanced_macd_signals(df, htf_df))  # MACD signals
            # Also keep mean-reversion signals available in case of local pullbacks
            signals.extend(self._bollinger_mean_reversion(df, htf_df))
            
        elif regime == 'ranging':
            # Focus on mean reversion
            signals.extend(self._bollinger_mean_reversion(df, htf_df))
            signals.extend(self._enhanced_macd_signals(df, htf_df))  # MACD can work in ranges
            
        else:  # high_vol, low_vol, unknown
            # Use all strategies with adjustments
            signals.extend(self._enhanced_sma_signals(df, htf_df))
            signals.extend(self._ichimoku_signals(df, htf_df))
            signals.extend(self._enhanced_macd_signals(df, htf_df))
            signals.extend(self._bollinger_mean_reversion(df, htf_df))
            
            # Adjust for high volatility
            if regime == 'high_vol':
                for signal in signals:
                    signal['confidence'] = int(signal['confidence'] * 0.8)  # Reduce confidence
        
        return signals
    
    def _enhanced_sma_signals(self, df: pd.DataFrame, htf_df: Optional[pd.DataFrame]) -> List[Dict]:
        """Enhanced SMA with trend filtering and better entries."""
        signals = []
        
        # Use multiple timeframes for better trend detection
        # trend_up/down are boolean series when SMAs exist, otherwise default to True
        if 'sma_50' in df.columns and 'sma_200' in df.columns:
            trend_up = df['sma_50'] > df['sma_200']
            trend_down = df['sma_50'] < df['sma_200']
        else:
            # If SMAs aren't available, allow signals (treated as no trend filter)
            trend_up = pd.Series([True] * len(df), index=df.index)
            trend_down = pd.Series([True] * len(df), index=df.index)
        
        # SMA crossovers
        if 'sma_short' in df.columns and 'sma_long' in df.columns:
            sma_buy = (df['sma_short'] > df['sma_long']) & (df['sma_short'].shift(1) <= df['sma_long'].shift(1))
            sma_sell = (df['sma_short'] < df['sma_long']) & (df['sma_short'].shift(1) >= df['sma_long'].shift(1))
            
            # Only take signals in direction of larger trend
            for idx in df.index[sma_buy & (trend_up if trend_up is not False else True)]:
                if self._enhanced_entry_logic(df, idx, 'buy'):
                    signal = self._create_enhanced_signal(df, idx, 'buy', 'sma_enhanced', htf_df)
                    if signal:
                        signals.append(signal)
            
            for idx in df.index[sma_sell & (trend_down if trend_down is not False else True)]:
                if self._enhanced_entry_logic(df, idx, 'sell'):
                    signal = self._create_enhanced_signal(df, idx, 'sell', 'sma_enhanced', htf_df)
                    if signal:
                        signals.append(signal)
        
        return signals
    
    def _enhanced_macd_signals(self, df: pd.DataFrame, htf_df: Optional[pd.DataFrame]) -> List[Dict]:
        """MACD with histogram momentum and zero-line confirmation."""
        signals = []
        
        if not all(col in df.columns for col in ['macd', 'macd_signal']):
            return signals
        
        # Basic crossovers
        macd_bullish = (df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1))
        macd_bearish = (df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1))
        
        # Additional filters
        above_zero = df['macd'] > 0  # Bullish territory
        below_zero = df['macd'] < 0  # Bearish territory
        
        # Enhanced entries
        strong_bullish = macd_bullish & above_zero
        strong_bearish = macd_bearish & below_zero
        
        for idx in df.index[strong_bullish]:
            if self._enhanced_entry_logic(df, idx, 'buy'):
                signal = self._create_enhanced_signal(df, idx, 'buy', 'macd_enhanced', htf_df, base_confidence=65)
                if signal:
                    signals.append(signal)
        
        for idx in df.index[strong_bearish]:
            if self._enhanced_entry_logic(df, idx, 'sell'):
                signal = self._create_enhanced_signal(df, idx, 'sell', 'macd_enhanced', htf_df, base_confidence=65)
                if signal:
                    signals.append(signal)
        
        return signals
    
    def _bollinger_mean_reversion(self, df: pd.DataFrame, htf_df: Optional[pd.DataFrame]) -> List[Dict]:
        """Bollinger Bands with mean reversion logic."""
        signals = []
        
        if not all(col in df.columns for col in ['bb_upper', 'bb_lower', 'bb_mid']):
            return signals
        
        # Calculate position within bands
        bb_position = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Mean reversion signals (buy low, sell high)
        oversold = (bb_position < 0.2) & (df['close'] < df['bb_mid'])
        overbought = (bb_position > 0.8) & (df['close'] > df['bb_mid'])
        
        # Wait for reversal confirmation
        oversold_reversal = oversold & (df['close'] > df['close'].shift(1))
        overbought_reversal = overbought & (df['close'] < df['close'].shift(1))
        
        for idx in df.index[oversold_reversal]:
            if self._enhanced_entry_logic(df, idx, 'buy'):
                signal = self._create_enhanced_signal(df, idx, 'buy', 'bollinger_reversion', htf_df, base_confidence=70)
                if signal:
                    signals.append(signal)
        
        for idx in df.index[overbought_reversal]:
            if self._enhanced_entry_logic(df, idx, 'sell'):
                signal = self._create_enhanced_signal(df, idx, 'sell', 'bollinger_reversion', htf_df, base_confidence=70)
                if signal:
                    signals.append(signal)
        
        return signals
    
    def _ichimoku_signals(self, df: pd.DataFrame, htf_df: Optional[pd.DataFrame]) -> List[Dict]:
        """Ichimoku Kinko Hyo cloud-based trading signals."""
        signals = []
        # Accept alternate Ichimoku column naming produced by different feature engines
        # Normalize column names (if alternate names present)
        df = df.copy()
        if 'senkou_a' in df.columns and 'senkou_span_a' not in df.columns:
            df['senkou_span_a'] = df['senkou_a']
        if 'senkou_b' in df.columns and 'senkou_span_b' not in df.columns:
            df['senkou_span_b'] = df['senkou_b']
        if 'chikou' in df.columns and 'chikou_span' not in df.columns:
            df['chikou_span'] = df['chikou']

        # Required Ichimoku columns
        required_cols = ['tenkan_sen', 'kijun_sen', 'senkou_span_a', 'senkou_span_b', 'chikou_span']
        if not all(col in df.columns for col in required_cols):
            return signals
        
        # Cloud calculations
        cloud_green = df['senkou_span_a'] > df['senkou_span_b']
        cloud_red = df['senkou_span_a'] < df['senkou_span_b']
        
        # Strong bullish signals
        bullish_conditions = (
            (df['tenkan_sen'] > df['kijun_sen']) &           # TK cross up
            (df['close'] > df['senkou_span_a']) &            # Above cloud
            (df['close'] > df['senkou_span_b']) &
            (df['chikou_span'] > df['chikou_span'].shift(26)) &  # Lagging span bullish
            (cloud_green)                                     # Green cloud
        )
        
        # Strong bearish signals  
        bearish_conditions = (
            (df['tenkan_sen'] < df['kijun_sen']) &           # TK cross down
            (df['close'] < df['senkou_span_a']) &            # Below cloud
            (df['close'] < df['senkou_span_b']) &
            (df['chikou_span'] < df['chikou_span'].shift(26)) &  # Lagging span bearish
            (cloud_red)                                       # Red cloud
        )
        
        # Entry triggers (wait for confirmation)
        bullish_entries = bullish_conditions & (bullish_conditions.shift(1) == False)
        bearish_entries = bearish_conditions & (bearish_conditions.shift(1) == False)
        
        for idx in df.index[bullish_entries]:
            if self._enhanced_entry_logic(df, idx, 'buy'):
                # Ichimoku-specific stop at Kijun-sen or cloud edge
                stop_level = min(df.loc[idx, 'kijun_sen'], 
                                df.loc[idx, 'senkou_span_a'], 
                                df.loc[idx, 'senkou_span_b'])
                signal = self._create_ichimoku_signal(df, idx, 'buy', stop_level, htf_df)
                if signal:
                    signals.append(signal)
        
        for idx in df.index[bearish_entries]:
            if self._enhanced_entry_logic(df, idx, 'sell'):
                # Ichimoku-specific stop at Kijun-sen or cloud edge
                stop_level = max(df.loc[idx, 'kijun_sen'], 
                                df.loc[idx, 'senkou_span_a'], 
                                df.loc[idx, 'senkou_span_b'])
                signal = self._create_ichimoku_signal(df, idx, 'sell', stop_level, htf_df)
                if signal:
                    signals.append(signal)
        
        return signals
    
    def _enhanced_entry_logic(self, df: pd.DataFrame, idx: int, signal_type: str) -> bool:
        """Enhanced entry logic with price action confirmation."""
        # Optional early exit if strict confirmation is disabled
        if not getattr(self, 'strict_entries', True):
            return True
        try:
            # Price action confirmation
            if signal_type == 'buy':
                # Look for bullish rejection (long lower wick)
                body = abs(df.loc[idx, 'close'] - df.loc[idx, 'open'])
                lower_wick = df.loc[idx, 'open'] - df.loc[idx, 'low'] if df.loc[idx, 'open'] > df.loc[idx, 'close'] else df.loc[idx, 'close'] - df.loc[idx, 'low']
                has_rejection = lower_wick > (body * 1.5)  # Long lower wick
                
                # Volume confirmation (safe for short series)
                if 'volume' in df.columns and pd.notna(df.loc[idx, 'volume']):
                    vol_mean = df['volume'].rolling(20, min_periods=1).mean().iloc[idx]
                    volume_spike = df.loc[idx, 'volume'] > vol_mean * 1.2
                else:
                    # If volume is missing/NaN, don't block on volume
                    volume_spike = True
                
                # Close above open
                bullish_close = df.loc[idx, 'close'] > df.loc[idx, 'open']
                
                return has_rejection and volume_spike and bullish_close
            
            else:  # sell
                # Look for bearish rejection (long upper wick)
                body = abs(df.loc[idx, 'close'] - df.loc[idx, 'open'])
                upper_wick = df.loc[idx, 'high'] - df.loc[idx, 'open'] if df.loc[idx, 'open'] > df.loc[idx, 'close'] else df.loc[idx, 'high'] - df.loc[idx, 'close']
                has_rejection = upper_wick > (body * 1.5)
                
                # Volume confirmation (safe for short series)
                if 'volume' in df.columns and pd.notna(df.loc[idx, 'volume']):
                    vol_mean = df['volume'].rolling(20, min_periods=1).mean().iloc[idx]
                    volume_spike = df.loc[idx, 'volume'] > vol_mean * 1.2
                else:
                    volume_spike = True
                
                # Close below open
                bearish_close = df.loc[idx, 'close'] < df.loc[idx, 'open']
                
                return has_rejection and volume_spike and bearish_close
        
        except (KeyError, IndexError):
            return False
    
    def _create_enhanced_signal(self, df: pd.DataFrame, idx: int, signal_type: str, 
                               strategy: str, htf_df: Optional[pd.DataFrame], 
                               base_confidence: int = 50) -> Optional[Dict]:
        """Create enhanced signal with better risk management."""
        try:
            # HTF confirmation
            if self.conf_cfg.get('use_htf', True) and htf_df is not None:
                if not self._htf_confirms(htf_df, signal_type):
                    return None
            
            price = float(df.loc[idx, 'close'])
            atr = self._get_atr_value(df, idx)
            
            # Calculate stop and target based on ATR with better ratios
            if signal_type == 'buy':
                stop = price - (1.5 * atr) if atr > 0 else price * 0.98
                target = price + (2.5 * (price - stop))  # Better risk-reward
            else:  # sell
                stop = price + (1.5 * atr) if atr > 0 else price * 1.02
                target = price - (2.5 * (stop - price))
            
            # Calculate confidence with RSI if available
            confidence = self._calculate_confidence(df, idx, signal_type, base_confidence)
            
            return {
                'datetime': df.loc[idx, 'datetime'],
                'signal': signal_type,
                'entry': price,
                'stop': stop,
                'target': target,
                'confidence': confidence,
                'strategy': strategy
            }
        
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Error creating signal at index {idx}: {e}")
            return None
    
    def _create_ichimoku_signal(self, df: pd.DataFrame, idx: int, signal_type: str, 
                               stop_level: float, htf_df: Optional[pd.DataFrame]) -> Optional[Dict]:
        """Create Ichimoku-specific signal with cloud-based stops."""
        try:
            # HTF confirmation
            if self.conf_cfg.get('use_htf', True) and htf_df is not None:
                if not self._htf_confirms(htf_df, signal_type):
                    return None
            
            price = float(df.loc[idx, 'close'])
            
            if signal_type == 'buy':
                stop = stop_level * 0.995  # Slightly below support
                target = price + (2.5 * (price - stop))  # Better risk-reward
            else:
                stop = stop_level * 1.005  # Slightly above resistance  
                target = price - (2.5 * (stop - price))
            
            # Ichimoku signals typically have higher confidence
            confidence = 75
            
            # Additional confidence from cloud position
            if signal_type == 'buy' and price > df.loc[idx, 'senkou_span_a'] and price > df.loc[idx, 'senkou_span_b']:
                confidence = min(95, confidence + 10)
            elif signal_type == 'sell' and price < df.loc[idx, 'senkou_span_a'] and price < df.loc[idx, 'senkou_span_b']:
                confidence = min(95, confidence + 10)
            
            return {
                'datetime': df.loc[idx, 'datetime'],
                'signal': signal_type,
                'entry': price,
                'stop': stop,
                'target': target,
                'confidence': confidence,
                'strategy': 'ichimoku'
            }
        
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Error creating Ichimoku signal at index {idx}: {e}")
            return None
    
    def _get_atr_value(self, df: pd.DataFrame, idx: int) -> float:
        """Safely get ATR value with fallback."""
        if 'atr' in df.columns and pd.notna(df.loc[idx, 'atr']):
            return float(df.loc[idx, 'atr'])
        return 0.0
    
    def _calculate_confidence(self, df: pd.DataFrame, idx: int, 
                            signal_type: str, base_confidence: int) -> int:
        """Calculate signal confidence with RSI if available."""
        confidence = base_confidence
        
        # Use canonical lowercase RSI column name produced by feature_engine
        if 'rsi_14' in df.columns and pd.notna(df.loc[idx, 'rsi_14']):
            rsi = float(df.loc[idx, 'rsi_14'])
            if signal_type == 'buy':
                # Higher confidence when RSI is not overbought
                confidence += int((70 - rsi) * 1.0)  # Reduced multiplier for less over-optimization
            else:  # sell
                # Higher confidence when RSI is not oversold
                confidence += int((rsi - 30) * 1.0)
        
        return max(0, min(100, confidence))
    
    def _htf_confirms(self, htf_df: pd.DataFrame, direction: str) -> bool:
        """Enhanced HTF confirmation with multiple timeframe alignment."""
        if htf_df is None or htf_df.empty:
            return True  # Allow if no HTF data
        
        htf_df = htf_df.copy().sort_values('datetime').reset_index(drop=True)
        bars = self.conf_cfg.get('htf_bars', 1)
        tail = htf_df.tail(bars)
        
        # Simple trend alignment check (use canonical lowercase names)
        if 'sma_20' in htf_df.columns:
            if direction == 'buy':
                return all(tail['close'] > tail['sma_20'])
            else:
                return all(tail['close'] < tail['sma_20'])
        elif all(col in htf_df.columns for col in ['sma_short', 'sma_long']):
            if direction == 'buy':
                return all(tail['sma_short'] > tail['sma_long'])
            else:
                return all(tail['sma_short'] < tail['sma_long'])
        
        return True  # Default to True if no confirmation method available


# Legacy function for backward compatibility
def generate_signals(df: pd.DataFrame, params: dict | None = None, htf_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Legacy function for backward compatibility."""
    generator = EnhancedSignalGenerator(params)
    return generator.generate_signals(df, htf_df)


# Simple wrapper for the original function signature
def _htf_confirms(htf_df: pd.DataFrame, direction: str = "buy", bars: int = 1) -> bool:
    """Legacy HTF confirmation function."""
    # Match EnhancedSignalGenerator behavior: if HTF missing, default to True (no block)
    if htf_df is None or htf_df.empty:
        return True

    generator = EnhancedSignalGenerator()
    return generator._htf_confirms(htf_df, direction)

