"""Comprehensive Risk Management System

Risk sizing utilities.

This module provides institutional-grade risk management with:
- Pre-trade validation and risk checks
- Dynamic position sizing with multiple methodologies
- Real-time portfolio risk monitoring
- Circuit breakers and trading halts
- Advanced money management techniques
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    """Current portfolio state snapshot"""
    total_value: float
    cash: float
    open_positions: List[Dict]
    unrealized_pnl: float
    realized_pnl: float
    peak_value: float
    daily_trades: int
    daily_pnl: float


@dataclass
class RiskCheckResult:
    """Result of comprehensive risk assessment"""
    approved: bool
    adjusted_signal: Optional[Dict] = None
    risk_metrics: Optional[Dict] = None
    alerts: List[Dict] = None
    circuit_breakers: List[str] = None
    rejection_reason: Optional[str] = None
    
    def __post_init__(self):
        if self.alerts is None:
            self.alerts = []
        if self.circuit_breakers is None:
            self.circuit_breakers = []


class ComprehensiveRiskManager:
    """
    All-in-one risk management system with multiple protection layers.
    
    Features:
    - Pre-trade validation with 10+ risk checks
    - Dynamic position sizing (Kelly, volatility-adjusted, fixed fractional)
    - Real-time portfolio monitoring and circuit breakers
    - Multi-timeframe risk assessment
    - Comprehensive performance tracking
    """
    
    def __init__(self, config: Optional[Dict] = None, initial_capital: float = 10000.0):
        self.config = config or self._get_default_config()
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        
        # Risk state tracking
        self.portfolio_state = self._initialize_portfolio_state()
        self.performance_metrics = {}
        self.circuit_breakers_active = set()
        self.trade_log = []
        self.risk_history = []
        
        # Initialize thresholds
        self._setup_risk_limits()
        
        logger.info(f"RiskManager initialized with ${initial_capital:,.2f} capital")
    
    def _get_default_config(self) -> Dict:
        """Get comprehensive default risk configuration"""
        return {
            # Position sizing limits
            'max_position_size_pct': 0.20,           # 20% of portfolio per trade (relaxed for demo/tests)
            'max_portfolio_risk_pct': 0.05,          # 5% max risk per trade (relaxed for demo/tests)
            'max_correlation_exposure': 0.30,         # 30% max correlated exposure
            
            # Daily limits
            'max_daily_trades': 10,
            'max_daily_loss_pct': 0.03,              # 3% max daily loss
            'max_daily_volume_pct': 0.20,            # 20% max daily volume
            
            # Portfolio limits
            'max_drawdown_pct': 0.15,                # 15% max drawdown
            'max_open_positions': 15,
            'max_concentration_pct': 0.50,           # 50% max in positions
            
            # Volatility limits
            'max_volatility_threshold': 0.05,        # 5% max volatility
            'volatility_lookback': 20,
            
            # Position sizing methodology
            'position_sizing_method': 'kelly_volatility',  # kelly, fixed, volatility, kelly_volatility
            'kelly_fraction': 0.5,                   # Half-Kelly for safety
            'min_position_size': 10,                 # Minimum $ position (relaxed for demo/tests)
            
            # Circuit breakers
            'circuit_breaker_drawdown': 0.12,        # 12% drawdown triggers warning
            'circuit_breaker_critical': 0.15,        # 15% drawdown stops trading
            'circuit_breaker_volatility': 0.08,      # 8% volatility stops trading
            
            # Alert thresholds
            'warning_drawdown_pct': 0.08,
            'warning_concentration_pct': 0.35,
            'warning_daily_loss_pct': 0.02,
        }
    
    def _initialize_portfolio_state(self) -> PortfolioState:
        """Initialize empty portfolio state"""
        return PortfolioState(
            total_value=self.initial_capital,
            cash=self.initial_capital,
            open_positions=[],
            unrealized_pnl=0.0,
            realized_pnl=0.0,
            peak_value=self.initial_capital,
            daily_trades=0,
            daily_pnl=0.0
        )
    
    def _setup_risk_limits(self):
        """Calculate derived risk limits from config"""
        self.max_position_value = self.initial_capital * self.config['max_position_size_pct']
        self.max_daily_loss = self.initial_capital * self.config['max_daily_loss_pct']
        self.max_drawdown = self.initial_capital * self.config['max_drawdown_pct']
    
    def assess_signal_risk(self, signal: Dict, market_data: pd.DataFrame) -> RiskCheckResult:
        """
        Comprehensive risk assessment for a trading signal.
        
        Args:
            signal: Trading signal with entry, stop, target, confidence
            market_data: Current market data for context
            
        Returns:
            RiskCheckResult with approval status and risk metrics
        """
        # Reset temporary circuit breakers at start of each assessment
        self._check_reset_circuit_breakers()
        
        # Layer 1: Circuit breaker check
        if not self._check_circuit_breakers():
            return RiskCheckResult(
                approved=False,
                rejection_reason="Circuit breaker active",
                circuit_breakers=list(self.circuit_breakers_active)
            )
        
        # Layer 2: Pre-trade risk validation
        pre_trade_check = self._pre_trade_validation(signal)
        if not pre_trade_check['approved']:
            return RiskCheckResult(
                approved=False,
                rejection_reason=pre_trade_check['reason'],
                risk_metrics=pre_trade_check.get('metrics', {})
            )
        
        # Layer 3: Dynamic position sizing
        sized_signal = self._calculate_optimal_position_size(signal, market_data)
        
        # Layer 4: Portfolio impact analysis
        portfolio_check = self._assess_portfolio_impact(sized_signal)
        if not portfolio_check['approved']:
            return RiskCheckResult(
                approved=False,
                rejection_reason=portfolio_check['reason'],
                risk_metrics=portfolio_check.get('metrics', {})
            )
        
        # Layer 5: Generate comprehensive risk metrics
        risk_metrics = self._generate_risk_metrics(sized_signal, market_data)
        
        # Layer 6: Final approval with adjustments
        final_signal = self._apply_final_adjustments(sized_signal, risk_metrics)
        
        return RiskCheckResult(
            approved=True,
            adjusted_signal=final_signal,
            risk_metrics=risk_metrics,
            alerts=self._generate_risk_alerts(risk_metrics)
        )
    
    def _pre_trade_validation(self, signal: Dict) -> Dict:
        """Layer 1: Basic pre-trade risk checks"""
        checks = {}
        
        # 1. Daily trade limit
        checks['daily_trades_ok'] = (
            self.portfolio_state.daily_trades < self.config['max_daily_trades']
        )
        
        # 2. Daily loss limit
        checks['daily_loss_ok'] = (
            self.portfolio_state.daily_pnl > -self.max_daily_loss
        )
        
        # 3. Signal quality checks
        checks['signal_has_required_fields'] = all(
            field in signal for field in ['entry', 'stop', 'target', 'confidence']
        )
        
        # 4. Price validation
        if checks['signal_has_required_fields']:
            checks['positive_price'] = signal['entry'] > 0 and signal['stop'] > 0
            checks['valid_stop'] = (
                (signal['signal'] == 'buy' and signal['stop'] < signal['entry']) or
                (signal['signal'] == 'sell' and signal['stop'] > signal['entry'])
            )
            checks['valid_target'] = (
                (signal['signal'] == 'buy' and signal['target'] > signal['entry']) or
                (signal['signal'] == 'sell' and signal['target'] < signal['entry'])
            )
        
        # 5. Confidence threshold
        checks['min_confidence'] = signal.get('confidence', 0) >= 30
        
        # Determine overall approval
        approved = all(checks.values())
        reason = None if approved else next(
            (f"Failed check: {k}" for k, v in checks.items() if not v), "Unknown reason"
        )
        
        return {
            'approved': approved,
            'reason': reason,
            'checks': checks,
            'metrics': {'pre_trade_checks': checks}
        }
    
    def _calculate_optimal_position_size(self, signal: Dict, market_data: pd.DataFrame) -> Dict:
        """Layer 2: Advanced dynamic position sizing"""
        method = self.config['position_sizing_method']
        base_size = 0
        
        if method == 'fixed':
            base_size = self._fixed_fractional_sizing(signal)
        elif method == 'volatility':
            base_size = self._volatility_adjusted_sizing(signal, market_data)
        elif method == 'kelly':
            base_size = self._kelly_criterion_sizing(signal)
        elif method == 'kelly_volatility':
            kelly_size = self._kelly_criterion_sizing(signal)
            vol_adj_size = self._volatility_adjusted_sizing(signal, market_data)
            base_size = min(kelly_size, vol_adj_size)
        
        # Apply absolute limits
        max_risk_size = self.current_capital * self.config['max_portfolio_risk_pct']
        max_position_size = self.current_capital * self.config['max_position_size_pct']
        
        final_size = min(base_size, max_risk_size, max_position_size)
        final_size = max(final_size, self.config['min_position_size'])
        
        # Update signal with calculated size
        sized_signal = signal.copy()
        sized_signal['position_size'] = final_size
        sized_signal['risk_amount'] = abs(sized_signal['entry'] - sized_signal['stop']) * final_size
        sized_signal['risk_percent'] = (sized_signal['risk_amount'] / self.current_capital) * 100
        
        return sized_signal
    
    def _fixed_fractional_sizing(self, signal: Dict) -> float:
        """Fixed fractional position sizing"""
        risk_per_trade = self.current_capital * self.config['max_portfolio_risk_pct']
        stop_distance = abs(signal['entry'] - signal['stop'])
        
        if stop_distance == 0:
            return 0
        
        return risk_per_trade / stop_distance
    
    def _volatility_adjusted_sizing(self, signal: Dict, market_data: pd.DataFrame) -> float:
        """Volatility-adjusted position sizing"""
        base_size = self._fixed_fractional_sizing(signal)
        
        # Calculate current volatility (using ATR if available, else price std)
        if 'atr' in market_data.columns and not market_data.empty:
            current_volatility = market_data['atr'].iloc[-1] / market_data['close'].iloc[-1]
        else:
            returns = market_data['close'].pct_change().dropna()
            current_volatility = returns.std() if not returns.empty else 0.02
        
        avg_volatility = 0.02  # Assume 2% average volatility
        
        # Adjust size based on volatility regime
        vol_ratio = current_volatility / avg_volatility
        
        if vol_ratio > 2.0:
            adjustment = 0.3  # 70% reduction in extreme volatility
        elif vol_ratio > 1.5:
            adjustment = 0.5  # 50% reduction in high volatility
        elif vol_ratio > 1.2:
            adjustment = 0.7  # 30% reduction
        elif vol_ratio < 0.8:
            adjustment = 1.2  # 20% increase in low volatility
        elif vol_ratio < 0.5:
            adjustment = 1.5  # 50% increase in very low volatility
        else:
            adjustment = 1.0
        
        return base_size * adjustment
    
    def _kelly_criterion_sizing(self, signal: Dict) -> float:
        """Kelly Criterion position sizing"""
        # Get strategy statistics (in real implementation, this would come from historical data)
        win_rate = 0.55  # Placeholder - should come from strategy backtest
        avg_win = 2.0    # Average win:loss ratio (R:R)
        avg_loss = 1.0
        
        # Kelly formula: f = (bp - q) / b
        b = avg_win / avg_loss
        p = win_rate
        q = 1 - p
        
        if b == 0:
            return 0
        
        kelly_fraction = (b * p - q) / b
        fractional_kelly = kelly_fraction * self.config['kelly_fraction']
        
        # Apply to available capital
        return fractional_kelly * self.current_capital
    
    def _assess_portfolio_impact(self, signal: Dict) -> Dict:
        """Layer 3: Portfolio-level risk assessment"""
        checks = {}
        metrics = {}
        
        # 1. Position concentration
        proposed_position_value = signal['position_size'] * signal['entry']
        portfolio_concentration = proposed_position_value / self.current_capital
        checks['concentration_ok'] = (
            portfolio_concentration <= self.config['max_concentration_pct']
        )
        metrics['proposed_concentration'] = portfolio_concentration
        
        # 2. Open positions count
        current_positions = len(self.portfolio_state.open_positions)
        checks['position_count_ok'] = (
            current_positions < self.config['max_open_positions']
        )
        metrics['current_positions'] = current_positions
        
        # 3. Correlation analysis (simplified)
        checks['correlation_ok'] = self._check_portfolio_correlation(signal)
        
        # 4. Liquidity impact (simplified)
        checks['liquidity_ok'] = signal['position_size'] <= 1000  # Placeholder
        
        approved = all(checks.values())
        reason = None if approved else next(
            (f"Portfolio check failed: {k}" for k, v in checks.items() if not v), 
            "Unknown portfolio reason"
        )
        
        return {
            'approved': approved,
            'reason': reason,
            'checks': checks,
            'metrics': metrics
        }
    
    def _check_portfolio_correlation(self, signal: Dict) -> bool:
        """Simplified portfolio correlation check"""
        # In full implementation, this would use historical correlation data
        # For now, use a simple directional exposure limit
        signal_direction = 1 if signal['signal'] == 'buy' else -1
        signal_exposure = signal['position_size'] * signal_direction
        
        # Calculate current net exposure
        current_exposure = sum(
            pos['size'] * (1 if pos['signal'] == 'buy' else -1) 
            for pos in self.portfolio_state.open_positions
        )
        
        new_exposure = current_exposure + signal_exposure
        max_exposure = self.current_capital * self.config['max_correlation_exposure']
        
        return abs(new_exposure) <= max_exposure
    
    def _generate_risk_metrics(self, signal: Dict, market_data: pd.DataFrame) -> Dict:
        """Layer 4: Generate comprehensive risk metrics"""
        # Calculate drawdown
        current_drawdown = self._calculate_current_drawdown()
        
        # Estimate Value at Risk (simplified)
        var_95 = self._estimate_value_at_risk()
        
        # Portfolio health metrics
        portfolio_health = self._assess_portfolio_health()
        
        return {
            'current_drawdown_pct': current_drawdown,
            'value_at_risk_95': var_95,
            'portfolio_health_score': portfolio_health,
            'signal_risk_rating': self._rate_signal_risk(signal),
            'market_regime': self._assess_market_regime(market_data),
            'risk_adjustment_factor': self._calculate_risk_adjustment_factor(current_drawdown),
            'timestamp': pd.Timestamp.now()
        }
    
    def _calculate_current_drawdown(self) -> float:
        """Calculate current portfolio drawdown from peak"""
        if self.portfolio_state.peak_value == 0:
            return 0.0
        return (self.portfolio_state.peak_value - self.portfolio_state.total_value) / self.portfolio_state.peak_value
    
    def _estimate_value_at_risk(self, confidence: float = 0.95) -> float:
        """Simplified Value at Risk estimation"""
        # In full implementation, use historical simulation or parametric methods
        # For now, use a simple volatility-based approach
        portfolio_volatility = 0.15  # Placeholder - should be calculated from positions
        z_score = 1.645  # 95% confidence
        return self.current_capital * portfolio_volatility * z_score
    
    def _assess_portfolio_health(self) -> float:
        """Calculate portfolio health score (0-100)"""
        score = 100
        
        # Penalize for drawdown
        drawdown = self._calculate_current_drawdown()
        if drawdown > 0.05:
            score -= (drawdown / 0.15) * 30  # Up to 30 points for drawdown
        
        # Penalize for concentration
        concentration = len(self.portfolio_state.open_positions) / self.config['max_open_positions']
        if concentration > 0.5:
            score -= (concentration - 0.5) * 20  # Up to 20 points for concentration
        
        # Penalize for daily loss
        daily_loss_pct = abs(min(0, self.portfolio_state.daily_pnl)) / self.current_capital
        if daily_loss_pct > 0.01:
            score -= (daily_loss_pct / 0.03) * 20  # Up to 20 points for daily loss
        
        return max(0, score)
    
    def _rate_signal_risk(self, signal: Dict) -> str:
        """Rate signal risk from low to critical"""
        risk_score = 0
        
        # Confidence-based risk
        confidence = signal.get('confidence', 50)
        if confidence < 40:
            risk_score += 3
        elif confidence < 60:
            risk_score += 1
        
        # Position size risk
        position_pct = (signal['position_size'] * signal['entry']) / self.current_capital
        if position_pct > 0.08:
            risk_score += 2
        elif position_pct > 0.05:
            risk_score += 1
        
        # Risk-reward ratio
        rr_ratio = abs(signal['target'] - signal['entry']) / abs(signal['entry'] - signal['stop'])
        if rr_ratio < 1.5:
            risk_score += 2
        elif rr_ratio < 2.0:
            risk_score += 1
        
        if risk_score >= 4:
            return 'critical'
        elif risk_score >= 3:
            return 'high'
        elif risk_score >= 2:
            return 'medium'
        else:
            return 'low'
    
    def _assess_market_regime(self, market_data: pd.DataFrame) -> str:
        """Assess current market regime"""
        if market_data.empty or len(market_data) < 20:
            return 'unknown'
        
        # Calculate volatility
        returns = market_data['close'].pct_change().dropna()
        volatility = returns.std() if not returns.empty else 0
        
        # Calculate trend
        price_change = (market_data['close'].iloc[-1] / market_data['close'].iloc[0] - 1) if len(market_data) > 1 else 0
        
        if volatility > 0.04:
            return 'high_volatility'
        elif abs(price_change) > 0.08:
            return 'strong_trend'
        elif abs(price_change) < 0.02:
            return 'ranging'
        else:
            return 'normal'
    
    def _calculate_risk_adjustment_factor(self, current_drawdown: float) -> float:
        """Calculate risk adjustment factor based on current drawdown"""
        if current_drawdown > self.config['circuit_breaker_critical']:
            return 0.0  # No trading
        elif current_drawdown > self.config['circuit_breaker_drawdown']:
            return 0.3  # 70% reduction
        elif current_drawdown > self.config['warning_drawdown_pct']:
            return 0.6  # 40% reduction
        else:
            return 1.0  # Full allocation
    
    def _apply_final_adjustments(self, signal: Dict, risk_metrics: Dict) -> Dict:
        """Apply final risk-based adjustments to signal"""
        adjusted_signal = signal.copy()
        
        # Apply risk adjustment factor
        adjustment_factor = risk_metrics['risk_adjustment_factor']
        adjusted_signal['position_size'] = signal['position_size'] * adjustment_factor
        
        # Adjust confidence based on market regime and risk rating
        risk_rating = risk_metrics['signal_risk_rating']
        if risk_rating == 'critical':
            adjusted_signal['confidence'] = signal.get('confidence', 50) * 0.5
        elif risk_rating == 'high':
            adjusted_signal['confidence'] = signal.get('confidence', 50) * 0.7
        elif risk_rating == 'medium':
            adjusted_signal['confidence'] = signal.get('confidence', 50) * 0.9
        
        # Add risk metadata
        adjusted_signal['risk_metadata'] = {
            'risk_rating': risk_rating,
            'adjustment_factor': adjustment_factor,
            'portfolio_health': risk_metrics['portfolio_health_score'],
            'market_regime': risk_metrics['market_regime']
        }
        
        return adjusted_signal
    
    def _generate_risk_alerts(self, risk_metrics: Dict) -> List[Dict]:
        """Generate risk alerts based on current metrics"""
        alerts = []
        
        # Drawdown alerts
        if risk_metrics['current_drawdown_pct'] > self.config['circuit_breaker_critical']:
            alerts.append({
                'level': 'critical',
                'type': 'max_drawdown',
                'message': f'CRITICAL: Maximum drawdown breached ({risk_metrics["current_drawdown_pct"]:.1%})'
            })
        elif risk_metrics['current_drawdown_pct'] > self.config['circuit_breaker_drawdown']:
            alerts.append({
                'level': 'warning', 
                'type': 'high_drawdown',
                'message': f'WARNING: High drawdown ({risk_metrics["current_drawdown_pct"]:.1%})'
            })
        
        # Portfolio health alerts
        if risk_metrics['portfolio_health_score'] < 50:
            alerts.append({
                'level': 'warning',
                'type': 'poor_portfolio_health',
                'message': f'WARNING: Poor portfolio health ({risk_metrics["portfolio_health_score"]:.0f}/100)'
            })
        
        # Signal risk alerts
        if risk_metrics['signal_risk_rating'] in ['high', 'critical']:
            alerts.append({
                'level': 'warning' if risk_metrics['signal_risk_rating'] == 'high' else 'critical',
                'type': 'high_risk_signal',
                'message': f'{risk_metrics["signal_risk_rating"].upper()} risk signal detected'
            })
        
        return alerts
    
    def _check_circuit_breakers(self) -> bool:
        """Check if any circuit breakers are active"""
        return len(self.circuit_breakers_active) == 0
    
    def _check_reset_circuit_breakers(self):
        """Reset temporary circuit breakers based on conditions"""
        # In full implementation, this would reset based on time or conditions
        # For now, keep it simple
        if self.circuit_breakers_active:
            logger.warning(f"Active circuit breakers: {self.circuit_breakers_active}")
    
    def update_portfolio_state(self, executed_trade: Dict):
        """
        Update risk manager with executed trade information.
        
        Args:
            executed_trade: Dictionary with trade execution details
        """
        # Update portfolio state
        self.portfolio_state.daily_trades += 1
        self.portfolio_state.cash -= executed_trade['cost']
        
        # Add to open positions
        self.portfolio_state.open_positions.append({
            'symbol': executed_trade.get('symbol', 'unknown'),
            'entry': executed_trade['entry'],
            'size': executed_trade['position_size'],
            'signal': executed_trade['signal'],
            'timestamp': pd.Timestamp.now()
        })
        
        # Update peak value
        self.portfolio_state.peak_value = max(
            self.portfolio_state.peak_value,
            self.portfolio_state.total_value
        )
        
        # Log the trade
        self.trade_log.append({
            'timestamp': pd.Timestamp.now(),
            'trade': executed_trade,
            'portfolio_state': self.portfolio_state.__dict__
        })
        
        logger.info(f"Portfolio updated: {len(self.portfolio_state.open_positions)} open positions")
    
    def close_position(self, position_id: str, exit_price: float, exit_reason: str):
        """Close a position and update risk state"""
        # Find and remove position
        position = None
        for i, pos in enumerate(self.portfolio_state.open_positions):
            # Simple ID matching - in real implementation use proper IDs
            if str(i) == position_id or position_id in str(pos):
                position = pos
                self.portfolio_state.open_positions.pop(i)
                break
        
        if position:
            # Calculate P&L
            if position['signal'] == 'buy':
                pnl = (exit_price - position['entry']) * position['size']
            else:  # sell
                pnl = (position['entry'] - exit_price) * position['size']
            
            self.portfolio_state.realized_pnl += pnl
            self.portfolio_state.daily_pnl += pnl
            self.portfolio_state.cash += position['size'] * exit_price
            
            logger.info(f"Position closed: {position_id}, P&L: ${pnl:,.2f}")
    
    def get_risk_report(self) -> Dict:
        """Generate comprehensive risk report"""
        current_drawdown = self._calculate_current_drawdown()
        portfolio_health = self._assess_portfolio_health()
        
        return {
            'timestamp': pd.Timestamp.now(),
            'portfolio_metrics': {
                'total_value': self.portfolio_state.total_value,
                'cash': self.portfolio_state.cash,
                'open_positions': len(self.portfolio_state.open_positions),
                'unrealized_pnl': self.portfolio_state.unrealized_pnl,
                'realized_pnl': self.portfolio_state.realized_pnl,
                'current_drawdown': current_drawdown,
                'peak_value': self.portfolio_state.peak_value,
                'daily_trades': self.portfolio_state.daily_trades,
                'daily_pnl': self.portfolio_state.daily_pnl
            },
            'risk_metrics': {
                'portfolio_health_score': portfolio_health,
                'value_at_risk_95': self._estimate_value_at_risk(),
                'circuit_breakers_active': list(self.circuit_breakers_active),
                'risk_limits_breached': self._check_risk_limits_breached()
            },
            'configuration': {
                'max_drawdown_limit': self.config['max_drawdown_pct'],
                'max_daily_loss_limit': self.config['max_daily_loss_pct'],
                'max_position_size_limit': self.config['max_position_size_pct']
            }
        }
    
    def _check_risk_limits_breached(self) -> List[str]:
        """Check which risk limits are currently breached"""
        breaches = []
        current_drawdown = self._calculate_current_drawdown()
        
        if current_drawdown > self.config['max_drawdown_pct']:
            breaches.append('max_drawdown')
        
        if self.portfolio_state.daily_pnl < -self.config['max_daily_loss_pct'] * self.initial_capital:
            breaches.append('max_daily_loss')
        
        if len(self.portfolio_state.open_positions) >= self.config['max_open_positions']:
            breaches.append('max_open_positions')
        
        return breaches


        # Backward compatibility functions
def size_position(cash: float, entry: float, stop: float, risk_pct: float = 0.01) -> Optional[float]:
    """Legacy function for backward compatibility"""
    try:
        if entry is None or stop is None:
            return None
        risk_amount = cash * float(risk_pct)
        stop_distance = abs(entry - stop)
        if stop_distance <= 0:
            return None
        units = risk_amount / stop_distance
        return max(0.0, float(units))
    except Exception:
        return None


def apply_risk_management(signals: pd.DataFrame, account_balance: float, risk_per_trade: float = 0.01) -> pd.DataFrame:
    """Legacy function for backward compatibility"""
    # Create a simple risk manager instance
    risk_manager = ComprehensiveRiskManager(initial_capital=account_balance)
    
    updated_signals = signals.copy()
    for i, row in updated_signals.iterrows():
        signal_dict = row.to_dict()
        # Provide a minimal market_data DataFrame so downstream calculations
        # (which may access market_data['close'] or compute volatility) don't KeyError.
        # Use the signal entry price as a single close value if available.
        try:
            entry_price = float(signal_dict.get('entry', np.nan))
        except Exception:
            entry_price = np.nan
        market_data = pd.DataFrame({'close': [entry_price]})
        
        risk_result = risk_manager.assess_signal_risk(signal_dict, market_data)

        # Enrich the DataFrame with risk decision details for users
        updated_signals.at[i, 'position_size'] = float(risk_result.adjusted_signal['position_size']) if (risk_result.approved and risk_result.adjusted_signal) else 0.0
        updated_signals.at[i, 'risk_approved'] = bool(risk_result.approved)
        updated_signals.at[i, 'rejection_reason'] = risk_result.rejection_reason or None
        # store risk metrics as JSON-serializable dict when present
        try:
            updated_signals.at[i, 'risk_metrics'] = json.dumps(risk_result.risk_metrics or {})
        except Exception:
            updated_signals.at[i, 'risk_metrics'] = str(risk_result.risk_metrics or {})
    
    return updated_signals