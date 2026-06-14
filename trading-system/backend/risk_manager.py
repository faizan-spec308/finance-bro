"""
Risk manager — all hard trading rules enforced here, before any order hits the executor.

Rules:
  - Max 2% of portfolio per trade (Kelly-conservative position sizing)
  - Max 5 open positions simultaneously
  - Max 5% daily drawdown → halt trading, resume next UTC day
  - Max 15% total drawdown → full stop, manual alert required
  - Stop-loss = ATR(14) × 1.5 from entry
  - Take-profit = stop_loss_distance × 2.0 (minimum 2:1 R:R)
  - No same-direction positions in correlated asset groups (Gold/Silver, BTC/ETH)
"""
from __future__ import annotations
import logging
from datetime import datetime, date
from typing import Optional

import config
from models import (
    Direction,
    Position,
    RiskCheckResult,
    Signal,
)

logger = logging.getLogger(__name__)


class RiskManager:
    """Stateless risk checker — all mutable state passed in from Portfolio."""

    def __init__(self) -> None:
        """No internal state; Portfolio owns state, RiskManager evaluates it."""
        pass

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def check_and_size(
        self,
        signal: Signal,
        equity: float,
        open_positions: list[Position],
        daily_drawdown: float,
        total_drawdown: float,
        trading_halted: bool,
        peak_equity: float,
    ) -> RiskCheckResult:
        """
        Evaluate all risk rules for a proposed trade.
        Returns approved=True with sizing, or approved=False with rejection reason.
        """
        if trading_halted:
            return RiskCheckResult(approved=False, rejection_reason="Trading halted by drawdown guard")

        # Drawdown checks
        result = self._check_daily_drawdown(daily_drawdown)
        if not result.approved:
            return result

        result = self._check_total_drawdown(total_drawdown)
        if not result.approved:
            return result

        # Position count
        result = self._check_max_positions(open_positions)
        if not result.approved:
            return result

        # Correlation: same direction in correlated asset group
        result = self._check_correlation(signal.asset, signal.final_action, open_positions)
        if not result.approved:
            return result

        # Duplicate position on same asset
        for pos in open_positions:
            if pos.asset == signal.asset:
                return RiskCheckResult(
                    approved=False,
                    rejection_reason=f"Already have an open position on {signal.asset}",
                )

        # Size the trade
        return self._calculate_sizing(signal, equity)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_daily_drawdown(self, daily_drawdown: float) -> RiskCheckResult:
        """Halt all trading if today's drawdown exceeds the daily limit."""
        if daily_drawdown >= config.MAX_DAILY_DRAWDOWN_PCT:
            msg = (
                f"Daily drawdown {daily_drawdown:.2%} >= limit {config.MAX_DAILY_DRAWDOWN_PCT:.2%} "
                "— trading halted until next UTC day"
            )
            logger.warning(msg)
            return RiskCheckResult(approved=False, rejection_reason=msg)
        return RiskCheckResult(approved=True)

    def _check_total_drawdown(self, total_drawdown: float) -> RiskCheckResult:
        """Full stop if total portfolio drawdown exceeds the hard limit."""
        if total_drawdown >= config.MAX_TOTAL_DRAWDOWN_PCT:
            msg = (
                f"TOTAL DRAWDOWN {total_drawdown:.2%} >= LIMIT {config.MAX_TOTAL_DRAWDOWN_PCT:.2%} "
                "— FULL STOP, manual review required"
            )
            logger.critical(msg)
            return RiskCheckResult(approved=False, rejection_reason=msg)
        return RiskCheckResult(approved=True)

    def _check_max_positions(self, open_positions: list[Position]) -> RiskCheckResult:
        """Reject if already at maximum concurrent positions."""
        if len(open_positions) >= config.MAX_OPEN_POSITIONS:
            msg = f"Max positions reached ({config.MAX_OPEN_POSITIONS})"
            return RiskCheckResult(approved=False, rejection_reason=msg)
        return RiskCheckResult(approved=True)

    def _check_correlation(
        self,
        asset: str,
        direction: Direction,
        open_positions: list[Position],
    ) -> RiskCheckResult:
        """
        Prevent holding two assets from the same correlated group in the same direction.
        e.g., Gold long + Silver long is blocked; Gold long + Silver short is fine.
        """
        group = self._get_correlation_group(asset)
        if not group:
            return RiskCheckResult(approved=True)

        for pos in open_positions:
            if pos.asset in group and pos.asset != asset and pos.direction == direction:
                msg = (
                    f"Correlation block: {pos.asset} already {pos.direction} "
                    f"(same group as {asset})"
                )
                return RiskCheckResult(approved=False, rejection_reason=msg)
        return RiskCheckResult(approved=True)

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def _calculate_sizing(self, signal: Signal, equity: float) -> RiskCheckResult:
        """
        Standard quant position sizing:
          risk_amount = equity × MAX_POSITION_SIZE_PCT
          stop_distance = ATR × ATR_STOP_MULTIPLIER
          quantity = risk_amount / stop_distance

        Stop is ATR-based; TP is stop_distance × MIN_REWARD_RISK_RATIO.
        Claude's suggested percentages are used as a sanity floor.
        """
        atr = signal.technical.atr
        entry = signal.technical.current_price

        if atr <= 0 or entry <= 0:
            return RiskCheckResult(approved=False, rejection_reason="Invalid ATR or price for sizing")

        stop_distance = atr * config.ATR_STOP_MULTIPLIER
        risk_amount = equity * config.MAX_POSITION_SIZE_PCT
        quantity = risk_amount / stop_distance

        if signal.final_action == Direction.BUY:
            sl_price = entry - stop_distance
            tp_price = entry + stop_distance * config.MIN_REWARD_RISK_RATIO
        else:  # SELL
            sl_price = entry + stop_distance
            tp_price = entry - stop_distance * config.MIN_REWARD_RISK_RATIO

        # Sanity: enforce Claude's minimum stop as a floor
        claude_sl = entry * signal.ai.suggested_sl_pct
        if stop_distance < claude_sl:
            stop_distance = claude_sl
            quantity = risk_amount / stop_distance
            if signal.final_action == Direction.BUY:
                sl_price = entry - stop_distance
                tp_price = entry + stop_distance * config.MIN_REWARD_RISK_RATIO
            else:
                sl_price = entry + stop_distance
                tp_price = entry - stop_distance * config.MIN_REWARD_RISK_RATIO

        if quantity <= 0:
            return RiskCheckResult(approved=False, rejection_reason="Calculated quantity <= 0")

        logger.info(
            "Risk approved: %s %s qty=%.4f entry=%.5f sl=%.5f tp=%.5f risk=$%.2f",
            signal.asset, signal.final_action, quantity, entry, sl_price, tp_price, risk_amount,
        )

        return RiskCheckResult(
            approved=True,
            position_size=round(quantity, 6),
            stop_loss_price=round(sl_price, 6),
            take_profit_price=round(tp_price, 6),
            risk_amount=round(risk_amount, 2),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_correlation_group(asset: str) -> list[str]:
        """Return the correlation group containing `asset`, or empty list."""
        for group in config.CORRELATION_GROUPS:
            if asset in group:
                return group
        return []

    @staticmethod
    def should_resume_daily_halt(halt_date: Optional[date], trading_halted: bool) -> bool:
        """True if a daily halt can be lifted because we've crossed into a new UTC day."""
        if not trading_halted or halt_date is None:
            return False
        return date.today() > halt_date
