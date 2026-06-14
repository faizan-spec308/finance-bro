"""
Signal engine — runs technical analysis and Claude AI in parallel, fires only on consensus.

Flow per asset:
  1. Fetch candles from DataFeed
  2. Compute all indicators → TechnicalSignal
  3. Call Claude with structured prompt → AISignalResponse
  4. Check consensus: directions match AND confidence >= threshold
  5. Return Signal record (fired=True means a trade should be attempted)
"""
from __future__ import annotations
import asyncio
import json
import logging
import uuid
from collections import deque
from datetime import datetime
from typing import Optional

import anthropic

import config
from data_feed import DataFeed
from indicators import (
    compute_all,
    rsi_direction,
    macd_direction,
    bb_direction,
    ema_trend,
    consensus_technical_direction,
)
from models import (
    AISignalResponse,
    Candle,
    Direction,
    Signal,
    TechnicalSignal,
)
from prompts import SIGNAL_SYSTEM_PROMPT, build_signal_prompt

logger = logging.getLogger(__name__)


class SignalEngine:
    """Orchestrates technical + AI signal generation and consensus gating."""

    def __init__(self, data_feed: DataFeed) -> None:
        """Initialise with a data feed and an Anthropic client."""
        self._feed = data_feed
        self._client = anthropic.AsyncAnthropic(api_key=config.ANTHROPIC_API_KEY)
        self.recent_signals: deque[Signal] = deque(maxlen=20)
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def evaluate_asset(
        self,
        asset: str,
        portfolio_exposure: dict,
        news_sentiment: str = "neutral",
    ) -> Signal:
        """
        Full evaluation pipeline for one asset.
        Returns a Signal; check `signal.fired` to know if a trade should execute.
        """
        candles = await self._feed.get_candles(asset, count=config.CANDLE_COUNT)
        if len(candles) < 51:  # need at least 51 bars for EMA50
            return self._make_hold_signal(asset, candles, "Insufficient candle history")

        indicators = compute_all(candles)
        if not indicators:
            return self._make_hold_signal(asset, candles, "Indicator computation failed")

        tech_signal = self._build_technical_signal(asset, indicators, candles)
        ai_signal = await self._get_ai_signal(asset, candles, indicators, portfolio_exposure, news_sentiment)

        fired, rejection_reason, final_action = self._evaluate_consensus(tech_signal, ai_signal)

        signal = Signal(
            id=str(uuid.uuid4()),
            asset=asset,
            timestamp=datetime.utcnow(),
            technical=tech_signal,
            ai=ai_signal,
            final_action=final_action,
            fired=fired,
            rejection_reason=rejection_reason,
        )

        async with self._lock:
            self.recent_signals.appendleft(signal)

        logger.info(
            "Signal evaluated",
            extra={
                "asset": asset,
                "final_action": final_action,
                "fired": fired,
                "confidence": ai_signal.confidence,
                "rejection": rejection_reason,
            },
        )
        return signal

    def get_recent_signals(self) -> list[Signal]:
        """Return last 20 signals, most recent first."""
        return list(self.recent_signals)

    # ------------------------------------------------------------------
    # Technical signal
    # ------------------------------------------------------------------

    def _build_technical_signal(
        self, asset: str, ind: dict, candles: list[Candle]
    ) -> TechnicalSignal:
        """Derive directional signals from each indicator and compute consensus."""
        rsi_dir = rsi_direction(ind["rsi"])
        macd_dir = macd_direction(ind["macd"], ind["macd_signal"])
        bb_dir = bb_direction(ind["current_price"], ind["bb_upper"], ind["bb_lower"])
        trend = ema_trend(ind["ema20"], ind["ema50"])
        overall = consensus_technical_direction(rsi_dir, macd_dir, bb_dir, trend)

        return TechnicalSignal(
            asset=asset,
            direction=overall,
            rsi=ind["rsi"],
            rsi_signal=rsi_dir,
            macd=ind["macd"],
            macd_signal_line=ind["macd_signal"],
            macd_direction=macd_dir,
            bb_upper=ind["bb_upper"],
            bb_lower=ind["bb_lower"],
            bb_mid=ind["bb_mid"],
            bb_signal=bb_dir,
            ema20=ind["ema20"],
            ema50=ind["ema50"],
            trend_direction=trend,
            atr=ind["atr"],
            current_price=ind["current_price"],
            timestamp=datetime.utcnow(),
        )

    # ------------------------------------------------------------------
    # AI signal — Claude
    # ------------------------------------------------------------------

    async def _get_ai_signal(
        self,
        asset: str,
        candles: list[Candle],
        ind: dict,
        portfolio_exposure: dict,
        news_sentiment: str,
    ) -> AISignalResponse:
        """Call Claude with the structured prompt and parse its JSON response."""
        candle_dicts = [
            {
                "timestamp": c.timestamp.isoformat(),
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in candles[-20:]
        ]

        prompt = build_signal_prompt(
            asset=asset,
            candles=candle_dicts,
            rsi=ind["rsi"],
            macd=ind["macd"],
            macd_signal_line=ind["macd_signal"],
            bb_upper=ind["bb_upper"],
            bb_lower=ind["bb_lower"],
            bb_mid=ind["bb_mid"],
            ema20=ind["ema20"],
            ema50=ind["ema50"],
            atr=ind["atr"],
            news_sentiment=news_sentiment,
            portfolio_exposure=portfolio_exposure,
        )

        try:
            response = await self._client.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=256,
                system=SIGNAL_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            # Strip any accidental markdown fences
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw)
            return AISignalResponse(**parsed)

        except json.JSONDecodeError as e:
            logger.warning("Claude returned non-JSON for %s: %s", asset, e)
            return self._hold_ai_response("Claude returned non-JSON")

        except anthropic.APIError as e:
            logger.error("Anthropic API error for %s: %s", asset, e)
            return self._hold_ai_response(f"API error: {e}")

        except Exception as e:
            logger.error("Unexpected error in AI signal for %s: %s", asset, e)
            return self._hold_ai_response(f"Unexpected error: {e}")

    # ------------------------------------------------------------------
    # Consensus gate
    # ------------------------------------------------------------------

    def _evaluate_consensus(
        self, tech: TechnicalSignal, ai: AISignalResponse
    ) -> tuple[bool, Optional[str], Direction]:
        """
        Trade fires only when:
        - technical direction is BUY or SELL (not HOLD)
        - AI direction matches technical direction
        - AI confidence >= threshold
        """
        if tech.direction == Direction.HOLD:
            return False, "Technical indicators: HOLD", Direction.HOLD

        if ai.action == Direction.HOLD:
            return False, "Claude returned HOLD", Direction.HOLD

        if ai.action != tech.direction:
            return (
                False,
                f"Disagreement — technical:{tech.direction} vs AI:{ai.action}",
                Direction.HOLD,
            )

        if ai.confidence < config.AI_CONFIDENCE_THRESHOLD:
            return (
                False,
                f"AI confidence {ai.confidence:.2f} < threshold {config.AI_CONFIDENCE_THRESHOLD}",
                Direction.HOLD,
            )

        return True, None, tech.direction

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _hold_ai_response(reason: str) -> AISignalResponse:
        """Fallback safe HOLD response when Claude call fails."""
        return AISignalResponse(
            action=Direction.HOLD,
            confidence=0.0,
            reasoning=reason,
            suggested_sl_pct=0.02,
            suggested_tp_pct=0.04,
        )

    def _make_hold_signal(
        self, asset: str, candles: list[Candle], reason: str
    ) -> Signal:
        """Return a no-fire HOLD signal when evaluation cannot proceed."""
        price = candles[-1].close if candles else 0.0
        tech = TechnicalSignal(
            asset=asset,
            direction=Direction.HOLD,
            rsi=50.0,
            rsi_signal=Direction.HOLD,
            macd=0.0,
            macd_signal_line=0.0,
            macd_direction=Direction.HOLD,
            bb_upper=price,
            bb_lower=price,
            bb_mid=price,
            bb_signal=Direction.HOLD,
            ema20=price,
            ema50=price,
            trend_direction=Direction.HOLD,
            atr=0.0,
            current_price=price,
        )
        ai = self._hold_ai_response(reason)
        signal = Signal(
            id=str(uuid.uuid4()),
            asset=asset,
            timestamp=datetime.utcnow(),
            technical=tech,
            ai=ai,
            final_action=Direction.HOLD,
            fired=False,
            rejection_reason=reason,
        )
        asyncio.get_event_loop().create_task(self._append_signal(signal))
        return signal

    async def _append_signal(self, signal: Signal) -> None:
        """Thread-safe append to recent_signals."""
        async with self._lock:
            self.recent_signals.appendleft(signal)
