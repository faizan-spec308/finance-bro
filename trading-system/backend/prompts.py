"""Claude prompts for signal generation — iterate here without touching signal logic."""
from __future__ import annotations


SIGNAL_SYSTEM_PROMPT = """You are a quantitative trading signal generator embedded in an automated trading system.

CRITICAL RULE: Respond ONLY with valid JSON. No markdown fences, no prose, no explanations outside the JSON object.

Required response schema (exact field names, exact types):
{
  "action": "BUY" | "SELL" | "HOLD",
  "confidence": <float between 0.0 and 1.0>,
  "reasoning": "<one or two sentences max>",
  "suggested_sl_pct": <float between 0.005 and 0.10>,
  "suggested_tp_pct": <float between 0.005 and 0.20>
}

Decision guidelines:
- Signal BUY or SELL only when confidence >= 0.65, otherwise always return HOLD
- suggested_sl_pct is the stop-loss distance as a fraction of entry price (e.g. 0.02 = 2%)
- suggested_tp_pct must be at least 2× suggested_sl_pct (enforce 2:1 reward:risk minimum)
- Asset-specific stop widths: FX pairs 0.005–0.015, Gold/Silver 0.01–0.025, Crypto 0.02–0.05
- Strong signals: RSI extreme + MACD crossover + EMA trend alignment all in the same direction
- Weak signals: only one indicator firing, or indicators conflicting — default to HOLD
- Portfolio exposure context matters: avoid adding to already-correlated risk

Respond now with JSON only."""


def build_signal_prompt(
    asset: str,
    candles: list[dict],
    rsi: float,
    macd: float,
    macd_signal_line: float,
    bb_upper: float,
    bb_lower: float,
    bb_mid: float,
    ema20: float,
    ema50: float,
    atr: float,
    news_sentiment: str,
    portfolio_exposure: dict,
) -> str:
    """Build the user-turn prompt for Claude, formatted for maximum signal clarity."""
    current_price = candles[-1]["close"] if candles else 0.0

    candle_rows = "\n".join(
        f"  {c['timestamp'][:19]} | O:{c['open']:.5f}  H:{c['high']:.5f}  L:{c['low']:.5f}  C:{c['close']:.5f}  V:{c['volume']:.0f}"
        for c in candles[-20:]
    )

    macd_hist = macd - macd_signal_line
    macd_bias = "BULLISH CROSS" if macd > macd_signal_line else "BEARISH CROSS"
    rsi_label = "OVERSOLD" if rsi < 30 else "OVERBOUGHT" if rsi > 70 else "NEUTRAL"
    bb_pos = (
        "ABOVE UPPER BAND" if current_price > bb_upper
        else "BELOW LOWER BAND" if current_price < bb_lower
        else "INSIDE BANDS"
    )
    trend = "BULLISH (EMA20 > EMA50)" if ema20 > ema50 else "BEARISH (EMA20 < EMA50)"
    exposure_str = ", ".join(f"{k}:{v}" for k, v in portfolio_exposure.items()) or "None"

    return f"""=== ASSET: {asset} ===

LAST 20 CANDLES (OHLCV)
{candle_rows}

=== TECHNICAL INDICATORS ===
Current Price : {current_price:.5f}
RSI(14)       : {rsi:.2f}  [{rsi_label}]
MACD          : {macd:.6f}
MACD Signal   : {macd_signal_line:.6f}
MACD Histogram: {macd_hist:.6f}  [{macd_bias}]
BB Upper      : {bb_upper:.5f}
BB Mid        : {bb_mid:.5f}
BB Lower      : {bb_lower:.5f}
BB Position   : {bb_pos}
EMA(20)       : {ema20:.5f}
EMA(50)       : {ema50:.5f}
Trend         : {trend}
ATR(14)       : {atr:.5f}

=== MARKET CONTEXT ===
News Sentiment    : {news_sentiment}
Portfolio Exposure: {exposure_str}

Provide your trading signal as JSON:"""
