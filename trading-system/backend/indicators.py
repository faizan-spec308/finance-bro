"""Technical indicators: RSI, MACD, Bollinger Bands, ATR, EMA — pure numpy, no external TA libs."""
from __future__ import annotations
import numpy as np
from models import Candle, Direction


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

def _ema_array(values: np.ndarray, period: int) -> np.ndarray:
    """EMA over an array — first valid value is SMA of first `period` elements."""
    result = np.full(len(values), np.nan)
    if len(values) < period:
        return result
    result[period - 1] = np.mean(values[:period])
    alpha = 2.0 / (period + 1)
    for i in range(period, len(values)):
        result[i] = values[i] * alpha + result[i - 1] * (1.0 - alpha)
    return result


# ---------------------------------------------------------------------------
# Public indicator functions — all return the *last* computed value
# ---------------------------------------------------------------------------

def compute_rsi(closes: np.ndarray, period: int = 14) -> float:
    """Wilder-smoothed RSI; returns 50.0 when insufficient data."""
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_macd(
    closes: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[float, float]:
    """Returns (macd_line, signal_line) last values; zeros when insufficient data."""
    if len(closes) < slow + signal:
        return 0.0, 0.0
    ema_fast = _ema_array(closes, fast)
    ema_slow = _ema_array(closes, slow)
    macd_line = ema_fast - ema_slow

    valid_idx = np.where(~np.isnan(macd_line))[0]
    if len(valid_idx) < signal:
        last = float(macd_line[valid_idx[-1]]) if len(valid_idx) > 0 else 0.0
        return last, 0.0

    valid_macd = macd_line[valid_idx]
    signal_arr = _ema_array(valid_macd, signal)
    return float(valid_macd[-1]), float(signal_arr[-1])


def compute_bollinger(
    closes: np.ndarray, period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float]:
    """Returns (upper, mid, lower); collapses to current price when insufficient data."""
    if len(closes) < period:
        p = float(closes[-1])
        return p, p, p
    window = closes[-period:]
    mid = float(np.mean(window))
    std = float(np.std(window, ddof=1))
    return mid + num_std * std, mid, mid - num_std * std


def compute_atr(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14
) -> float:
    """Simple average of true range over `period` bars."""
    if len(closes) < 2:
        return float(np.mean(highs - lows)) if len(highs) > 0 else 0.0
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1]),
        ),
    )
    return float(np.mean(tr[-period:]))


def compute_ema(closes: np.ndarray, period: int) -> float:
    """Returns last EMA value; falls back to last close when insufficient data."""
    if len(closes) < period:
        return float(closes[-1])
    return float(_ema_array(closes, period)[-1])


# ---------------------------------------------------------------------------
# Convenience aggregator
# ---------------------------------------------------------------------------

def compute_all(candles: list[Candle]) -> dict:
    """Compute every indicator from a candle list and return as a plain dict."""
    if len(candles) < 2:
        return {}

    closes = np.array([c.close for c in candles])
    highs = np.array([c.high for c in candles])
    lows = np.array([c.low for c in candles])

    rsi = compute_rsi(closes)
    macd_val, macd_sig = compute_macd(closes)
    bb_upper, bb_mid, bb_lower = compute_bollinger(closes)
    atr = compute_atr(highs, lows, closes)
    ema20 = compute_ema(closes, 20)
    ema50 = compute_ema(closes, 50)
    current_price = float(closes[-1])

    return {
        "rsi": rsi,
        "macd": macd_val,
        "macd_signal": macd_sig,
        "bb_upper": bb_upper,
        "bb_mid": bb_mid,
        "bb_lower": bb_lower,
        "atr": atr,
        "ema20": ema20,
        "ema50": ema50,
        "current_price": current_price,
    }


# ---------------------------------------------------------------------------
# Direction helpers used by signal_engine
# ---------------------------------------------------------------------------

def rsi_direction(rsi: float) -> Direction:
    """Map RSI value to a directional bias."""
    if rsi < 30:
        return Direction.BUY
    if rsi > 70:
        return Direction.SELL
    return Direction.HOLD


def macd_direction(macd: float, signal_line: float) -> Direction:
    """MACD line above signal = bullish; below = bearish."""
    if macd > signal_line:
        return Direction.BUY
    if macd < signal_line:
        return Direction.SELL
    return Direction.HOLD


def bb_direction(price: float, bb_upper: float, bb_lower: float) -> Direction:
    """Price outside bands signals a mean-reversion entry."""
    if price < bb_lower:
        return Direction.BUY
    if price > bb_upper:
        return Direction.SELL
    return Direction.HOLD


def ema_trend(ema20: float, ema50: float) -> Direction:
    """EMA crossover trend filter."""
    if ema20 > ema50:
        return Direction.BUY
    if ema20 < ema50:
        return Direction.SELL
    return Direction.HOLD


def consensus_technical_direction(
    rsi_dir: Direction,
    macd_dir: Direction,
    bb_dir: Direction,
    trend_dir: Direction,
) -> Direction:
    """
    Majority vote across four signals with trend as a filter.
    Returns HOLD unless at least 2 of {RSI, MACD, BB} agree AND trend aligns.
    """
    signals = [rsi_dir, macd_dir, bb_dir]
    buys = sum(1 for s in signals if s == Direction.BUY)
    sells = sum(1 for s in signals if s == Direction.SELL)

    if buys >= 2 and trend_dir == Direction.BUY:
        return Direction.BUY
    if sells >= 2 and trend_dir == Direction.SELL:
        return Direction.SELL
    return Direction.HOLD
