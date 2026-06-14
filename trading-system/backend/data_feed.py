"""
Market data abstraction.
Tonight: MockDataFeed (geometric Brownian motion).
Tomorrow: swap in RealDataFeed pointing at Syphonix WebSocket.
"""
from __future__ import annotations
import asyncio
import math
import random
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional

from models import Candle


# ---------------------------------------------------------------------------
# Asset configuration — volatility params tuned to real-world magnitudes
# ---------------------------------------------------------------------------

ASSET_CONFIG: dict[str, dict] = {
    "EURUSD": {
        "base_price": 1.0850,
        "annual_vol": 0.06,      # 6% annual vol
        "mu": 0.0,               # zero drift for FX
        "tick_size": 0.00001,
    },
    "XAUUSD": {
        "base_price": 2340.0,
        "annual_vol": 0.15,      # 15% annual vol for Gold
        "mu": 0.02,
        "tick_size": 0.01,
    },
    "XAGUSD": {
        "base_price": 29.50,
        "annual_vol": 0.22,      # Silver more volatile than Gold
        "mu": 0.02,
        "tick_size": 0.001,
    },
    "BTCUSD": {
        "base_price": 67000.0,
        "annual_vol": 0.75,      # 75% annual vol for BTC
        "mu": 0.10,
        "tick_size": 1.0,
    },
    "ETHUSD": {
        "base_price": 3500.0,
        "annual_vol": 0.85,      # ETH slightly more volatile
        "mu": 0.10,
        "tick_size": 0.1,
    },
}

_MINUTES_PER_YEAR = 525_600


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class DataFeed(ABC):
    """Abstract market data source — swap implementations without touching callers."""

    @abstractmethod
    async def get_candles(self, asset: str, count: int = 100) -> list[Candle]:
        """Return the last `count` 1-minute candles for `asset`."""
        ...

    @abstractmethod
    async def get_latest_price(self, asset: str) -> float:
        """Return the current mid-price for `asset`."""
        ...

    @abstractmethod
    async def connect(self) -> None:
        """Initialise the connection (no-op for mock)."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Clean up the connection (no-op for mock)."""
        ...


# ---------------------------------------------------------------------------
# Mock feed — geometric Brownian motion, maintains price continuity
# ---------------------------------------------------------------------------

class MockDataFeed(DataFeed):
    """Generates realistic OHLCV candles via GBM. Prices persist between calls."""

    def __init__(self) -> None:
        """Initialise current prices from asset config baselines."""
        self._prices: dict[str, float] = {
            asset: cfg["base_price"] for asset, cfg in ASSET_CONFIG.items()
        }
        self._history: dict[str, list[Candle]] = {asset: [] for asset in ASSET_CONFIG}
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """Seed historical candles on first connect."""
        async with self._lock:
            for asset in ASSET_CONFIG:
                if not self._history[asset]:
                    self._history[asset] = self._generate_history(asset, count=200)

    async def disconnect(self) -> None:
        """No-op for mock."""
        pass

    async def get_candles(self, asset: str, count: int = 100) -> list[Candle]:
        """Return last `count` candles, generating new ones since last call."""
        async with self._lock:
            self._advance(asset)
            return list(self._history[asset][-count:])

    async def get_latest_price(self, asset: str) -> float:
        """Return last close price."""
        async with self._lock:
            return self._prices[asset]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _gbm_step(self, asset: str, price: float, dt_minutes: float = 1.0) -> float:
        """One GBM step: S_{t+dt} = S_t * exp((mu - sigma²/2)*dt + sigma*sqrt(dt)*Z)."""
        cfg = ASSET_CONFIG[asset]
        sigma = cfg["annual_vol"]
        mu = cfg["mu"]
        dt = dt_minutes / _MINUTES_PER_YEAR
        z = random.gauss(0, 1)
        return price * math.exp((mu - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z)

    def _make_candle(self, asset: str, timestamp: datetime) -> Candle:
        """Generate one 1-minute candle and update running price."""
        price = self._prices[asset]
        cfg = ASSET_CONFIG[asset]
        sigma = cfg["annual_vol"]
        intra_vol = price * sigma * math.sqrt(1.0 / _MINUTES_PER_YEAR)

        open_p = price
        close_p = self._gbm_step(asset, price)
        high_p = max(open_p, close_p) + abs(random.gauss(0, intra_vol * 0.5))
        low_p = min(open_p, close_p) - abs(random.gauss(0, intra_vol * 0.5))
        volume = abs(random.gauss(1000, 300))

        self._prices[asset] = close_p
        return Candle(
            timestamp=timestamp,
            open=round(open_p, 6),
            high=round(high_p, 6),
            low=round(low_p, 6),
            close=round(close_p, 6),
            volume=round(volume, 2),
        )

    def _generate_history(self, asset: str, count: int) -> list[Candle]:
        """Generate `count` historical candles ending at ~now."""
        start = datetime.utcnow() - timedelta(minutes=count)
        candles = []
        for i in range(count):
            ts = start + timedelta(minutes=i)
            candles.append(self._make_candle(asset, ts))
        return candles

    def _advance(self, asset: str) -> None:
        """Append a new candle if a minute has passed since the last one."""
        history = self._history[asset]
        if not history:
            history.extend(self._generate_history(asset, count=200))
            return
        last_ts = history[-1].timestamp
        now = datetime.utcnow()
        while last_ts + timedelta(minutes=1) <= now:
            last_ts = last_ts + timedelta(minutes=1)
            history.append(self._make_candle(asset, last_ts))
        # keep memory bounded
        if len(history) > 500:
            self._history[asset] = history[-500:]


# ---------------------------------------------------------------------------
# Real feed stub — fill in tomorrow with Syphonix WebSocket details
# ---------------------------------------------------------------------------

class RealDataFeed(DataFeed):
    """
    Syphonix live data feed.

    TODO tomorrow (≈ 15 min):
    1. Set SYPHONIX_WS_URL and SYPHONIX_API_KEY in .env
    2. In connect(): open a websocket to SYPHONIX_WS_URL, authenticate with api_key
    3. Subscribe to candle streams for each asset in ASSETS
    4. In _on_message(): parse incoming candle JSON → Candle model, append to self._history
    5. get_candles() returns from self._history (already buffered)
    6. get_latest_price() returns self._latest_prices[asset]
    """

    def __init__(self, base_url: str, api_key: str, ws_url: str) -> None:
        """Store connection credentials."""
        self._base_url = base_url
        self._api_key = api_key
        self._ws_url = ws_url
        self._history: dict[str, list[Candle]] = {}
        self._latest_prices: dict[str, float] = {}
        self._ws = None  # websocket connection handle

    async def connect(self) -> None:
        """TODO: open Syphonix WebSocket and subscribe to candle feeds."""
        raise NotImplementedError(
            "RealDataFeed.connect() — wire up Syphonix WebSocket here tomorrow"
        )

    async def disconnect(self) -> None:
        """TODO: close WebSocket gracefully."""
        if self._ws is not None:
            pass  # await self._ws.close()

    async def get_candles(self, asset: str, count: int = 100) -> list[Candle]:
        """TODO: return from internal buffer populated by WebSocket messages."""
        raise NotImplementedError("RealDataFeed.get_candles() — not yet wired up")

    async def get_latest_price(self, asset: str) -> float:
        """TODO: return latest tick price."""
        raise NotImplementedError("RealDataFeed.get_latest_price() — not yet wired up")
