"""
Order execution abstraction.

TradingExecutor — abstract base class, defines the contract.
MockExecutor    — fills immediately with realistic slippage, logs every action to JSON.
SyphonixExecutor — stub; paste real API calls here tomorrow morning (~10 min of work).
"""
from __future__ import annotations
import json
import logging
import random
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

import config
from models import Direction, Order, OrderStatus, Position

logger = logging.getLogger(__name__)

_TRADES_LOG = config.LOGS_DIR / "trades.jsonl"


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class TradingExecutor(ABC):
    """Contract all executor implementations must satisfy."""

    @abstractmethod
    async def place_order(
        self,
        asset: str,
        direction: Direction,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        signal_id: str,
    ) -> Order:
        """Submit a market order and return the filled Order."""
        ...

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order. Returns True on success."""
        ...

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Return all open positions as reported by the exchange."""
        ...

    @abstractmethod
    async def get_balance(self) -> float:
        """Return current cash/margin balance."""
        ...

    @abstractmethod
    async def close_position(self, position_id: str, current_price: float) -> Order:
        """Close an open position at current_price and return the closing Order."""
        ...


# ---------------------------------------------------------------------------
# Mock executor
# ---------------------------------------------------------------------------

class MockExecutor(TradingExecutor):
    """
    Simulates order fills in-memory with realistic slippage.
    Every action is appended to logs/trades.jsonl for audit trail.
    """

    SLIPPAGE_MIN = 0.0001   # 0.01%
    SLIPPAGE_MAX = 0.0005   # 0.05%

    def __init__(self, initial_balance: float = config.INITIAL_CAPITAL) -> None:
        """Start with the configured initial capital."""
        self._balance: float = initial_balance
        self._orders: dict[str, Order] = {}
        self._open_positions: dict[str, Position] = {}

    async def place_order(
        self,
        asset: str,
        direction: Direction,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        signal_id: str = "",
    ) -> Order:
        """Fill immediately at entry price + slippage; deduct margin from balance."""
        # Get latest price from the position's known price — caller should pass current_price
        # We'll approximate as stop/tp midpoint ... actually caller sets stop/tp from risk manager
        # The fill_price will be the mid-market price (we need it from outside).
        # Convention: caller passes stop_loss and take_profit calculated from current price,
        # so we reverse-engineer entry as midpoint between SL and TP divided by R:R.
        # Better: caller should pass entry_price explicitly. We accept it via a different method.
        raise RuntimeError("Use place_order_at() instead — it accepts an explicit entry price.")

    async def place_order_at(
        self,
        asset: str,
        direction: Direction,
        quantity: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        signal_id: str = "",
    ) -> Order:
        """Fill at entry_price with random slippage; log the trade."""
        slippage_pct = random.uniform(self.SLIPPAGE_MIN, self.SLIPPAGE_MAX)
        # Slippage always costs the trader
        if direction == Direction.BUY:
            fill_price = entry_price * (1.0 + slippage_pct)
        else:
            fill_price = entry_price * (1.0 - slippage_pct)

        order_id = str(uuid.uuid4())
        order = Order(
            id=order_id,
            asset=asset,
            direction=direction,
            quantity=quantity,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            status=OrderStatus.FILLED,
            fill_price=fill_price,
            fill_timestamp=datetime.utcnow(),
            slippage_pct=slippage_pct,
            signal_id=signal_id,
        )
        self._orders[order_id] = order

        position_id = str(uuid.uuid4())
        position = Position(
            id=position_id,
            asset=asset,
            direction=direction,
            quantity=quantity,
            entry_price=fill_price,
            current_price=fill_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            opened_at=datetime.utcnow(),
            signal_id=signal_id,
        )
        self._open_positions[position_id] = position

        notional = fill_price * quantity
        self._balance -= notional

        self._log_trade("order_placed", order.model_dump(mode="json"))
        logger.info(
            "FILL %s %s qty=%.4f @%.5f (slippage %.4f%%) sl=%.5f tp=%.5f",
            direction, asset, quantity, fill_price, slippage_pct * 100, stop_loss, take_profit,
        )
        return order

    async def cancel_order(self, order_id: str) -> bool:
        """Mark a pending order cancelled (mock has no pending orders — all fill instantly)."""
        if order_id in self._orders:
            self._orders[order_id].status = OrderStatus.CANCELLED
            self._log_trade("order_cancelled", {"order_id": order_id})
            return True
        return False

    async def get_positions(self) -> list[Position]:
        """Return all currently tracked open positions."""
        return list(self._open_positions.values())

    async def get_balance(self) -> float:
        """Return current cash balance."""
        return self._balance

    async def close_position(self, position_id: str, current_price: float) -> Order:
        """Close the position, credit PnL to balance, return a closing order."""
        if position_id not in self._open_positions:
            raise ValueError(f"Position {position_id} not found")

        pos = self._open_positions.pop(position_id)
        slippage_pct = random.uniform(self.SLIPPAGE_MIN, self.SLIPPAGE_MAX)

        # Slippage on exit also costs the trader
        if pos.direction == Direction.BUY:
            exit_price = current_price * (1.0 - slippage_pct)
            pnl = (exit_price - pos.entry_price) * pos.quantity
        else:
            exit_price = current_price * (1.0 + slippage_pct)
            pnl = (pos.entry_price - exit_price) * pos.quantity

        notional = exit_price * pos.quantity
        self._balance += notional + pnl  # return principal + pnl (simplified)

        close_order = Order(
            id=str(uuid.uuid4()),
            asset=pos.asset,
            direction=Direction.SELL if pos.direction == Direction.BUY else Direction.BUY,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            status=OrderStatus.FILLED,
            fill_price=exit_price,
            fill_timestamp=datetime.utcnow(),
            slippage_pct=slippage_pct,
            signal_id=pos.signal_id,
        )
        self._orders[close_order.id] = close_order

        self._log_trade(
            "position_closed",
            {
                "position_id": position_id,
                "asset": pos.asset,
                "direction": pos.direction,
                "entry": pos.entry_price,
                "exit": exit_price,
                "quantity": pos.quantity,
                "pnl": pnl,
            },
        )
        logger.info(
            "CLOSE %s %s qty=%.4f entry=%.5f exit=%.5f PnL=%.2f",
            pos.direction, pos.asset, pos.quantity, pos.entry_price, exit_price, pnl,
        )
        return close_order

    def update_position_price(self, position_id: str, price: float) -> None:
        """Update current_price and unrealized P&L on an open position."""
        if position_id not in self._open_positions:
            return
        pos = self._open_positions[position_id]
        pos.current_price = price
        if pos.direction == Direction.BUY:
            pos.unrealized_pnl = (price - pos.entry_price) * pos.quantity
        else:
            pos.unrealized_pnl = (pos.entry_price - price) * pos.quantity
        if pos.entry_price > 0:
            pos.unrealized_pnl_pct = pos.unrealized_pnl / (pos.entry_price * pos.quantity)

    def check_stops_triggered(self, position_id: str, high: float, low: float) -> Optional[str]:
        """
        Check if a position's SL or TP was triggered on the latest bar.
        Returns 'stop_loss', 'take_profit', or None.
        """
        if position_id not in self._open_positions:
            return None
        pos = self._open_positions[position_id]
        if pos.direction == Direction.BUY:
            if low <= pos.stop_loss:
                return "stop_loss"
            if high >= pos.take_profit:
                return "take_profit"
        else:
            if high >= pos.stop_loss:
                return "stop_loss"
            if low <= pos.take_profit:
                return "take_profit"
        return None

    @staticmethod
    def _log_trade(event: str, data: dict) -> None:
        """Append a JSON line to the trade audit log."""
        record = {"event": event, "timestamp": datetime.utcnow().isoformat(), **data}
        with open(_TRADES_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Syphonix executor stub
# ---------------------------------------------------------------------------

class SyphonixExecutor(TradingExecutor):
    """
    Live executor for the Syphonix platform.

    TODO tomorrow morning (~10 minutes):
    1. Fill in BASE_URL and authenticate() using your API key from .env
    2. Implement place_order_at() → POST {BASE_URL}/orders  (check Syphonix docs for body schema)
    3. Implement cancel_order()   → DELETE {BASE_URL}/orders/{order_id}
    4. Implement get_positions()  → GET {BASE_URL}/positions  (map response to Position model)
    5. Implement get_balance()    → GET {BASE_URL}/account/balance
    6. Implement close_position() → POST {BASE_URL}/positions/{id}/close  OR place opposing order
    7. In main.py: swap MockExecutor() → SyphonixExecutor(base_url=..., api_key=...)
    """

    def __init__(self, base_url: str, api_key: str) -> None:
        """Store credentials; httpx client created lazily on first call."""
        self._base_url = base_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._client: Optional[httpx.AsyncClient] = None

    async def _http(self) -> httpx.AsyncClient:
        """Lazy-init shared httpx client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=self._headers,
                timeout=10.0,
            )
        return self._client

    async def place_order(
        self,
        asset: str,
        direction: Direction,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        signal_id: str = "",
    ) -> Order:
        """TODO: POST /orders — map Syphonix response to Order model."""
        # client = await self._http()
        # payload = {
        #     "symbol": asset,
        #     "side": direction.value,          # check if Syphonix uses "buy"/"sell" or "BUY"/"SELL"
        #     "type": "MARKET",
        #     "quantity": quantity,
        #     "stopLoss": stop_loss,
        #     "takeProfit": take_profit,
        # }
        # resp = await client.post("/orders", json=payload)
        # resp.raise_for_status()
        # raw = resp.json()
        # return Order(id=raw["orderId"], ...)   # map fields from Syphonix response
        raise NotImplementedError("SyphonixExecutor.place_order() — wire up tomorrow")

    async def place_order_at(
        self,
        asset: str,
        direction: Direction,
        quantity: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        signal_id: str = "",
    ) -> Order:
        """TODO: same as place_order; entry_price is for logging only on market orders."""
        raise NotImplementedError("SyphonixExecutor.place_order_at() — wire up tomorrow")

    async def cancel_order(self, order_id: str) -> bool:
        """TODO: DELETE /orders/{order_id}."""
        raise NotImplementedError("SyphonixExecutor.cancel_order() — wire up tomorrow")

    async def get_positions(self) -> list[Position]:
        """TODO: GET /positions and map to list[Position]."""
        raise NotImplementedError("SyphonixExecutor.get_positions() — wire up tomorrow")

    async def get_balance(self) -> float:
        """TODO: GET /account/balance and return float."""
        raise NotImplementedError("SyphonixExecutor.get_balance() — wire up tomorrow")

    async def close_position(self, position_id: str, current_price: float) -> Order:
        """TODO: POST /positions/{position_id}/close."""
        raise NotImplementedError("SyphonixExecutor.close_position() — wire up tomorrow")

    async def disconnect(self) -> None:
        """Close the httpx client cleanly."""
        if self._client:
            await self._client.aclose()
