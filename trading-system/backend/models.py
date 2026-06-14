"""Pydantic models for every data structure — no raw dicts passed between modules."""
from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class Candle(BaseModel):
    """Single OHLCV bar."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class TechnicalSignal(BaseModel):
    """Composite technical indicator snapshot for one asset."""
    asset: str
    direction: Direction
    rsi: float
    rsi_signal: Direction
    macd: float
    macd_signal_line: float
    macd_direction: Direction
    bb_upper: float
    bb_lower: float
    bb_mid: float
    bb_signal: Direction
    ema20: float
    ema50: float
    trend_direction: Direction
    atr: float
    current_price: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AISignalResponse(BaseModel):
    """Structured JSON response enforced from Claude."""
    action: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    suggested_sl_pct: float = Field(ge=0.005, le=0.10)
    suggested_tp_pct: float = Field(ge=0.005, le=0.20)


class Signal(BaseModel):
    """Full signal record — technical + AI + consensus result."""
    id: str
    asset: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    technical: TechnicalSignal
    ai: AISignalResponse
    final_action: Direction
    fired: bool
    rejection_reason: Optional[str] = None


class Order(BaseModel):
    """An order sent to the executor."""
    id: str
    asset: str
    direction: Direction
    quantity: float
    entry_price: float
    stop_loss: float
    take_profit: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_timestamp: Optional[datetime] = None
    slippage_pct: float = 0.0
    signal_id: str = ""


class Position(BaseModel):
    """An open position in the portfolio."""
    id: str
    asset: str
    direction: Direction
    quantity: float
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    opened_at: datetime = Field(default_factory=datetime.utcnow)
    signal_id: str = ""


class ClosedPosition(BaseModel):
    """A position that has been closed."""
    id: str
    asset: str
    direction: Direction
    quantity: float
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    realized_pnl: float
    realized_pnl_pct: float
    opened_at: datetime
    closed_at: datetime = Field(default_factory=datetime.utcnow)
    close_reason: str  # "stop_loss" | "take_profit" | "manual" | "drawdown_halt"
    signal_id: str = ""


class RiskCheckResult(BaseModel):
    """Output of the risk manager for a proposed trade."""
    approved: bool
    rejection_reason: Optional[str] = None
    position_size: float = 0.0
    stop_loss_price: float = 0.0
    take_profit_price: float = 0.0
    risk_amount: float = 0.0


class PortfolioState(BaseModel):
    """Full snapshot of portfolio state for API responses."""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    equity: float
    cash: float
    unrealized_pnl: float
    realized_pnl: float
    total_pnl: float
    total_pnl_pct: float
    open_positions: list[Position]
    sharpe_ratio: float
    max_drawdown: float
    daily_drawdown: float
    win_rate: float
    avg_win: float
    avg_loss: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    trading_halted: bool
    halt_reason: Optional[str] = None


class EquityPoint(BaseModel):
    """Single point on the equity curve."""
    timestamp: datetime
    equity: float
    drawdown: float = 0.0


class ForceSignalRequest(BaseModel):
    """Body for POST /force-signal."""
    asset: str


class ClosePositionRequest(BaseModel):
    """Body for POST /close-position."""
    position_id: str


class WSMessage(BaseModel):
    """WebSocket broadcast envelope."""
    event: str  # "signal" | "position_opened" | "position_closed" | "portfolio_update" | "halt"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    data: dict
