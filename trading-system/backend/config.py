"""Central configuration — all values loaded from .env, never hardcoded."""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent.parent
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Claude
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL: str = "claude-sonnet-4-6"

# Risk limits
MAX_POSITION_SIZE_PCT: float = float(os.getenv("MAX_POSITION_SIZE_PCT", "0.02"))
MAX_OPEN_POSITIONS: int = int(os.getenv("MAX_OPEN_POSITIONS", "5"))
MAX_DAILY_DRAWDOWN_PCT: float = float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", "0.05"))
MAX_TOTAL_DRAWDOWN_PCT: float = float(os.getenv("MAX_TOTAL_DRAWDOWN_PCT", "0.15"))
RISK_FREE_RATE: float = float(os.getenv("RISK_FREE_RATE", "0.05"))
ATR_STOP_MULTIPLIER: float = float(os.getenv("ATR_STOP_MULTIPLIER", "1.5"))
MIN_REWARD_RISK_RATIO: float = float(os.getenv("MIN_REWARD_RISK_RATIO", "2.0"))
AI_CONFIDENCE_THRESHOLD: float = float(os.getenv("AI_CONFIDENCE_THRESHOLD", "0.65"))

# Capital
INITIAL_CAPITAL: float = float(os.getenv("INITIAL_CAPITAL", "1000000.0"))

# Assets
ASSETS: list[str] = ["EURUSD", "XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD"]

# Assets in the same group cannot hold positions in the same direction simultaneously
CORRELATION_GROUPS: list[list[str]] = [
    ["XAUUSD", "XAGUSD"],
    ["BTCUSD", "ETHUSD"],
]

# How many historical candles to use for indicator calculation
CANDLE_COUNT: int = int(os.getenv("CANDLE_COUNT", "100"))

# Syphonix — fill in tomorrow once you have the API docs
SYPHONIX_BASE_URL: str = os.getenv("SYPHONIX_BASE_URL", "https://api.syphonix.com")
SYPHONIX_API_KEY: str = os.getenv("SYPHONIX_API_KEY", "")
SYPHONIX_WS_URL: str = os.getenv("SYPHONIX_WS_URL", "wss://ws.syphonix.com")

# How often the background loop evaluates signals (seconds)
SIGNAL_INTERVAL: int = int(os.getenv("SIGNAL_INTERVAL", "60"))
