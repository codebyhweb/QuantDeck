"""Shared pytest fixtures and test data builders.

Everything here is *test fixture* data used to exercise validation, storage and
sync bookkeeping in isolation. It is never written to the real QuantDeck database
and never presented as broker output - the live MT5 path is covered separately
by ``tests/test_live_mt5.py`` and ``scripts/test_mt5_connection.py``.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # pragma: no cover - import path bootstrap
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Config, ENV_KEYS  # noqa: E402
from app.database.connection import Database  # noqa: E402
from app.database.repositories import Repositories  # noqa: E402
from app.database.schema import create_schema  # noqa: E402
from app.mt5.market_data import RATE_COLUMNS  # noqa: E402
from app.timeutils import UTC  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every QuantDeck setting from the process environment.

    ``Config.load`` reads ``os.environ`` and ``python-dotenv`` writes into it, so
    without this a ``.env`` loaded by one test could leak into the next.
    ``monkeypatch`` restores the original state (including deletions) afterwards.
    """
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
#: A Friday 20:00 UTC - a valid "market still open" instant for gap tests.
FRIDAY_EVENING = datetime(2026, 10, 2, 20, 0, tzinfo=UTC)
#: Monday 00:00 UTC - safely inside the trading week.
MONDAY_MIDNIGHT = datetime(2026, 10, 5, 0, 0, tzinfo=UTC)


def ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    """Aware-UTC datetime helper."""
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def candle(
    timestamp: datetime,
    *,
    open_: float = 1.10000,
    high: float = 1.10500,
    low: float = 1.09500,
    close: float = 1.10200,
    tick_volume: int = 100,
    spread: int = 12,
    real_volume: int = 0,
) -> dict[str, Any]:
    """One candle record in the shape ``frame_to_records`` produces."""
    return {
        "timestamp": timestamp,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": tick_volume,
        "spread": spread,
        "real_volume": real_volume,
    }


def candle_series(
    start: datetime,
    count: int,
    *,
    step: timedelta = timedelta(minutes=15),
    base: float = 1.10000,
    skip: Sequence[int] = (),
) -> list[dict[str, Any]]:
    """A contiguous run of valid candles, optionally with holes at *skip* indices."""
    skipped = set(skip)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        if index in skipped:
            continue
        open_ = round(base + index * 0.0001, 5)
        rows.append(
            candle(
                start + index * step,
                open_=open_,
                high=round(open_ + 0.0003, 5),
                low=round(open_ - 0.0002, 5),
                close=round(open_ + 0.0001, 5),
                tick_volume=100 + index,
            )
        )
    return rows


def make_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a normalised MT5-shaped DataFrame from candle records.

    Used to stand in for the *transport* layer (``copy_rates_range``) inside
    sync tests - the validation, gap detection and storage code under test is
    the real implementation.
    """
    if not records:
        frame = pd.DataFrame({column: [] for column in RATE_COLUMNS})
        frame["timestamp"] = pd.to_datetime([], utc=True)
        return frame[list(RATE_COLUMNS)]

    frame = pd.DataFrame([dict(record) for record in records])
    for column in ("tick_volume", "spread", "real_volume"):
        if column not in frame:
            frame[column] = 0
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame[list(RATE_COLUMNS)]


# ---------------------------------------------------------------------------
# Phase-2 deterministic series builders
#
# These produce *analytical fixtures*, not market data: fixed arithmetic
# sequences with no randomness, so an indicator or strategy assertion can be
# written exactly. They are never written to the real database and are never
# presented as broker output.
# ---------------------------------------------------------------------------
#: Default wick applied above and below each candle body.
DEFAULT_WICK = 0.00005

#: Tie-break magnitude for :func:`candles_from_closes` - see its docstring.
_TIE_BREAK = 1e-9


def candles_from_closes(
    closes: Sequence[float],
    *,
    start: datetime,
    step: timedelta = timedelta(minutes=15),
    wick: float = DEFAULT_WICK,
    tick_volume: int = 100,
    spread: int = 10,
) -> pd.DataFrame:
    """Turn a sequence of closes into a well-formed OHLC frame.

    These are **analytical fixtures, not market data**: ``open`` equals ``close``
    (no candle body) and the high/low are a fixed ``wick`` either side. That makes
    ``high`` a strictly increasing function of ``close``, so a peak in the closes
    is unambiguously the highest high in its neighbourhood and swing detection is
    exactly predictable - which is what the structure tests need.

    A contiguous frame with bodies (``open`` = previous close) was tried first and
    is subtly wrong for this purpose: at a turning point the two bars either side
    share the same ``max(open, close)`` and therefore the same high, and the
    "strictly greater" swing rule then rejects every peak - so a structure test
    silently asserts on nothing. Real candles are tested by the live MT5 suite;
    these fixtures exist to pin the *rules*.

    Pass a larger ``wick`` when a test needs price to reach a level (for example a
    pullback that actually wicks into a moving average).
    """
    records: list[dict[str, Any]] = []
    for index, close in enumerate(closes):
        value = round(float(close), 6)
        records.append(
            candle(
                start + index * step,
                open_=value,
                high=round(value + wick, 6),
                low=round(value - wick, 6),
                close=value,
                tick_volume=tick_volume + index,
                spread=spread,
            )
        )
    return frame_from_candle_records(records)


def frame_from_candle_records(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build the analysis-layer candle frame from candle records."""
    from app.analysis.candles import frame_from_records  # local: avoids import cycles

    return frame_from_records(records)


def ramp(count: int, *, start_value: float, step_value: float) -> list[float]:
    """A monotonic arithmetic sequence of closes."""
    return [round(start_value + index * step_value, 6) for index in range(count)]


def zigzag(turning_points: Sequence[float], *, bars_per_leg: int = 4) -> list[float]:
    """Interpolate linearly between *turning_points*, one leg per pair.

    ``zigzag([1.10, 1.12, 1.11, 1.13], bars_per_leg=4)`` produces four bars rising
    to 1.12, four falling to 1.11, four rising to 1.13 - enough structure for
    swing detection, higher highs and higher lows to be asserted exactly.
    """
    if len(turning_points) < 2:
        raise ValueError("zigzag needs at least two turning points")
    closes: list[float] = []
    for start_value, end_value in zip(turning_points, turning_points[1:]):
        for bar in range(bars_per_leg):
            fraction = bar / bars_per_leg
            closes.append(round(start_value + (end_value - start_value) * fraction, 6))
    closes.append(round(float(turning_points[-1]), 6))
    return closes


def series_ending_at(
    closes: Sequence[float],
    *,
    last_open: datetime,
    step: timedelta = timedelta(minutes=15),
    **kwargs: Any,
) -> pd.DataFrame:
    """Build a frame whose final bar opens at *last_open*.

    Lets a test place several timeframes on a shared clock without doing
    timestamp arithmetic by hand, which is where multi-timeframe fixtures usually
    go wrong.
    """
    start = last_open - step * (len(closes) - 1)
    return candles_from_closes(closes, start=start, step=step, **kwargs)


def make_snapshot(**overrides: Any):
    """An :class:`IndicatorSnapshot` with every field supplied explicitly.

    Analysis functions take snapshots, so a unit test can state exactly the
    market state it means instead of reverse-engineering a candle series that
    produces it. Any field left out becomes ``None``, i.e. "not available" -
    which is itself a case worth testing.
    """
    from app.analysis.indicators import IndicatorSnapshot  # local: avoids import cycles

    values: dict[str, Any] = {
        "timestamp": MONDAY_MIDNIGHT,
        "open": 1.10000,
        "high": 1.10200,
        "low": 1.09800,
        "close": 1.10100,
        "ema_fast": None,
        "ema_slow": None,
        "ema_long": None,
        "rsi": None,
        "macd": None,
        "macd_signal": None,
        "macd_histogram": None,
        "atr": None,
        "adx": None,
        "plus_di": None,
        "minus_di": None,
        "atr_percent": None,
        "tick_volume": 100,
        "real_volume": 0,
        "spread": 10,
        "volume_ratio": None,
    }
    values.update(overrides)
    return IndicatorSnapshot(**values)


def bullish_snapshot(**overrides: Any):
    """A snapshot describing a healthy, fully-warmed bullish entry timeframe."""
    values: dict[str, Any] = {
        "close": 1.10500,
        "high": 1.10600,
        "low": 1.10300,
        "ema_fast": 1.10400,
        "ema_slow": 1.10200,
        "ema_long": 1.10000,
        "rsi": 56.0,
        "macd": 0.00040,
        "macd_signal": 0.00030,
        "macd_histogram": 0.00010,
        "atr": 0.00100,
        "adx": 26.0,
        "plus_di": 30.0,
        "minus_di": 18.0,
        "atr_percent": 0.09,
        "volume_ratio": 1.1,
    }
    values.update(overrides)
    return make_snapshot(**values)


def bearish_snapshot(**overrides: Any):
    """The mirror image: a fully-warmed bearish entry timeframe."""
    values: dict[str, Any] = {
        "close": 1.09500,
        "high": 1.09700,
        "low": 1.09400,
        "ema_fast": 1.09600,
        "ema_slow": 1.09800,
        "ema_long": 1.10000,
        "rsi": 44.0,
        "macd": -0.00040,
        "macd_signal": -0.00030,
        "macd_histogram": -0.00010,
        "atr": 0.00100,
        "adx": 26.0,
        "plus_di": 18.0,
        "minus_di": 30.0,
        "atr_percent": 0.09,
        "volume_ratio": 1.1,
    }
    values.update(overrides)
    return make_snapshot(**values)


# ---------------------------------------------------------------------------
# Phase-2 scenario builders
#
# A deterministic multi-timeframe scenario that satisfies every hard
# requirement of Trend Pullback V1 in one direction. It exists so the BUY/SELL
# paths can be asserted exactly rather than probed, and it is documented here
# because several of its details are load-bearing:
#
#   * the trend legs must not repeat their boundary value - two equal bars at a
#     turning point form a plateau, and the strict swing rule then finds no swing
#     at all, leaving structure "unavailable";
#   * the pullback must end clear of the prior swing high, otherwise the nearest
#     resistance is directly overhead and the level-room gate correctly vetoes;
#   * the higher timeframes oscillate slightly, so RSI and ADX are not pinned at
#     100 by a perfectly monotonic series.
# ---------------------------------------------------------------------------
SCENARIO_NOW = datetime(2026, 10, 8, 10, 30, tzinfo=UTC)
SCENARIO_LAST_M15 = datetime(2026, 10, 8, 10, 15, tzinfo=UTC)
SCENARIO_LAST_H1 = datetime(2026, 10, 8, 9, 0, tzinfo=UTC)
SCENARIO_LAST_H4 = datetime(2026, 10, 8, 4, 0, tzinfo=UTC)


def _leg(count: int, start_price: float, end_price: float) -> list[float]:
    if count <= 1:
        return [end_price]
    return [
        start_price + (end_price - start_price) * index / (count - 1) for index in range(count)
    ]


def _wave(
    count: int, start_price: float, end_price: float, amplitude: float, period: float
) -> list[float]:
    """A trend leg with a gentle oscillation, so RSI/ADX are not saturated."""
    import math

    if count <= 1:
        return [end_price]
    return [
        start_price
        + (end_price - start_price) * index / (count - 1)
        + amplitude * math.sin(2.0 * math.pi * index / period)
        for index in range(count)
    ]


def scenario_frames(direction: int) -> dict[str, Any]:
    """Multi-timeframe frames for a clean ``+1`` bullish / ``-1`` bearish setup."""
    if direction > 0:
        entry = (
            _leg(300, 1.1000, 1.1230)
            + _leg(20, 1.1230, 1.1210)[1:]
            + _leg(20, 1.1210, 1.1220)[1:]
        )
        hourly = _wave(320, 1.1050, 1.1230, 0.0003, 20.0)
        four_hourly = _wave(320, 1.0800, 1.1230, 0.0005, 20.0)
    else:
        entry = (
            _leg(300, 1.1400, 1.1170)
            + _leg(20, 1.1170, 1.1190)[1:]
            + _leg(20, 1.1190, 1.1180)[1:]
        )
        hourly = _wave(320, 1.1400, 1.1170, 0.0003, 20.0)
        four_hourly = _wave(320, 1.1600, 1.1170, 0.0005, 20.0)

    return {
        "M15": series_ending_at(entry, last_open=SCENARIO_LAST_M15),
        "H1": series_ending_at(hourly, last_open=SCENARIO_LAST_H1, step=timedelta(hours=1)),
        "H4": series_ending_at(four_hourly, last_open=SCENARIO_LAST_H4, step=timedelta(hours=4)),
    }


def scenario_context(direction: int, settings: Any = None, *, now: Any = None):
    """Build the :class:`MarketContext` for the scenario above."""
    from app.analysis.context import build_context  # local: avoids import cycles
    from app.signals.settings import StrategySettings

    resolved = settings or StrategySettings()
    return build_context(
        "EURUSD",
        scenario_frames(direction),
        resolved,
        now or SCENARIO_NOW,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def make_config(base_dir: Path, **overrides: Any) -> Config:
    """A fully valid Config rooted at *base_dir*."""
    values: dict[str, Any] = {
        "APP_NAME": "QuantDeck",
        "DATABASE_PATH": str(base_dir / "quantdeck.db"),
        "LOG_PATH": str(base_dir / "quantdeck.log"),
        "SYMBOLS": "EURUSD,GBPUSD",
        "DEFAULT_TIMEFRAME": "M15",
        "SYNC_TIMEFRAMES": "M15,H1",
        "HISTORY_DAYS": "30",
        "MT5_MAX_BARS_PER_REQUEST": "1000",
        "LOG_LEVEL": "INFO",
    }
    values.update(overrides)
    return Config.from_mapping(values, base_dir=base_dir)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_config(tmp_path)


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    database.connect()
    create_schema(database)
    try:
        yield database
    finally:
        database.close()


@pytest.fixture
def repos(db: Database) -> Repositories:
    return Repositories.create(db)
