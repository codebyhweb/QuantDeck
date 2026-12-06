"""Real MT5 market data: historical candles and current ticks.

Everything here calls the official MetaTrader 5 Python API. No values are ever
generated, interpolated or simulated (Phase-1 requirement 30).

Two MT5 behaviours shape the implementation:

* ``copy_rates_range`` silently returns "no data" both for a genuinely empty
  window and for a failed request; ``mt5.last_error()`` is therefore read after
  every call and non-benign codes are raised as :class:`MT5DataError`.
* A single request can exceed the terminal's ``maxbars`` limit, so long ranges
  are split into chunks sized by ``MT5_MAX_BARS_PER_REQUEST``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterator

import pandas as pd

from app.config import Config
from app.errors import MT5DataError, MT5Error, MT5UnavailableError
from app.logging_config import get_logger
from app.mt5.connection import MT5_AVAILABLE, OK_ERROR_CODES, MT5Connection
from app.timeframes import is_valid_timeframe, normalize_timeframe, timeframe_seconds
from app.timeutils import UTC, ensure_utc, utc_now

logger = get_logger(__name__)

#: Column layout produced by :func:`normalize_rates`. ``timestamp`` is an
#: aware-UTC pandas Timestamp; the rest mirror MT5's raw rate fields.
RATE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
)

_NUMERIC_FLOAT_COLUMNS = ("open", "high", "low", "close")
_NUMERIC_INT_COLUMNS = ("tick_volume", "spread", "real_volume")

#: How far the newest M1 bar may sit from an exact 30-minute boundary before the
#: clock measurement is considered untrustworthy. A quiet symbol can leave the
#: current M1 bar a couple of minutes stale, but a closed market drifts for hours.
MAX_OFFSET_DRIFT = timedelta(minutes=5)


def mt5_timeframe(name: str) -> int:
    """Map a timeframe name (``M15``) to the ``mt5.TIMEFRAME_M15`` constant."""
    key = normalize_timeframe(name)
    if not is_valid_timeframe(key):
        raise MT5Error(f"Unsupported timeframe {name!r}.")
    if not MT5_AVAILABLE:
        raise MT5UnavailableError("MetaTrader5 is not available, cannot map timeframes.")
    import MetaTrader5 as mt5

    constant = getattr(mt5, f"TIMEFRAME_{key}", None)
    if constant is None:  # pragma: no cover - all supported names exist in MT5
        raise MT5Error(f"MetaTrader5 exposes no TIMEFRAME_{key} constant.")
    return int(constant)


@dataclass(frozen=True, slots=True)
class TickSnapshot:
    """One real tick as returned by ``mt5.symbol_info_tick()``."""

    symbol: str
    timestamp: datetime | None
    time_msc: int | None
    bid: float | None
    ask: float | None
    last: float | None
    volume: int | None
    flags: int | None
    volume_real: float | None
    received_at: datetime

    @property
    def spread(self) -> float | None:
        """Ask minus bid, in price units, when both sides are quoted."""
        if self.bid is None or self.ask is None:
            return None
        return round(self.ask - self.bid, 10)

    def spread_in_points(self, point: float | None) -> float | None:
        """Spread divided by *point* (the broker's point size for the symbol)."""
        spread = self.spread
        if spread is None or not point:
            return None
        return spread / point

    @classmethod
    def from_namedtuple(
        cls, symbol: str, tick: Any, *, server_offset: timedelta = timedelta(0)
    ) -> "TickSnapshot":
        raw_time = getattr(tick, "time", None)
        timestamp = None
        if raw_time is not None:
            # MT5 gives the broker's server clock; subtract its lead over UTC.
            timestamp = datetime.fromtimestamp(int(raw_time), tz=UTC) - server_offset
        time_msc = getattr(tick, "time_msc", None)
        return cls(
            symbol=symbol,
            timestamp=timestamp,
            time_msc=int(time_msc) if time_msc is not None else None,
            bid=getattr(tick, "bid", None),
            ask=getattr(tick, "ask", None),
            last=getattr(tick, "last", None),
            volume=getattr(tick, "volume", None),
            flags=getattr(tick, "flags", None),
            volume_real=getattr(tick, "volume_real", None),
            received_at=utc_now(),
        )


def empty_frame() -> pd.DataFrame:
    """An empty DataFrame with the canonical :data:`RATE_COLUMNS` layout."""
    data: dict[str, Any] = {"timestamp": pd.Series(dtype="datetime64[ns, UTC]")}
    for column in _NUMERIC_FLOAT_COLUMNS:
        data[column] = pd.Series(dtype="float64")
    for column in _NUMERIC_INT_COLUMNS:
        data[column] = pd.Series(dtype="int64")
    return pd.DataFrame(data)[list(RATE_COLUMNS)]


def normalize_rates(raw: Any, *, server_offset: timedelta = timedelta(0)) -> pd.DataFrame:
    """Convert a raw MT5 rate array into a normalised, UTC-indexed DataFrame.

    **Timezone contract.** MT5 epoch fields carry the *terminal's* wall clock,
    which for FX brokers is broker server time (MetaQuotes-Demo runs at GMT+3).
    They are NOT UTC. ``server_offset`` is that clock's lead over UTC, and it is
    subtracted here so what lands in the database is true UTC. Passing the
    default zero would label server time as UTC and shift every candle - so the
    service always supplies a measured value.

    No candle *value* is ever altered; only the timestamps are converted and the
    types pinned so SQLite and pandas agree.
    """
    if raw is None or len(raw) == 0:
        return empty_frame()

    frame = pd.DataFrame(
        {
            "time": raw["time"],
            "open": raw["open"],
            "high": raw["high"],
            "low": raw["low"],
            "close": raw["close"],
            "tick_volume": raw["tick_volume"],
            "spread": raw["spread"],
            "real_volume": raw["real_volume"],
        }
    )

    frame["timestamp"] = pd.to_datetime(
        frame["time"].astype("int64"), unit="s", utc=True, errors="coerce"
    )
    frame = frame.dropna(subset=["timestamp"])
    if server_offset:
        # Server wall clock -> true UTC.
        frame["timestamp"] = frame["timestamp"] - server_offset

    for column in _NUMERIC_FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in _NUMERIC_INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int64")

    frame = frame[list(RATE_COLUMNS)]
    # A chunk boundary can hand back the same bar twice; keep one copy.
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return frame


def frame_to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a normalised frame into plain-dict rows for the database layer.

    Doing this here keeps ``app.database`` free of any pandas dependency.
    """
    records: list[dict[str, Any]] = []
    for timestamp, open_, high, low, close, tick_volume, spread, real_volume in frame[
        list(RATE_COLUMNS)
    ].itertuples(index=False, name=None):
        if hasattr(timestamp, "to_pydatetime"):
            timestamp = timestamp.to_pydatetime()
        records.append(
            {
                "timestamp": ensure_utc(timestamp),
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "tick_volume": int(tick_volume),
                "spread": int(spread),
                "real_volume": int(real_volume),
            }
        )
    return records


def _mt5_argument(value: datetime) -> datetime:
    """Prepare a datetime for an MT5 ``copy_rates_range`` argument.

    **This must stay timezone-AWARE.** Measured behaviour of the MetaTrader5
    Python API (verified against a live terminal):

    * an aware datetime is used verbatim as a **server wall clock**;
    * a naive datetime is converted using the **OS local timezone** first, which
      silently shifts the window by the machine's UTC offset.

    Stripping the tzinfo therefore introduces a second, machine-dependent error
    on top of the broker's own clock offset. Callers pass
    ``utc_instant + server_offset`` so that the value reads as the server clock.
    """
    return ensure_utc(value)


class MarketDataService:
    """Reads real candles and real ticks from the connected terminal."""

    def __init__(self, connection: MT5Connection, config: Config | None = None) -> None:
        self.connection = connection
        self.config = config
        self.max_bars_per_request = (
            config.mt5_max_bars_per_request if config is not None else 50_000
        )
        #: Measured (or configured) lead of the terminal clock over UTC.
        self._server_offset: timedelta | None = None

    # -- terminal clock ----------------------------------------------------
    @property
    def server_offset(self) -> timedelta | None:
        """Lead of the terminal's clock over UTC, once known."""
        return self._server_offset

    def reset_server_offset(self) -> None:
        """Forget the cached offset (used by tests and after a reconnect)."""
        self._server_offset = None

    def set_server_offset(self, offset: timedelta) -> None:
        """Pin the terminal clock offset (a configured value or a stored one)."""
        self._server_offset = offset

    def _error_text(self) -> str:
        """MT5 error text for a message, without assuming a connection exists.

        Detection only needs the MT5 module, so it can be called on a service
        built without a connection. Formatting an error must never be the thing
        that raises.
        """
        return self.connection.error_text() if self.connection is not None else "no connection"

    def server_utc_offset(self, symbol: str | None = None) -> timedelta:
        """Return the terminal's lead over UTC, detecting it once if needed.

        Uses ``MT5_SERVER_UTC_OFFSET`` when configured, otherwise measures it.
        Cached for the session because broker offsets change only at DST.
        """
        if self._server_offset is None:
            configured = self.config.mt5_server_utc_offset if self.config is not None else None
            if configured is not None:
                self._server_offset = timedelta(minutes=configured)
                logger.info(
                    "Using configured MT5 server clock offset: %+.2f h (MT5_SERVER_UTC_OFFSET=%d min).",
                    configured / 60,
                    configured,
                )
            else:
                if symbol is None:
                    raise MT5DataError(
                        "A symbol is required to detect the MT5 server clock offset. "
                        "Set MT5_SERVER_UTC_OFFSET in .env to supply it directly."
                    )
                self._server_offset = self.detect_server_utc_offset(symbol)
        return self._server_offset

    def detect_server_utc_offset(self, symbol: str) -> timedelta:
        """Measure the terminal's clock offset from UTC using the newest M1 bar.

        A bar boundary is exact, whereas a tick carries a few seconds of latency,
        so the newest M1 bar's open time is compared with the current UTC minute.
        The result is snapped to the nearest 30 minutes because real broker
        offsets are multiples of 15/30/60 minutes.

        Raises:
            MT5DataError: when no trustworthy offset can be measured. Bar times
                alone cannot distinguish "the broker's clock is ahead" from "the
                market has been closed for that long", so a bar that is more than
                :data:`MAX_OFFSET_DRIFT` stale is treated as untrustworthy rather
                than guessed. The caller must then use a stored or configured
                offset; mis-stamping every candle is far worse than failing.
        """
        import MetaTrader5 as mt5

        bars = mt5.copy_rates_from_pos(symbol, mt5_timeframe("M1"), 0, 1)
        if bars is None or len(bars) == 0:
            raise MT5DataError(
                f"Cannot determine the MT5 server clock offset: no M1 bar available for "
                f"{symbol!r} (MT5 error {self._error_text()}). Set "
                "MT5_SERVER_UTC_OFFSET in .env instead."
            )

        minute_floor = utc_now().replace(second=0, microsecond=0)
        bar_open = datetime.fromtimestamp(int(bars[0]["time"]), tz=UTC)
        raw_offset = bar_open - minute_floor

        half_hour = 1_800
        snapped = timedelta(
            seconds=round(raw_offset.total_seconds() / half_hour) * half_hour
        )
        drift = snapped - raw_offset

        if abs(snapped) > timedelta(hours=14) or abs(drift) > MAX_OFFSET_DRIFT:
            raise MT5DataError(
                f"Cannot determine the MT5 server clock offset reliably: the newest "
                f"{symbol} M1 bar is {abs(drift)} away from an exact 30-minute "
                f"boundary (measured {raw_offset}). This usually means the market is "
                "closed, which is indistinguishable from a clock offset. Set "
                "MT5_SERVER_UTC_OFFSET in .env (e.g. '180' for GMT+3, '-300' for "
                "GMT-5) and re-run."
            )

        logger.info(
            "Detected MT5 server clock offset: %+.2f h (%d min) from %s.",
            snapped.total_seconds() / 3600,
            int(snapped.total_seconds() // 60),
            symbol,
        )
        return snapped

    # -- candles -----------------------------------------------------------
    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        *,
        max_bars_per_request: int | None = None,
    ) -> pd.DataFrame:
        """Fetch real candles in ``[start, end]`` (UTC), chunked automatically.

        Returns a normalised DataFrame; empty when the broker has no bars in
        the requested window (normal for ranges older than the broker's
        history depth).
        """
        self.connection.require_connected()
        key = normalize_timeframe(timeframe)
        import MetaTrader5 as mt5

        constant = mt5_timeframe(key)
        offset = self.server_utc_offset(symbol)
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        now = utc_now()
        if end_utc > now:
            end_utc = now
        if end_utc <= start_utc:
            logger.debug(
                "fetch_candles(%s %s): empty request window %s -> %s.",
                symbol,
                key,
                start_utc,
                end_utc,
            )
            return empty_frame()

        chunk_bars = int(max_bars_per_request or self.max_bars_per_request)
        logger.info(
            "Requesting %s %s candles from %s UTC to %s UTC (chunks of %d bars).",
            symbol,
            key,
            start_utc.strftime("%Y-%m-%d %H:%M:%S"),
            end_utc.strftime("%Y-%m-%d %H:%M:%S"),
            chunk_bars,
        )

        frames: list[pd.DataFrame] = []
        empty_windows = 0
        for cursor, chunk_end in self.iter_windows(
            start_utc, end_utc, key, max_bars_per_request=chunk_bars
        ):
            # MT5 date arguments are read as a SERVER wall clock, so the UTC window
            # is shifted by the measured offset before asking. The values stay
            # tz-aware: a naive datetime would be run through the OS timezone.
            raw = mt5.copy_rates_range(
                symbol,
                constant,
                _mt5_argument(cursor + offset),
                _mt5_argument(chunk_end + offset),
            )
            if raw is None:
                code, message = self.connection.last_error()
                if code not in OK_ERROR_CODES:
                    raise MT5DataError(
                        f"mt5.copy_rates_range({symbol!r}, {key}, {cursor} UTC, "
                        f"{chunk_end} UTC) failed (MT5 error {code}: {message})."
                    )
                empty_windows += 1
                logger.debug("No bars returned for %s %s window ending %s.", symbol, key, chunk_end)
            elif len(raw) == 0:
                empty_windows += 1
            else:
                frames.append(normalize_rates(raw, server_offset=offset))

        if not frames:
            logger.warning(
                "%s %s: MT5 returned no candles for %s..%s UTC "
                "(%d empty window(s)). The broker may not keep history that far back.",
                symbol,
                key,
                start_utc.strftime("%Y-%m-%d"),
                end_utc.strftime("%Y-%m-%d"),
                empty_windows,
            )
            return empty_frame()

        combined = pd.concat(frames, ignore_index=True)
        combined = (
            combined.sort_values("timestamp")
            .drop_duplicates("timestamp")
            .reset_index(drop=True)
        )

        # Safety net for the clock convention. When the window ends "now", the
        # newest bar must be close to now: if it is not, either the market is
        # closed or the measured offset no longer matches the broker's clock.
        if now - end_utc < timedelta(minutes=5):
            newest = combined["timestamp"].iloc[-1].to_pydatetime()
            lag = now - newest
            if lag > 3 * timedelta(seconds=timeframe_seconds(key)):
                logger.warning(
                    "%s %s: the newest candle returned is %s older than the requested "
                    "end (%s). Either the market is closed, or the terminal clock "
                    "offset no longer matches (measured %s). Verify "
                    "MT5_SERVER_UTC_OFFSET if timestamps look wrong.",
                    symbol,
                    key,
                    lag,
                    end_utc.strftime("%Y-%m-%d %H:%M:%S"),
                    offset,
                )

        logger.info(
            "%s %s: received %d candles (%s UTC -> %s UTC).",
            symbol,
            key,
            len(combined),
            combined["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            combined["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
        )
        return combined

    def fetch_latest_candles(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Fetch the *count* most recent real candles (``copy_rates_from_pos``)."""
        self.connection.require_connected()
        key = normalize_timeframe(timeframe)
        import MetaTrader5 as mt5

        constant = mt5_timeframe(key)
        offset = self.server_utc_offset(symbol)
        raw = mt5.copy_rates_from_pos(symbol, constant, 0, int(count))
        if raw is None:
            code, message = self.connection.last_error()
            if code not in OK_ERROR_CODES:
                raise MT5DataError(
                    f"mt5.copy_rates_from_pos({symbol!r}, {key}, 0, {count}) failed "
                    f"(MT5 error {code}: {message})."
                )
            return empty_frame()
        return normalize_rates(raw, server_offset=offset)

    # -- ticks -------------------------------------------------------------
    def fetch_tick(self, symbol: str) -> TickSnapshot:
        """Retrieve the broker's current tick for *symbol*.

        Raises:
            MT5DataError: when MT5 returns no tick (symbol not in Market Watch,
                no quotes yet, or market closed).
        """
        self.connection.require_connected()
        import MetaTrader5 as mt5

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise MT5DataError(
                f"mt5.symbol_info_tick({symbol!r}) returned no data "
                f"(MT5 error {self.connection.error_text()}). Ensure the symbol is "
                "visible in Market Watch and the market is open."
            )
        snapshot = TickSnapshot.from_namedtuple(
            symbol, tick, server_offset=self.server_utc_offset(symbol)
        )
        logger.info(
            "Tick %s: bid=%s ask=%s last=%s time_msc=%s",
            symbol,
            snapshot.bid,
            snapshot.ask,
            snapshot.last,
            snapshot.time_msc,
        )
        return snapshot

    # -- helpers -----------------------------------------------------------
    def iter_windows(
        self,
        start: datetime,
        end: datetime,
        timeframe: str,
        *,
        max_bars_per_request: int | None = None,
    ) -> Iterator[tuple[datetime, datetime]]:
        """Yield the request windows :meth:`fetch_candles` splits a range into.

        Chunking exists because a single MT5 request can exceed the terminal's
        ``maxbars`` limit. Windows tile the range with no holes; overlapping
        boundary bars are collapsed later by :func:`normalize_rates`.
        """
        chunk_seconds = timeframe_seconds(timeframe) * max(
            1, int(max_bars_per_request or self.max_bars_per_request)
        )
        cursor = ensure_utc(start)
        end_utc = ensure_utc(end)
        while cursor < end_utc:
            chunk_end = min(cursor + timedelta(seconds=chunk_seconds), end_utc)
            yield cursor, chunk_end
            cursor = chunk_end


__all__ = [
    "MarketDataService",
    "RATE_COLUMNS",
    "TickSnapshot",
    "empty_frame",
    "frame_to_records",
    "mt5_timeframe",
    "normalize_rates",
]
