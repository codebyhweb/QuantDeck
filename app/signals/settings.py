"""Strategy configuration: every tunable number for the signal engine.

Phase-2 requirement 40/41: constants must not be scattered through the code, and
every score weight must be documented. Everything here is read from ``.env``
(with a safe default) so a Phase-3 backtest can vary one parameter at a time.

The module is deliberately free of pandas, SQLite and MetaTrader 5 imports so
that configuration and scoring can be tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from app.errors import ConfigError
from app.timeframes import TIMEFRAMES, is_valid_timeframe, normalize_timeframe

#: Strategy identity. Stored with every signal, so a later phase can tell which
#: rule set produced a row. Bump ``STRATEGY_VERSION`` whenever a rule changes
#: meaning - never reuse a version for different logic.
STRATEGY_NAME = "TrendPullbackV1"
STRATEGY_VERSION = "1.0.0"

#: The timeframe a signal is generated on. Requirement 7.
DEFAULT_SIGNAL_TIMEFRAME = "M15"

#: Higher timeframes consulted for context, strongest first. Requirement 18.
DEFAULT_CONTEXT_TIMEFRAMES: tuple[str, ...] = ("H4", "H1")

#: Trend labels. Used instead of bare strings so typos cannot silently create a
#: new category that no rule recognises.
TREND_STRONG_BULLISH = "strong_bullish"
TREND_BULLISH = "bullish"
TREND_NEUTRAL = "neutral"
TREND_BEARISH = "bearish"
TREND_STRONG_BEARISH = "strong_bearish"

BULLISH_TRENDS = frozenset({TREND_STRONG_BULLISH, TREND_BULLISH})
BEARISH_TRENDS = frozenset({TREND_STRONG_BEARISH, TREND_BEARISH})

#: Market-structure labels.
STRUCTURE_BULLISH = "bullish"
STRUCTURE_BEARISH = "bearish"
STRUCTURE_RANGE = "range"


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_float(key: str, raw: Any, *, default: float) -> float:
    text = _clean(raw)
    if text is None:
        return default
    try:
        return float(text)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a number, got {text!r}") from None


def _to_int(key: str, raw: Any, *, default: int, minimum: int | None = None) -> int:
    text = _clean(raw)
    if text is None:
        return default
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a whole number, got {text!r}") from None
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be at least {minimum}, got {value}.")
    return value


_TRUE_VALUES = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off", "n", "f"})


def _to_bool(key: str, raw: Any, *, default: bool) -> bool:
    text = _clean(raw)
    if text is None:
        return default
    lowered = text.lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ConfigError(f"{key} must be a boolean such as true/false, got {text!r}")


def _to_optional_float(key: str, raw: Any) -> float | None:
    """Parse an optional float. An empty value means "no limit"."""
    text = _clean(raw)
    if text is None:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a number, got {text!r}") from None


def _positive(key: str, value: float) -> float:
    if value <= 0:
        raise ConfigError(f"{key} must be greater than zero, got {value}.")
    return value


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Weights for the 0-100 signal score. They sum to 100 by design.

    Reasoning for each weight (Phase-2 requirement 22: do not assign weights
    arbitrarily):

    ``h4_alignment`` (15)
        The highest timeframe consulted. A signal that fights the H4 trend has
        the worst expectancy of anything this engine can produce, so alignment
        with it carries the joint-largest weight.
    ``h1_alignment`` (15)
        The intermediate timeframe. Same role one level down: it confirms that
        the H4 direction is still current rather than stale.
    ``m15_trend`` (15)
        The entry timeframe's own EMA stack. This is the timeframe the signal is
        acted on, so it is weighted equally with the two above.
    ``pullback`` (10)
        How well price has retraced toward EMA20/EMA50 *without* breaking the
        trend. This is the specific edge "Trend Pullback" claims, so it earns a
        full component - but not the largest one, because a perfectly formed
        pullback in a hostile higher timeframe is still a bad trade.
    ``momentum`` (15)
        RSI, MACD histogram and ADX agreement. Momentum is what turns a
        technically aligned setup into a moving one, hence joint-largest.
    ``structure`` (10)
        Swing structure (HH/HL vs LH/LL) and break of structure. Weighted below
        the trend components because it is derived from the same price series as
        the EMAs and so is partly redundant with them.
    ``levels`` (10)
        Room to the nearest opposing support/resistance. A setup with no room
        before the next level has poor expectancy even if everything else agrees.
    ``volatility`` (5)
        ATR/price regime. It is a *tradability* filter rather than a directional
        one, so it is deliberately the smallest structural component.
    ``risk_reward`` (5)
        Quality of the achieved R:R above the hard minimum. The hard minimum is
        already a veto (requirement 28), so this only grades the surplus.
    """

    h4_alignment: float = 15.0
    h1_alignment: float = 15.0
    m15_trend: float = 15.0
    pullback: float = 10.0
    momentum: float = 15.0
    structure: float = 10.0
    levels: float = 10.0
    volatility: float = 5.0
    risk_reward: float = 5.0

    @property
    def total(self) -> float:
        return (
            self.h4_alignment
            + self.h1_alignment
            + self.m15_trend
            + self.pullback
            + self.momentum
            + self.structure
            + self.levels
            + self.volatility
            + self.risk_reward
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "h4_alignment": self.h4_alignment,
            "h1_alignment": self.h1_alignment,
            "m15_trend": self.m15_trend,
            "pullback": self.pullback,
            "momentum": self.momentum,
            "structure": self.structure,
            "levels": self.levels,
            "volatility": self.volatility,
            "risk_reward": self.risk_reward,
        }


@dataclass(frozen=True, slots=True)
class StrategySettings:
    """Immutable, validated Phase-2 configuration."""

    # -- timeframes --------------------------------------------------------
    signal_timeframe: str = DEFAULT_SIGNAL_TIMEFRAME
    context_timeframes: tuple[str, ...] = DEFAULT_CONTEXT_TIMEFRAMES

    # -- indicator periods -------------------------------------------------
    ema_fast: int = 20
    ema_slow: int = 50
    ema_long: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    adx_period: int = 14

    # -- structure ---------------------------------------------------------
    #: Bars required on each side of a candidate swing point. Confirmation of a
    #: swing therefore needs ``swing_right`` bars *after* it - see
    #: :mod:`app.analysis.structure` for the look-ahead implications.
    swing_left: int = 2
    swing_right: int = 2
    #: How many confirmed swings to keep when deriving structure and levels.
    swing_lookback: int = 12

    # -- momentum / trend thresholds --------------------------------------
    #: Wilder's ADX below this is conventionally "no trend". Used as a graded
    #: quality input, never as a standalone trigger.
    adx_trend_threshold: float = 20.0
    #: RSI levels treated as "extreme". Requirement 15: these are *context*, not
    #: automatic reversals, so they only produce a warning.
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    #: RSI must be inside this band to count as "reasonable" for a long entry.
    rsi_long_min: float = 45.0
    rsi_long_max: float = 70.0
    rsi_short_min: float = 30.0
    rsi_short_max: float = 55.0

    # -- volatility --------------------------------------------------------
    #: ATR as a fraction of price. Thresholds are per-engine rather than
    #: per-symbol so they compare across instruments; both are configurable and
    #: deliberately wide, because "low" and "high" are regime descriptions here,
    #: not trading signals.
    volatility_low_atr_percent: float = 0.03
    volatility_high_atr_percent: float = 0.35

    # -- pullback ----------------------------------------------------------
    #: Price is considered "at a normal pullback distance" when it is within this
    #: many ATRs of EMA_fast without having touched it.
    #:
    #: Measured, not guessed: over ~12,000 in-uptrend M15 bars of real EURUSD,
    #: GBPUSD, USDJPY and XAUUSD data, ``(close - EMA20) / ATR`` has a median of
    #: +0.5 ATR, a mean absolute value of 1.0 ATR, a 75th percentile of +1.3 and a
    #: 95th percentile of +2.5. A bar whose low actually reaches EMA20 and closes
    #: back above it happens on ~16% of uptrend bars.
    pullback_max_atr_distance: float = 1.0

    # -- risk --------------------------------------------------------------
    atr_stop_multiplier: float = 1.5
    min_risk_reward: float = 2.0
    #: Minimum room, in R multiples, between the reference entry and the nearest
    #: opposing confirmed level. The target is always placed at ``min_risk_reward``
    #: (requirement 27), so this is what actually stops the engine from planning a
    #: 2R target into a level that sits 0.4R away. Failing it is a veto
    #: (requirement 28), not a score penalty.
    min_level_room_r: float = 1.0
    #: Optional hard cap on the spread, in points. Empty = no filter, because a
    #: correct limit is broker- and instrument-specific and inventing one would
    #: silently veto valid setups.
    max_spread_points: float | None = None

    # -- scoring -----------------------------------------------------------
    min_signal_score: float = 75.0
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    #: Whether to archive WAIT decisions. Off by default: a watch loop produces
    #: one decision per closed M15 candle, and the overwhelming majority are
    #: refusals - roughly 140k rows a year for four symbols, each carrying a
    #: multi-kilobyte JSON snapshot. WAIT explanations are still printed in full;
    #: they are simply not written to the journal unless a study needs them.
    store_wait_signals: bool = False

    #: Minimum bars of history required before any indicator value is treated as
    #: usable. ``ema_long`` dominates this; the extra margin lets wilder-smoothed
    #: indicators (RSI/ATR/ADX) settle, since they are seeded from the first bar.
    history_bars: int = 300

    # -- provenance --------------------------------------------------------
    strategy_name: str = STRATEGY_NAME
    strategy_version: str = STRATEGY_VERSION

    # -- derived -----------------------------------------------------------
    @property
    def max_period(self) -> int:
        return max(self.ema_long, self.ema_slow, self.ema_fast, self.macd_slow, self.adx_period * 2)

    def min_bars_required(self) -> int:
        """Bars needed before a signal may be produced.

        ``history_bars`` is operator-tunable, but it can never be lower than what
        the configured periods mathematically need, otherwise EMA200 would be
        reported from a 50-bar history and silently mean something else.
        """
        return max(self.history_bars, self.max_period + self.atr_period, self.ema_long + self.atr_period)

    def validate(self) -> None:
        """Raise :class:`ConfigError` for combinations that cannot work."""
        if not is_valid_timeframe(self.signal_timeframe):
            raise ConfigError(
                f"SIGNAL_TIMEFRAME {self.signal_timeframe!r} is not a supported timeframe. "
                f"Supported: {', '.join(TIMEFRAMES)}"
            )
        for name in self.context_timeframes:
            if not is_valid_timeframe(name):
                raise ConfigError(
                    f"CONTEXT_TIMEFRAMES contains an unsupported timeframe {name!r}. "
                    f"Supported: {', '.join(TIMEFRAMES)}"
                )
        if self.ema_fast >= self.ema_slow:
            raise ConfigError(
                f"EMA_FAST ({self.ema_fast}) must be smaller than EMA_SLOW ({self.ema_slow})."
            )
        if self.ema_slow >= self.ema_long:
            raise ConfigError(
                f"EMA_SLOW ({self.ema_slow}) must be smaller than EMA_LONG ({self.ema_long})."
            )
        if self.macd_fast >= self.macd_slow:
            raise ConfigError(
                f"MACD_FAST ({self.macd_fast}) must be smaller than MACD_SLOW ({self.macd_slow})."
            )
        if self.rsi_long_min >= self.rsi_long_max:
            raise ConfigError("RSI_LONG_MIN must be smaller than RSI_LONG_MAX.")
        if self.rsi_short_min >= self.rsi_short_max:
            raise ConfigError("RSI_SHORT_MIN must be smaller than RSI_SHORT_MAX.")
        if self.volatility_low_atr_percent >= self.volatility_high_atr_percent:
            raise ConfigError(
                "VOLATILITY_LOW_ATR_PERCENT must be smaller than VOLATILITY_HIGH_ATR_PERCENT."
            )
        if not 0 < self.min_signal_score <= 100:
            raise ConfigError(
                f"MIN_SIGNAL_SCORE must be within 0-100, got {self.min_signal_score}."
            )
        if self.weights.total <= 0:
            raise ConfigError("Signal score weights must sum to more than zero.")
        if self.signal_timeframe in self.context_timeframes:
            raise ConfigError(
                f"SIGNAL_TIMEFRAME ({self.signal_timeframe}) must not also appear in "
                "CONTEXT_TIMEFRAMES - the entry timeframe is always analysed separately."
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "StrategySettings":
        """Build settings from a plain mapping (the same one ``Config`` sees)."""
        signal_timeframe = normalize_timeframe(
            _clean(values.get("SIGNAL_TIMEFRAME")) or DEFAULT_SIGNAL_TIMEFRAME
        )
        if not is_valid_timeframe(signal_timeframe):
            raise ConfigError(f"SIGNAL_TIMEFRAME {signal_timeframe!r} is not a supported timeframe.")

        raw_context = _clean(values.get("CONTEXT_TIMEFRAMES"))
        context: list[str] = []
        if raw_context:
            for chunk in raw_context.split(","):
                name = normalize_timeframe(chunk)
                if not name:
                    continue
                if not is_valid_timeframe(name):
                    raise ConfigError(f"CONTEXT_TIMEFRAMES contains an unsupported timeframe {name!r}.")
                if name not in context:
                    context.append(name)
        else:
            context = list(DEFAULT_CONTEXT_TIMEFRAMES)
        if not context:
            raise ConfigError("CONTEXT_TIMEFRAMES must list at least one higher timeframe.")

        weights = ScoreWeights(
            h4_alignment=_to_float("SCORE_WEIGHT_H4_ALIGNMENT", values.get("SCORE_WEIGHT_H4_ALIGNMENT"), default=15.0),
            h1_alignment=_to_float("SCORE_WEIGHT_H1_ALIGNMENT", values.get("SCORE_WEIGHT_H1_ALIGNMENT"), default=15.0),
            m15_trend=_to_float("SCORE_WEIGHT_M15_TREND", values.get("SCORE_WEIGHT_M15_TREND"), default=15.0),
            pullback=_to_float("SCORE_WEIGHT_PULLBACK", values.get("SCORE_WEIGHT_PULLBACK"), default=10.0),
            momentum=_to_float("SCORE_WEIGHT_MOMENTUM", values.get("SCORE_WEIGHT_MOMENTUM"), default=15.0),
            structure=_to_float("SCORE_WEIGHT_STRUCTURE", values.get("SCORE_WEIGHT_STRUCTURE"), default=10.0),
            levels=_to_float("SCORE_WEIGHT_LEVELS", values.get("SCORE_WEIGHT_LEVELS"), default=10.0),
            volatility=_to_float("SCORE_WEIGHT_VOLATILITY", values.get("SCORE_WEIGHT_VOLATILITY"), default=5.0),
            risk_reward=_to_float("SCORE_WEIGHT_RISK_REWARD", values.get("SCORE_WEIGHT_RISK_REWARD"), default=5.0),
        )
        if weights.total <= 0:
            raise ConfigError("Signal score weights must sum to more than zero.")

        settings = cls(
            signal_timeframe=signal_timeframe,
            context_timeframes=tuple(context),
            ema_fast=_to_int("EMA_FAST", values.get("EMA_FAST"), default=20, minimum=2),
            ema_slow=_to_int("EMA_SLOW", values.get("EMA_SLOW"), default=50, minimum=3),
            ema_long=_to_int("EMA_LONG", values.get("EMA_LONG"), default=200, minimum=4),
            rsi_period=_to_int("RSI_PERIOD", values.get("RSI_PERIOD"), default=14, minimum=2),
            macd_fast=_to_int("MACD_FAST", values.get("MACD_FAST"), default=12, minimum=2),
            macd_slow=_to_int("MACD_SLOW", values.get("MACD_SLOW"), default=26, minimum=3),
            macd_signal=_to_int("MACD_SIGNAL", values.get("MACD_SIGNAL"), default=9, minimum=2),
            atr_period=_to_int("ATR_PERIOD", values.get("ATR_PERIOD"), default=14, minimum=2),
            adx_period=_to_int("ADX_PERIOD", values.get("ADX_PERIOD"), default=14, minimum=2),
            swing_left=_to_int("SWING_LEFT", values.get("SWING_LEFT"), default=2, minimum=1),
            swing_right=_to_int("SWING_RIGHT", values.get("SWING_RIGHT"), default=2, minimum=1),
            swing_lookback=_to_int("SWING_LOOKBACK", values.get("SWING_LOOKBACK"), default=12, minimum=2),
            adx_trend_threshold=_to_float("ADX_TREND_THRESHOLD", values.get("ADX_TREND_THRESHOLD"), default=20.0),
            rsi_overbought=_to_float("RSI_OVERBOUGHT", values.get("RSI_OVERBOUGHT"), default=70.0),
            rsi_oversold=_to_float("RSI_OVERSOLD", values.get("RSI_OVERSOLD"), default=30.0),
            rsi_long_min=_to_float("RSI_LONG_MIN", values.get("RSI_LONG_MIN"), default=45.0),
            rsi_long_max=_to_float("RSI_LONG_MAX", values.get("RSI_LONG_MAX"), default=70.0),
            rsi_short_min=_to_float("RSI_SHORT_MIN", values.get("RSI_SHORT_MIN"), default=30.0),
            rsi_short_max=_to_float("RSI_SHORT_MAX", values.get("RSI_SHORT_MAX"), default=55.0),
            volatility_low_atr_percent=_to_float(
                "VOLATILITY_LOW_ATR_PERCENT", values.get("VOLATILITY_LOW_ATR_PERCENT"), default=0.03
            ),
            volatility_high_atr_percent=_to_float(
                "VOLATILITY_HIGH_ATR_PERCENT", values.get("VOLATILITY_HIGH_ATR_PERCENT"), default=0.35
            ),
            pullback_max_atr_distance=_to_float(
                "PULLBACK_MAX_ATR_DISTANCE", values.get("PULLBACK_MAX_ATR_DISTANCE"), default=1.0
            ),
            atr_stop_multiplier=_positive(
                "ATR_STOP_MULTIPLIER",
                _to_float("ATR_STOP_MULTIPLIER", values.get("ATR_STOP_MULTIPLIER"), default=1.5),
            ),
            min_risk_reward=_positive(
                "MIN_RISK_REWARD",
                _to_float("MIN_RISK_REWARD", values.get("MIN_RISK_REWARD"), default=2.0),
            ),
            min_level_room_r=_positive(
                "MIN_LEVEL_ROOM_R",
                _to_float("MIN_LEVEL_ROOM_R", values.get("MIN_LEVEL_ROOM_R"), default=1.0),
            ),
            max_spread_points=_to_optional_float("MAX_SPREAD_POINTS", values.get("MAX_SPREAD_POINTS")),
            min_signal_score=_to_float("MIN_SIGNAL_SCORE", values.get("MIN_SIGNAL_SCORE"), default=75.0),
            store_wait_signals=_to_bool(
                "STORE_WAIT_SIGNALS", values.get("STORE_WAIT_SIGNALS"), default=False
            ),
            weights=weights,
            history_bars=_to_int("SIGNAL_HISTORY_BARS", values.get("SIGNAL_HISTORY_BARS"), default=300, minimum=50),
        )
        settings.validate()
        return settings

    def safe_summary(self) -> dict[str, Any]:
        """Settings summary for logging (no secrets exist here)."""
        return {
            "strategy": f"{self.strategy_name} {self.strategy_version}",
            "signal_timeframe": self.signal_timeframe,
            "context_timeframes": ",".join(self.context_timeframes),
            "ema": f"{self.ema_fast}/{self.ema_slow}/{self.ema_long}",
            "rsi_period": self.rsi_period,
            "macd": f"{self.macd_fast}/{self.macd_slow}/{self.macd_signal}",
            "atr_period": self.atr_period,
            "adx_period": self.adx_period,
            "swings": f"left={self.swing_left},right={self.swing_right},lookback={self.swing_lookback}",
            "atr_stop_multiplier": self.atr_stop_multiplier,
            "min_risk_reward": self.min_risk_reward,
            "min_level_room_r": self.min_level_room_r,
            "max_spread_points": self.max_spread_points,
            "min_signal_score": self.min_signal_score,
            "store_wait_signals": self.store_wait_signals,
            "history_bars": self.min_bars_required(),
            "weights": self.weights.as_dict(),
        }


#: Phase-2 configuration keys, so tooling and tests can isolate the environment.
SIGNAL_ENV_KEYS: tuple[str, ...] = (
    "SIGNAL_TIMEFRAME",
    "CONTEXT_TIMEFRAMES",
    "SIGNAL_HISTORY_BARS",
    "EMA_FAST",
    "EMA_SLOW",
    "EMA_LONG",
    "RSI_PERIOD",
    "MACD_FAST",
    "MACD_SLOW",
    "MACD_SIGNAL",
    "ATR_PERIOD",
    "ADX_PERIOD",
    "SWING_LEFT",
    "SWING_RIGHT",
    "SWING_LOOKBACK",
    "ADX_TREND_THRESHOLD",
    "RSI_OVERBOUGHT",
    "RSI_OVERSOLD",
    "RSI_LONG_MIN",
    "RSI_LONG_MAX",
    "RSI_SHORT_MIN",
    "RSI_SHORT_MAX",
    "VOLATILITY_LOW_ATR_PERCENT",
    "VOLATILITY_HIGH_ATR_PERCENT",
    "PULLBACK_MAX_ATR_DISTANCE",
    "ATR_STOP_MULTIPLIER",
    "MIN_RISK_REWARD",
    "MIN_LEVEL_ROOM_R",
    "MAX_SPREAD_POINTS",
    "MIN_SIGNAL_SCORE",
    "STORE_WAIT_SIGNALS",
    "SCORE_WEIGHT_H4_ALIGNMENT",
    "SCORE_WEIGHT_H1_ALIGNMENT",
    "SCORE_WEIGHT_M15_TREND",
    "SCORE_WEIGHT_PULLBACK",
    "SCORE_WEIGHT_MOMENTUM",
    "SCORE_WEIGHT_STRUCTURE",
    "SCORE_WEIGHT_LEVELS",
    "SCORE_WEIGHT_VOLATILITY",
    "SCORE_WEIGHT_RISK_REWARD",
)


__all__ = [
    "BEARISH_TRENDS",
    "BULLISH_TRENDS",
    "DEFAULT_CONTEXT_TIMEFRAMES",
    "DEFAULT_SIGNAL_TIMEFRAME",
    "SIGNAL_ENV_KEYS",
    "STRATEGY_NAME",
    "STRATEGY_VERSION",
    "STRUCTURE_BEARISH",
    "STRUCTURE_BULLISH",
    "STRUCTURE_RANGE",
    "ScoreWeights",
    "StrategySettings",
    "TREND_BEARISH",
    "TREND_BULLISH",
    "TREND_NEUTRAL",
    "TREND_STRONG_BEARISH",
    "TREND_STRONG_BULLISH",
]
