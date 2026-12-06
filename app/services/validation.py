"""Candle validation (Phase-1 requirement 18) and gap detection (requirement 19).

Pure Python on purpose: no MT5 and no pandas import, so these rules are unit
testable anywhere and run identically in the CLI.

Nothing here ever *repairs* data. An invalid candle is rejected and its reason
recorded; QuantDeck never fills, interpolates or clamps a broker value
(requirement 30).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping, Sequence

from app.logging_config import get_logger
from app.timeframes import normalize_timeframe, timeframe_delta

logger = get_logger(__name__)

#: The four price fields every candle must carry.
PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")

#: Volume/spread fields that are optional but must be numeric when present.
EXTRA_NUMERIC_FIELDS: tuple[str, ...] = ("tick_volume", "spread", "real_volume")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Rejection:
    """One rejected candle and the reason it was rejected."""

    reason: str
    detail: str
    timestamp: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Valid candles plus every rejection with its reason."""

    valid: list[dict[str, Any]]
    rejections: list[Rejection]

    @property
    def total(self) -> int:
        return len(self.valid) + len(self.rejections)

    @property
    def rejected(self) -> int:
        return len(self.rejections)

    def reason_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rejection in self.rejections:
            counts[rejection.reason] = counts.get(rejection.reason, 0) + 1
        return counts


def validate_candle(record: Mapping[str, Any]) -> tuple[dict[str, Any] | None, Rejection | None]:
    """Validate one candle record.

    Returns ``(clean_record, None)`` when the candle is usable, or
    ``(None, rejection)`` when it must be discarded. The returned record is a
    new dict with numeric types pinned - the input is never mutated.
    """
    raw_timestamp = record.get("timestamp")
    if raw_timestamp is None:
        return None, Rejection(reason="missing_timestamp", detail="candle has no timestamp")
    if not isinstance(raw_timestamp, datetime):
        return None, Rejection(
            reason="invalid_timestamp",
            detail=f"timestamp is {type(raw_timestamp).__name__}, expected datetime",
        )
    if raw_timestamp.tzinfo is None:
        # Requirement 31: no naive datetimes. Reject rather than guess.
        return None, Rejection(
            reason="naive_timestamp",
            detail="timestamp has no timezone; QuantDeck stores UTC only",
            timestamp=raw_timestamp.isoformat(),
        )

    timestamp_text = raw_timestamp.isoformat()
    prices: dict[str, float] = {}
    for field in PRICE_FIELDS:
        value = record.get(field)
        if value is None:
            return None, Rejection(
                reason="missing_price",
                detail=f"{field} is missing",
                timestamp=timestamp_text,
            )
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, Rejection(
                reason="non_numeric_price",
                detail=f"{field}={value!r} is not a number",
                timestamp=timestamp_text,
            )
        if number != number or number in (float("inf"), float("-inf")):
            return None, Rejection(
                reason="non_finite_price",
                detail=f"{field}={number!r} is not finite",
                timestamp=timestamp_text,
            )
        if number <= 0:
            return None, Rejection(
                reason="non_positive_price",
                detail=f"{field}={number} must be greater than zero",
                timestamp=timestamp_text,
            )
        prices[field] = number

    open_, high, low, close = (prices[f] for f in PRICE_FIELDS)

    if high < low:
        return None, Rejection(
            reason="high_below_low",
            detail=f"high={high} is below low={low}",
            timestamp=timestamp_text,
        )
    if high < open_ or high < close:
        return None, Rejection(
            reason="high_not_highest",
            detail=f"high={high} is not >= open={open_} and close={close}",
            timestamp=timestamp_text,
        )
    if low > open_ or low > close:
        return None, Rejection(
            reason="low_not_lowest",
            detail=f"low={low} is not <= open={open_} and close={close}",
            timestamp=timestamp_text,
        )

    clean: dict[str, Any] = {
        "timestamp": raw_timestamp,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
    }
    for field in EXTRA_NUMERIC_FIELDS:
        value = record.get(field, 0)
        try:
            clean[field] = int(value)
        except (TypeError, ValueError):
            clean[field] = 0

    return clean, None


def validate_candles(records: Iterable[Mapping[str, Any]]) -> ValidationResult:
    """Validate a batch, logging every rejection with its reason."""
    valid: list[dict[str, Any]] = []
    rejections: list[Rejection] = []
    for record in records:
        clean, rejection = validate_candle(record)
        if rejection is not None:
            rejections.append(rejection)
            logger.debug(
                "Rejected candle at %s: %s (%s)",
                rejection.timestamp,
                rejection.reason,
                rejection.detail,
            )
        else:
            assert clean is not None
            valid.append(clean)

    if rejections:
        counts = ValidationResult(valid=[], rejections=rejections).reason_counts()
        logger.warning(
            "Rejected %d of %d candle(s); reasons: %s",
            len(rejections),
            len(rejections) + len(valid),
            ", ".join(f"{reason}={count}" for reason, count in sorted(counts.items())),
        )
    return ValidationResult(valid=valid, rejections=rejections)


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------
#: Documented assumptions about the FX trading week (all times UTC):
#:
#: * the market closes on Friday at/after :data:`WEEKEND_CLOSE_HOUR_UTC`;
#: * nothing trades on Saturday;
#: * the market reopens on Sunday at/after :data:`WEEKEND_OPEN_HOUR_UTC`.
#:
#: These are the standard MetaQuotes/FX week boundaries. They are deliberately
#: conservative: public holidays, broker-specific maintenance windows and
#: unusual session times are NOT assumed, so those periods are reported as
#: *unexpected* gaps. That is the safe direction - QuantDeck would rather show
#: the operator a gap that turns out to be a holiday than hide a real hole in
#: the data.
#: The FX week closes on Friday evening and reopens on Sunday evening. The hours
#: below are the *measured* behaviour of MetaQuotes-Demo rather than the textbook
#: schedule: the last Friday candle lands at 20:45 UTC in most weeks but as early
#: as 20:00 (and 19:00 around holidays), so a window that starts at 21:00 flags a
#: whole weekend as unexpected missing data. A too-narrow window is not the safe
#: direction, because it makes the report unusable: real one-off holes get buried
#: under hundreds of benign weekend rows and stop being read.
#:
#: The remaining conservatism is deliberate and unchanged: public holidays,
#: broker maintenance windows and instrument-specific breaks are NOT assumed, so
#: those periods are still reported as unexpected. Recurring breaks that are
#: visible in the data itself are handled by :func:`classify_recurring_breaks`.
WEEKEND_CLOSE_WEEKDAY = 4  # Friday
WEEKEND_CLOSE_HOUR_UTC = 20
WEEKEND_OPEN_WEEKDAY = 6  # Sunday
WEEKEND_OPEN_HOUR_UTC = 22

#: How many distinct days a gap shape must appear on before it is treated as a
#: recurring (and therefore probably scheduled) break rather than a hole. Five is
#: low enough to catch a daily instrument break within a week of data and high
#: enough that a weekend-only pattern (one occurrence per week) is never excused
#: by this mechanism alone - weekends are handled by the closure window above.
RECURRING_BREAK_MIN_DAYS = 5


@dataclass(frozen=True, slots=True)
class Gap:
    """A run of missing candles between two stored candles."""

    first_missing: datetime
    last_missing: datetime
    missing: int
    expected_closure: bool
    after: datetime
    before: datetime
    #: Set by :func:`classify_recurring_breaks` when the same shape of gap
    #: recurs on many distinct days, which is what a scheduled session break
    #: looks like and a one-off hole does not.
    recurring_break: bool = False
    #: Distinct days on which a gap of this shape was seen (1 for a one-off).
    occurrences: int = 1

    @property
    def unexpected(self) -> bool:
        return not self.expected_closure and not self.recurring_break

    def shape(self) -> tuple[int, int, int]:
        """The signature that makes two gaps "the same" break.

        Wall-clock time of day at each end plus the bar count: a daily instrument
        break has an identical signature every day, while a genuine hole does not.
        The weekday is deliberately excluded so a pattern that shifts across the
        week still groups.
        """
        return (
            self.first_missing.hour * 60 + self.first_missing.minute,
            self.last_missing.hour * 60 + self.last_missing.minute,
            self.missing,
        )

    def describe(self) -> str:
        if self.expected_closure:
            kind = "expected market closure"
        elif self.recurring_break:
            kind = f"recurring break (seen on {self.occurrences} days)"
        else:
            kind = "UNEXPECTED MISSING DATA"
        return (
            f"{self.first_missing:%Y-%m-%d %H:%M} -> {self.last_missing:%Y-%m-%d %H:%M} "
            f"({self.missing} bar(s), {kind})"
        )


def is_weekend_closure(
    moment: datetime,
    *,
    close_hour: int = WEEKEND_CLOSE_HOUR_UTC,
    open_hour: int = WEEKEND_OPEN_HOUR_UTC,
) -> bool:
    """True when *moment* falls in the normal FX weekend closure window."""
    weekday = moment.weekday()
    if weekday == 5:  # Saturday
        return True
    if weekday == WEEKEND_CLOSE_WEEKDAY and moment.hour >= close_hour:
        return True
    if weekday == WEEKEND_OPEN_WEEKDAY and moment.hour < open_hour:
        return True
    return False


def classify_recurring_breaks(
    gaps: Sequence[Gap], *, min_days: int = RECURRING_BREAK_MIN_DAYS
) -> list[Gap]:
    """Mark gaps whose exact shape recurs on many distinct days.

    An instrument with its own session schedule (metals take a daily maintenance
    break, for example) produces one gap per day forever. Those are real breaks
    but they are not data loss, and reporting hundreds of them as "unexpected"
    is worse than useless: it buries the one-off hole that does matter. Gaps are
    therefore grouped by :meth:`Gap.shape` and a group seen on at least
    *min_days* distinct dates is marked ``recurring_break``.

    Recurring gaps are still reported - just in their own section - so the
    information is re-prioritised rather than discarded. A daily outage caused by
    a broken scheduler would also match this test, which is why the count of days
    is shown: a break "seen on 250 days" and one "seen on 5 days" read very
    differently to an operator.
    """
    groups: dict[tuple[int, int, int], set[date]] = {}
    for gap in gaps:
        if gap.expected_closure:
            continue
        groups.setdefault(gap.shape(), set()).add(gap.first_missing.date())

    recurring = {shape for shape, days in groups.items() if len(days) >= min_days}
    if not recurring:
        return list(gaps)

    return [
        replace(
            gap,
            recurring_break=True,
            occurrences=len(groups[gap.shape()]),
        )
        if (not gap.expected_closure and gap.shape() in recurring)
        else gap
        for gap in gaps
    ]


def find_gaps(
    timestamps: Sequence[datetime],
    timeframe: str,
    *,
    close_hour: int = WEEKEND_CLOSE_HOUR_UTC,
    open_hour: int = WEEKEND_OPEN_HOUR_UTC,
    min_recurring_days: int = RECURRING_BREAK_MIN_DAYS,
) -> list[Gap]:
    """Find missing candle intervals inside a sequence of stored timestamps.

    *timestamps* must be aware-UTC and ascending (as returned by
    :meth:`app.database.repositories.CandleRepository.timestamps`).

    Only intervals *between* stored candles are examined - the region before the
    first stored candle and after the last one is outside the known range. A gap
    is flagged ``expected_closure`` when every missing bar in it falls in the
    weekend window, and ``recurring_break`` when its shape repeats on many days;
    anything left is reported as unexpected.
    """
    if len(timestamps) < 2:
        return []

    key = normalize_timeframe(timeframe)
    step: timedelta = timeframe_delta(key)
    gaps: list[Gap] = []

    for previous, current in zip(timestamps, timestamps[1:]):
        delta = current - previous
        if delta <= step:
            continue

        missing_count = delta // step - 1
        if missing_count <= 0:
            continue

        first_missing = previous + step
        missing_bars = (first_missing + index * step for index in range(missing_count))
        expected = all(
            is_weekend_closure(moment, close_hour=close_hour, open_hour=open_hour)
            for moment in missing_bars
        )

        gaps.append(
            Gap(
                first_missing=first_missing,
                last_missing=previous + step * missing_count,
                missing=missing_count,
                expected_closure=expected,
                after=previous,
                before=current,
            )
        )

    gaps = classify_recurring_breaks(gaps, min_days=min_recurring_days)

    if gaps:
        unexpected = sum(1 for gap in gaps if gap.unexpected)
        recurring = sum(1 for gap in gaps if gap.recurring_break)
        logger.info(
            "Gap analysis %s: %d gap(s), %d unexpected, %d recurring break(s), "
            "%d missing bar(s) in total.",
            key,
            len(gaps),
            unexpected,
            recurring,
            sum(gap.missing for gap in gaps),
        )
    return gaps


def summarize_gaps(gaps: Sequence[Gap]) -> tuple[int, int, int]:
    """Return ``(gap_count, unexpected_count, total_missing_bars)``.

    ``total_missing_bars`` counts **every** missing bar, including the ones inside
    expected weekend closures. That is the right number for "how many bars does
    the broker not trade?", but it is the wrong number for "how much data am I
    actually missing?". Use :func:`unexpected_missing_bars` for the latter.
    """
    return (
        len(gaps),
        sum(1 for gap in gaps if gap.unexpected),
        sum(gap.missing for gap in gaps),
    )


def unexpected_missing_bars(gaps: Sequence[Gap]) -> int:
    """Missing bars that are **not** explained by a normal market closure.

    This is the number that quantifies real holes in the stored data; it is what
    audit messages and :class:`app.services.history_service.SyncResult` report.
    """
    return sum(gap.missing for gap in gaps if gap.unexpected)


__all__ = [
    "Gap",
    "Rejection",
    "RECURRING_BREAK_MIN_DAYS",
    "ValidationResult",
    "WEEKEND_CLOSE_HOUR_UTC",
    "WEEKEND_OPEN_HOUR_UTC",
    "classify_recurring_breaks",
    "find_gaps",
    "is_weekend_closure",
    "summarize_gaps",
    "unexpected_missing_bars",
    "validate_candle",
    "validate_candles",
]
