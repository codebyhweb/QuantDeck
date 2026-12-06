"""Performance statistics and breakdowns (requirements 40 to 53).

Two rules govern this module.

**Nothing is estimated.** Every number is derived from recorded trades, so a
report can be re-derived from the database and must come out identical.

**A metric that cannot be computed is ``None``, never a convenient number.**
A profit factor with no losing trades is undefined, not infinite: returning
``inf`` would compare as better than every real strategy in any ranking code that
consumed it. Requirement 41 asks for exactly this treatment.

Win rate is reported because requirement 40 asks for it, and the report prints
requirement 44's warning next to it: a 40% win rate with 2R winners is a good
strategy and an 80% win rate with 0.3R winners is a bad one. The statistics that
matter are expectancy and profit factor.
"""

from __future__ import annotations

from datetime import datetime
from statistics import median
from typing import Iterable, Sequence

from app.backtest.models import (
    GroupPerformance,
    PerformanceReport,
    SimulatedTrade,
    TradeResult,
)

#: Sessions are classified by the UTC hour the trade was *entered*, using fixed
#: non-overlapping windows. Real sessions overlap (London and New York share the
#: 13:00-16:00 UTC window), so this is an approximation for grouping - stated
#: here and in the report - not a claim about market behaviour.
SESSION_ASIAN = "Asian"
SESSION_LONDON = "London"
SESSION_NEW_YORK = "New York"
SESSION_OFF_HOURS = "Off-hours"

_SESSION_BOUNDS: tuple[tuple[int, int, str], ...] = (
    (0, 7, SESSION_ASIAN),
    (7, 13, SESSION_LONDON),
    (13, 21, SESSION_NEW_YORK),
    (21, 24, SESSION_OFF_HOURS),
)

#: Score bands for requirement 52. Fixed by the specification; the point is to
#: see whether the Phase-2 score carries information, not to fit the bands to the
#: data.
SCORE_BANDS: tuple[tuple[int, int], ...] = ((60, 69), (70, 79), (80, 89), (90, 100))


def session_of(moment: datetime) -> str:
    """Which session an entry at *moment* belongs to (requirement 51)."""
    hour = moment.hour
    for lower, upper, label in _SESSION_BOUNDS:
        if lower <= hour < upper:
            return label
    return SESSION_OFF_HOURS


def closed_trades(trades: Iterable[SimulatedTrade]) -> list[SimulatedTrade]:
    """Trades that reached an outcome. Open-at-end positions are excluded.

    Requirement 68: an unrealised position must not be counted as a completed win
    or loss, and every statistic in this module is built on this list.
    """
    return [
        trade
        for trade in trades
        if trade.result in (TradeResult.WIN, TradeResult.LOSS, TradeResult.BREAKEVEN)
    ]


def _longest_streak(trades: Sequence[SimulatedTrade], wanted: TradeResult) -> int:
    """Longest run of consecutive *wanted* results, in entry order.

    A break-even trade ends a streak of either kind: a run of wins separated by a
    scratch is not one continuous run, and treating it as one would flatter the
    strategy in exactly the statistic requirement 46 exists to expose.
    """
    best = current = 0
    for trade in trades:
        if trade.result == wanted:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def compute_metrics(
    trades: Sequence[SimulatedTrade],
    *,
    initial_balance: float,
    final_equity: float,
    peak_equity: float,
    maximum_drawdown: float,
    maximum_drawdown_percentage: float,
    unrealized_pnl: float = 0.0,
    total_commission: float = 0.0,
    total_swap: float = 0.0,
) -> PerformanceReport:
    """Build the full metric set from recorded trades and a measured curve."""
    settled = closed_trades(trades)
    total = len(settled)
    wins = [trade for trade in settled if trade.result == TradeResult.WIN]
    losses = [trade for trade in settled if trade.result == TradeResult.LOSS]
    break_even = [trade for trade in settled if trade.result == TradeResult.BREAKEVEN]

    gross_profit = sum(trade.net_pnl for trade in wins)
    # Stored as a positive magnitude: requirement 41's formula divides by the
    # absolute value, and a signed value invites sign errors at every call site.
    gross_loss = abs(sum(trade.net_pnl for trade in losses))
    net_profit = sum(trade.net_pnl for trade in settled)

    win_rate = (len(wins) / total) if total else None
    loss_rate = (len(losses) / total) if total else None
    average_win = (gross_profit / len(wins)) if wins else None
    average_loss = (gross_loss / len(losses)) if losses else None

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
        profit_factor_undefined = False
    else:
        # No losing trades. Undefined, and said so, rather than inf.
        profit_factor = None
        profit_factor_undefined = len(wins) > 0

    # Requirement 42's model, using the recorded trades. With no break-even
    # trades this is identical to net_profit / total.
    if total and average_win is not None and average_loss is not None:
        expectancy = (len(wins) / total) * average_win - (len(losses) / total) * average_loss
    elif total:
        expectancy = net_profit / total
    else:
        expectancy = None

    r_values = [trade.r_multiple for trade in settled]
    durations = [trade.duration_seconds for trade in settled]

    return PerformanceReport(
        total_trades=total,
        winning_trades=len(wins),
        losing_trades=len(losses),
        break_even_trades=len(break_even),
        win_rate=win_rate,
        loss_rate=loss_rate,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        net_profit=net_profit,
        profit_factor=profit_factor,
        profit_factor_undefined=profit_factor_undefined,
        average_win=average_win,
        average_loss=average_loss,
        expectancy=expectancy,
        expectancy_r=(sum(r_values) / len(r_values)) if r_values else None,
        maximum_drawdown=maximum_drawdown,
        maximum_drawdown_percentage=maximum_drawdown_percentage,
        largest_win=max((trade.net_pnl for trade in wins), default=None),
        largest_loss=min((trade.net_pnl for trade in losses), default=None),
        average_r=(sum(r_values) / len(r_values)) if r_values else None,
        median_r=median(r_values) if r_values else None,
        average_duration_seconds=(sum(durations) / len(durations)) if durations else None,
        longest_winning_streak=_longest_streak(settled, TradeResult.WIN),
        longest_losing_streak=_longest_streak(settled, TradeResult.LOSS),
        initial_balance=initial_balance,
        final_balance=initial_balance + net_profit,
        return_percentage=(
            (net_profit / initial_balance * 100.0) if initial_balance else None
        ),
        peak_equity=peak_equity,
        unrealized_pnl=unrealized_pnl,
        total_commission=total_commission,
        total_swap=total_swap,
    )


# ---------------------------------------------------------------------------
# Breakdowns
# ---------------------------------------------------------------------------
def group_performance(
    trades: Sequence[SimulatedTrade], key: "callable[[SimulatedTrade], str]"
) -> list[GroupPerformance]:
    """Aggregate closed trades by an arbitrary label function."""
    buckets: dict[str, list[SimulatedTrade]] = {}
    for trade in closed_trades(trades):
        buckets.setdefault(key(trade), []).append(trade)
    return [_summarise(label, rows) for label, rows in sorted(buckets.items())]


def _summarise(label: str, rows: Sequence[SimulatedTrade]) -> GroupPerformance:
    wins = [row for row in rows if row.result == TradeResult.WIN]
    losses = [row for row in rows if row.result == TradeResult.LOSS]
    break_even = [row for row in rows if row.result == TradeResult.BREAKEVEN]
    gross_profit = sum(row.net_pnl for row in wins)
    gross_loss = abs(sum(row.net_pnl for row in losses))
    net = sum(row.net_pnl for row in rows)
    total = len(rows)
    average_win = (gross_profit / len(wins)) if wins else None
    average_loss = (gross_loss / len(losses)) if losses else None
    if total and average_win is not None and average_loss is not None:
        expectancy = (len(wins) / total) * average_win - (len(losses) / total) * average_loss
    else:
        expectancy = (net / total) if total else None
    r_values = [row.r_multiple for row in rows]
    return GroupPerformance(
        label=label,
        trades=total,
        wins=len(wins),
        losses=len(losses),
        break_even=len(break_even),
        net_pnl=net,
        win_rate=(len(wins) / total) if total else None,
        profit_factor=(gross_profit / gross_loss) if gross_loss > 0 else None,
        expectancy=expectancy,
        expectancy_r=(sum(r_values) / len(r_values)) if r_values else None,
    )


def by_month(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 47. Losing months are reported like any other."""
    return group_performance(trades, lambda trade: trade.entry_timestamp.strftime("%Y-%m"))


def by_year(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 48."""
    return group_performance(trades, lambda trade: trade.entry_timestamp.strftime("%Y"))


def by_direction(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 49: BUY against SELL, to expose directional bias."""
    return group_performance(trades, lambda trade: trade.direction)


def by_symbol(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 50: so one instrument cannot hide the others' losses."""
    return group_performance(trades, lambda trade: trade.symbol)


def by_session(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 51. Analytics only - no threshold is tuned from this."""
    return group_performance(trades, lambda trade: session_of(trade.entry_timestamp))


def by_score_band(trades: Sequence[SimulatedTrade]) -> list[GroupPerformance]:
    """Requirement 52: does the Phase-2 score carry information?

    Trades below the lowest band cannot occur - the threshold prevents them - but
    the band is still defined so an out-of-range score is visible rather than
    dropped.
    """
    def label(trade: SimulatedTrade) -> str:
        for lower, upper in SCORE_BANDS:
            if lower <= trade.signal_score <= upper:
                return f"{lower}-{upper}"
        return "outside bands"

    return group_performance(trades, label)


def format_money(value: float | None, *, digits: int = 2) -> str:
    """Money with an explicit sign, so a loss is never mistaken for a profit."""
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}"


def format_ratio(value: float | None, *, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_percentage(value: float | None, *, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


__all__ = [
    "SCORE_BANDS",
    "SESSION_ASIAN",
    "SESSION_LONDON",
    "SESSION_NEW_YORK",
    "SESSION_OFF_HOURS",
    "by_direction",
    "by_month",
    "by_score_band",
    "by_session",
    "by_symbol",
    "by_year",
    "closed_trades",
    "compute_metrics",
    "format_money",
    "format_percentage",
    "format_ratio",
    "group_performance",
    "session_of",
]
