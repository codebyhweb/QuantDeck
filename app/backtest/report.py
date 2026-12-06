"""Rendering: the CLI summary, the trade list and the report file (requirements 56 to 59, 89).

Rendering is separated from computation on purpose. Every figure here comes from a
:class:`~app.backtest.models.BacktestRunResult`, so what is printed and what is
stored in the database cannot drift apart - a report that recomputed its own
numbers would eventually disagree with the trades it describes.

The report states what it is and what it is not (requirements 44, 87): these are
**historical** results under stated assumptions. A positive net PnL is not
evidence of future profitability, and the text says so rather than leaving a
reader to assume otherwise.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Mapping, Sequence

from app.backtest.metrics import (
    format_money,
    format_percentage,
    format_ratio,
)
from app.backtest.models import (
    BacktestRunResult,
    GroupPerformance,
    SimulatedTrade,
    TradeResult,
)

WIDTH = 74


def _rule(char: str = "-") -> str:
    return char * WIDTH


def _heading(title: str) -> list[str]:
    return ["", title, _rule("=")]


def format_duration(seconds: float | None) -> str:
    """A duration a person can read: 2h 15m, 45m, 30s."""
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    delta = timedelta(seconds=seconds)
    hours = int(delta.total_seconds() // 3600)
    minutes = int((delta.total_seconds() % 3600) // 60)
    return f"{hours}h {minutes:02d}m"


def _metric_line(label: str, value: Any, note: str = "") -> str:
    val_str = "n/a" if value is None else str(value)
    line = f"{label:<28}{val_str:>22}"
    return f"{line}   {note}".rstrip()


def render_summary(
    result: BacktestRunResult,
    *,
    groups: "Mapping[str, Sequence[GroupPerformance]]" | None = None,
    title: str = "QuantDeck Backtest",
) -> str:
    """The headline report (requirement 56, and the answer set of requirement 89)."""
    metrics = result.metrics
    lines: list[str] = []
    lines.append(_rule("="))
    lines.append(title)
    lines.append(_rule("="))
    lines.append(f"Run:        {result.run_uuid}")
    lines.append(f"Status:     {result.status}")
    lines.append(f"Strategy:   {result.strategy_name} {result.strategy_version}")
    lines.append(f"Symbol:     {result.symbol}    Timeframe: {result.timeframe}")
    lines.append(
        f"Period:     {result.start:%Y-%m-%d %H:%M} -> {result.end:%Y-%m-%d %H:%M} UTC"
    )
    lines.append(f"Config hash: {result.config_hash[:16]}")

    lines += _heading("DATA")
    for record in result.quality:
        lines.append(f"  {record.describe()}")
    lines.append(f"  {result.dataset.describe()}")
    lines.append(f"  Instrument: {result.instrument}")
    for note in result.notes:
        lines.append(f"  NOTE: {note}")

    lines += _heading("REPLAY")
    lines.append(f"  {result.statistics.describe()}")
    if result.statistics.first_decision is not None:
        lines.append(
            f"  First decision {result.statistics.first_decision:%Y-%m-%d %H:%M} UTC, "
            f"last {result.statistics.last_decision:%Y-%m-%d %H:%M} UTC"
        )
    lines.append(f"  Replay time: {format_duration(result.replay_seconds)}")

    lines += _heading("ASSETS")
    lines.append(_metric_line("Initial balance", f"{result.initial_balance:,.2f}"))
    lines.append(_metric_line("Final balance", f"{metrics.final_balance:,.2f}"))
    lines.append(_metric_line("Net profit", format_money(metrics.net_profit)))
    lines.append(
        _metric_line(
            "Return",
            format_money(metrics.return_percentage) + "%"
            if metrics.return_percentage is not None
            else "n/a",
        )
    )
    lines.append(_metric_line("Peak equity", f"{metrics.peak_equity:,.2f}"))
    lines.append(
        _metric_line(
            "Unrealised (still open)",
            format_money(metrics.unrealized_pnl),
            "not counted in the statistics below",
        )
    )

    lines += _heading("TRADES (closed only)")
    lines.append(_metric_line("Total trades", f"{metrics.total_trades}"))
    lines.append(_metric_line("Winning", f"{metrics.winning_trades}"))
    lines.append(_metric_line("Losing", f"{metrics.losing_trades}"))
    lines.append(_metric_line("Break-even", f"{metrics.break_even_trades}"))
    lines.append(
        _metric_line("Open at end (excluded)", f"{result.statistics.trades_open_at_end}")
    )
    lines.append(_metric_line("Skipped signals", f"{result.statistics.skipped_signals}"))

    lines += _heading("PERFORMANCE")
    lines.append(_metric_line("Win rate", format_percentage(metrics.win_rate)))
    lines.append(_metric_line("Gross profit", format_money(metrics.gross_profit)))
    lines.append(_metric_line("Gross loss", format_money(-metrics.gross_loss)))
    # Requirement 41: never print "inf".
    lines.append(
        _metric_line(
            "Profit factor",
            format_ratio(metrics.profit_factor),
            "undefined: no losing trades" if metrics.profit_factor_undefined else "",
        )
    )
    lines.append(_metric_line("Average win", format_money(metrics.average_win)))
    lines.append(_metric_line("Average loss", format_money(-metrics.average_loss) if metrics.average_loss is not None else "n/a"))
    lines.append(_metric_line("Expectancy (currency)", format_money(metrics.expectancy)))
    lines.append(_metric_line("Expectancy (R)", format_money(metrics.expectancy_r, digits=3)))

    lines += _heading("RISK")
    lines.append(
        _metric_line(
            "Maximum drawdown",
            format_money(-metrics.maximum_drawdown),
            f"{(metrics.maximum_drawdown_percentage or 0.0):.2f}% from peak",
        )
    )
    lines.append(_metric_line("Largest win", format_money(metrics.largest_win)))
    lines.append(_metric_line("Largest loss", format_money(metrics.largest_loss)))
    lines.append(_metric_line("Longest winning streak", f"{metrics.longest_winning_streak}"))
    # Requirement 46: the number that says whether it was survivable.
    lines.append(
        _metric_line(
            "Longest LOSING streak",
            f"{metrics.longest_losing_streak}",
            "consecutive losing trades",
        )
    )
    lines.append(_metric_line("Average R", format_money(metrics.average_r, digits=3)))
    lines.append(_metric_line("Median R", format_money(metrics.median_r, digits=3)))
    lines.append(
        _metric_line("Average duration", format_duration(metrics.average_duration_seconds))
    )

    lines += _heading("SIGNALS")
    lines.append(_metric_line("BUY signals", f"{result.statistics.buy_signals}"))
    lines.append(_metric_line("SELL signals", f"{result.statistics.sell_signals}"))
    # Requirement 53: WAIT is counted and never treated as a trade.
    lines.append(_metric_line("WAIT signals", f"{result.statistics.wait_signals}"))
    if result.wait_reasons:
        lines.append("  Why no trade (requirement 54):")
        for reason, count in sorted(
            result.wait_reasons.items(), key=lambda item: item[1], reverse=True
        ):
            lines.append(f"    {reason:<38} {count:>8}")
    if result.skipped:
        reasons: dict[str, int] = {}
        for item in result.skipped:
            reasons[item.reason] = reasons.get(item.reason, 0) + 1
        lines.append("  Skipped BUY/SELL signals:")
        for reason, count in sorted(reasons.items(), key=lambda item: item[1], reverse=True):
            lines.append(f"    {reason:<38} {count:>8}")

    for name, rows in (groups or {}).items():
        lines += _heading(name.upper())
        lines.append(_group_header())
        for row in rows:
            lines.append(_group_row(row))

    lines += _heading("ASSUMPTIONS (read these before believing anything above)")
    for note in result.disclosures:
        lines.append(f"  - {note}")

    lines += _heading("WHAT THIS IS NOT")
    lines.append("  These are HISTORICAL results under the assumptions listed above.")
    lines.append("  They are not a forecast, not a probability, and not a promise.")
    lines.append("  A strategy can look good over one period and lose over the next;")
    lines.append("  a positive total here is a question to investigate, not a finding.")
    lines.append("  Win rate alone says almost nothing: expectancy and profit factor")
    lines.append("  are the statistics to read, and both are reported above.")
    lines.append("")
    lines.append(
        "  Phase 3 measured the strategy as it is. No parameter was tuned, no period"
    )
    lines.append(
        "  was chosen to flatter it, and no losing trade was removed. See README"
    )
    lines.append("  section 31 for what a next step would have to do to be believed.")
    return "\n".join(lines)


def _group_header() -> str:
    return (
        f"  {'LABEL':<14}{'N':>5}{'W':>5}{'L':>5}{'BE':>4}"
        f"{'NET PNL':>12}{'WIN%':>9}{'PF':>8}{'EXP':>10}{'EXP R':>9}"
    )


def _group_row(row: GroupPerformance) -> str:
    return (
        f"  {row.label:<14}{row.trades:>5}{row.wins:>5}{row.losses:>5}{row.break_even:>4}"
        f"{format_money(row.net_pnl, digits=2):>12}"
        f"{(format_percentage(row.win_rate) if row.win_rate is not None else 'n/a'):>9}"
        f"{format_ratio(row.profit_factor):>8}"
        f"{format_money(row.expectancy):>10}"
        f"{format_money(row.expectancy_r, digits=2):>9}"
    )


def render_groups(title: str, rows: Sequence[GroupPerformance]) -> str:
    """A standalone breakdown table, for a report file section."""
    lines = _heading(title.upper())
    if not rows:
        lines.append("  (no closed trades)")
        return "\n".join(lines)
    lines.append(_group_header())
    for row in rows:
        lines.append(_group_row(row))
    return "\n".join(lines)


def render_trades(result: BacktestRunResult, *, limit: int | None = None) -> str:
    """The trade list (requirement 59), newest last so it reads chronologically."""
    lines = _heading(f"TRADES ({len(result.trades)} row(s))")
    if not result.trades:
        lines.append("  (no trades were simulated)")
        return "\n".join(lines)

    lines.append(
        f"  {'ENTRY (UTC)':<17}{'SYM':<8}{'DIR':<6}{'ENTRY':>11}{'SL':>11}{'TP':>11}"
        f"{'EXIT':>11}{'RESULT':<11}{'R':>7}{'NET':>9}{'BARS':>5}"
    )
    rows = result.trades[-limit:] if limit else result.trades
    for trade in rows:
        lines.append(_trade_row(trade))
    lines.append("")
    lines.append(
        "  R = net PnL / initial risk. RESULT OPEN_AT_END means the position was"
    )
    lines.append(
        "  still open when the period ended: it is not counted as a win or a loss."
    )
    return "\n".join(lines)


def _trade_row(trade: SimulatedTrade) -> str:
    exit_price = "-" if trade.exit_price is None else f"{trade.exit_price:.5f}"
    flag = "*" if trade.gapped else " "
    return (
        f"  {trade.entry_timestamp:%Y-%m-%d %H:%M}{flag}"
        f"{trade.symbol:<8}{trade.direction:<6}"
        f"{trade.entry_price:>11.5f}{trade.stop_loss:>11.5f}{trade.take_profit:>11.5f}"
        f"{exit_price:>11}{trade.result.value:<11}"
        f"{trade.r_multiple:>7.2f}{trade.net_pnl:>9.2f}{trade.bars_held:>5}"
    )


def render_report_file(
    result: BacktestRunResult,
    *,
    groups: "Mapping[str, Sequence[GroupPerformance]]" | None = None,
) -> str:
    """A complete, self-contained report (requirements 57, 58).

    Includes the trade list and the equity-curve summary in text form, so the
    numbers remain available without any charting dependency (requirement 58).
    """
    sections = [render_summary(result, groups=groups), render_trades(result)]
    sections.append(_render_equity(result))
    sections.append(_render_skipped(result))
    return "\n\n".join(sections) + "\n"


def _render_equity(result: BacktestRunResult) -> str:
    """Text equity curve: the endpoints plus the worst point.

    A png would need a dependency the project does not have, and requirement 58
    asks that the numbers survive without one, so the curve is summarised in the
    form that answers the question the curve exists to answer.
    """
    lines = _heading(f"EQUITY CURVE ({len(result.equity)} point(s))")
    if not result.equity:
        lines.append("  (no points were recorded)")
        return "\n".join(lines)

    first, last = result.equity[0], result.equity[-1]
    trough = max(result.equity, key=lambda point: point.drawdown)
    peak = max(result.equity, key=lambda point: point.equity)

    lines.append(f"  {'WHEN':<22}{'BALANCE':>14}{'EQUITY':>14}{'OPEN PNL':>12}{'DRAWDOWN':>12}")
    for label, point in (
        ("start", first),
        ("first peak", peak),
        ("deepest drawdown", trough),
        ("end", last),
    ):
        lines.append(
            f"  {label + ' ' + point.timestamp.strftime('%Y-%m-%d %H:%M'):<22}"
            f"{point.balance:>14.2f}{point.equity:>14.2f}"
            f"{point.open_pnl:>12.2f}{point.drawdown:>12.2f}"
        )
    lines.append("")
    lines.append(
        f"  Maximum drawdown {result.metrics.maximum_drawdown:.2f} "
        f"({result.metrics.maximum_drawdown_percentage:.2f}% of peak equity)."
    )
    return "\n".join(lines)


def _render_skipped(result: BacktestRunResult) -> str:
    lines = _heading(f"SKIPPED SIGNALS ({len(result.skipped)} row(s))")
    if not result.skipped:
        lines.append("  Every BUY/SELL signal was taken.")
        return "\n".join(lines)

    for item in result.skipped:
        lines.append(
            f"  {item.signal_timestamp:%Y-%m-%d %H:%M}  {item.direction:<5} "
            f"score {item.signal_score:>3}  {item.reason}"
        )
    lines.append("")
    lines.append(
        "  A signal is skipped when a position is already open, because the baseline"
    )
    lines.append(
        "  allows one position per symbol (MAX_OPEN_TRADES=1). Those signals are"
    )
    lines.append("  recorded rather than silently dropped.")
    return "\n".join(lines)


__all__ = [
    "WIDTH",
    "format_duration",
    "render_groups",
    "render_report_file",
    "render_summary",
    "render_trades",
]
