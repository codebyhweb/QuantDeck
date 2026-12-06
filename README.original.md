# QuantDeck — Production Ready Local MT5 Quantitative Signal System (Phases 1–6)

**Real MetaTrader 5 market data, deterministic technical engine, tick-accurate backtesting, walk-forward statistical learning, live signal monitoring, and local graphical trading dashboard.**

QuantDeck is a private, local quantitative trading-research and decision-support system.

* **Phase 1** is the foundation: connect to a real, locally installed MetaTrader 5 terminal, download **real** broker market data, validate it, and store it in a local SQLite database.
* **Phase 2** is the deterministic analysis engine: real indicators, trend, momentum, volatility, market structure, support/resistance and multi-timeframe context, feeding a rule-based strategy that produces `BUY` / `SELL` / `WAIT` decisions with entry, stop, target and a full explanation.
* **Phase 3** is the simulation and backtesting engine: strict chronological replay without look-ahead bias, tick-level bar replay, spread and slippage modelling, realistic SL/TP resolution, and institutional risk metrics.
* **Phase 4** is the statistical learning & governance layer: point-in-time immutable feature snapshots, pure NumPy logistic probability calibration, walk-forward cross-validation, Wilson score confidence intervals, and rollback governance.
* **Phase 5** is the production integration & monitoring layer: single-instance process locking (`ProcessLock`), live market monitoring loop, closed-candle boundary synchronization, automated signal journaling & outcome tracking, broker-constrained monetary risk & position sizing calculator (`RiskAssessment`), system preflight auditing (`PreflightService`), and terminal diagnostics.
* **Phase 6** is the visual user experience and desktop dashboard layer: a native institutional desktop terminal (`python main.py dashboard`) built with Tkinter/ttk in an institutional dark navy (`#070D1E`) and emerald green (`#10B981`) theme, plus an optional standalone browser-based Streamlit dashboard (`streamlit run ui/dashboard.py`). Features 10 operational views, asynchronous task dispatching, client-side risk sizing, and strict zero-order execution safeguards.

> [!IMPORTANT]
> **QuantDeck never executes live trades.** There is NO order placement, modification, or closing anywhere in the codebase. All live MT5 order-execution APIs (`order_send`, `order_close`, `order_modify`, `OrderSend`) are completely absent and forbidden by architectural design. QuantDeck is strictly an informational decision-support and analysis tool; all execution decisions remain 100% manual.

---

## Table of contents

1. [What Phase 1 is](#1-what-phase-1-is)
2. [Requirements](#2-requirements)
3. [MetaTrader 5 installation](#3-metatrader-5-installation)
4. [Python installation](#4-python-installation)
5. [Virtual environment setup](#5-virtual-environment-setup)
6. [Dependency installation](#6-dependency-installation)
7. [`.env` setup](#7-env-setup)
8. [MT5 terminal configuration](#8-mt5-terminal-configuration)
9. [How to run](#9-how-to-run)
10. [Database structure](#10-database-structure)
11. [Design decisions](#11-design-decisions)
12. [Testing](#12-testing)
13. [Troubleshooting](#13-troubleshooting)
14. [Security](#14-security)
15. [Project layout](#15-project-layout)
16. [Known limitations](#16-known-limitations)
17. [Phase 2: overview and scope](#17-phase-2-overview-and-scope)
18. [Phase 2: pipeline and architecture](#18-phase-2-pipeline-and-architecture)
19. [Phase 2: indicators](#19-phase-2-indicators)
20. [Phase 2: the Trend Pullback V1 strategy](#20-phase-2-the-trend-pullback-v1-strategy)
21. [Phase 2: signal scoring](#21-phase-2-signal-scoring)
22. [Phase 2: entry, stop loss and take profit](#22-phase-2-entry-stop-loss-and-take-profit)
23. [Phase 2: multi-timeframe logic and look-ahead protection](#23-phase-2-multi-timeframe-logic-and-look-ahead-protection)
24. [Phase 2: CLI, configuration and the signal journal](#24-phase-2-cli-configuration-and-the-signal-journal)
25. [Phase 2: limitations](#25-phase-2-limitations)
26. [Phase 5: Production Readiness & Live Signal Monitoring](#26-phase-5-production-readiness--live-signal-monitoring)
27. [Phase 5: Single-Instance Process Lock](#27-phase-5-single-instance-process-lock)
28. [Phase 5: System Preflight Auditing](#28-phase-5-system-preflight-auditing)
29. [Phase 5: Closed-Candle Boundary Synchronization](#29-phase-5-closed-candle-boundary-synchronization)
30. [Phase 5: Risk & Manual Decision Support Calculator](#30-phase-5-risk--manual-decision-support-calculator)
31. [Phase 5: Operational Commands & CLI Reference](#31-phase-5-operational-commands--cli-reference)

---

## 1. What Phase 1 is

Phase 1 delivers a reliable, real market-data pipeline:

| Capability | Command |
|---|---|
| Verify the MT5 terminal and local database are usable | `python main.py health` |
| Discover broker symbols and validate the configured ones | `python main.py symbols` |
| Read the broker's current tick for one symbol | `python main.py tick EURUSD` |
| Download and store historical candles | `python main.py sync-history` |
| Re-download everything (still duplicate-safe) | `python main.py sync-history --full` |
| Inspect the newest stored candles | `python main.py candles EURUSD M15 --limit 20` |
| Detect missing candles vs. normal market closures | `python main.py gaps EURUSD M15` |
| Summarise what is stored locally | `python main.py db-status` |
| Verify real MT5 connectivity end to end | `python scripts/test_mt5_connection.py` |

Guarantees:

* **Real data only.** Prices, volumes and spreads come from MT5. QuantDeck never
  generates, simulates, interpolates, fills or clamps a market value.
* **Idempotent.** Running any command twice cannot duplicate or corrupt data.
* **UTC everywhere.** Storage, logs and in-memory timestamps are UTC.
* **Local only.** No cloud database, no external market-data API, no telemetry.

---

## 2. Requirements

| Item | Requirement |
|---|---|
| Operating system | Windows (the MetaTrader5 Python API is Windows-only) |
| MetaTrader 5 terminal | Installed and logged in to a broker account |
| Python | 3.11 or newer — see the note below on which version Windows will let load MT5 |
| Disk | A few MB for code, plus the SQLite file (grows with history depth) |
| Network | Required by the MT5 terminal, not by QuantDeck |

No VPS, no paid hosting and no cloud account is needed.

---

## 3. MetaTrader 5 installation

1. Install the **MetaTrader 5** terminal from your broker, or the generic build
   from <https://www.metatrader5.com/en/download>.
2. Launch it and log in to an account (a demo account is fine).
3. Leave the terminal running. QuantDeck connects to an already-running terminal;
   it does not need to be the foreground window.

QuantDeck only *reads* data, so it never places orders and does not depend on the
terminal's "Algo Trading" setting. (That setting matters only if a later phase
were to execute trades, which Phase 1 explicitly does not do.)
The default install location is usually:

```
C:\Program Files\MetaTrader 5\terminal64.exe
```

You do **not** have to configure that path: leaving `MT5_PATH` empty makes the
`MetaTrader5` package locate a registered terminal automatically. Set it only if
auto-discovery picks the wrong terminal (common when several are installed).

---

## 4. Python installation

Any Python 3.11 or newer works *in principle*, but on Windows which one you must
use is decided by a system policy, not by QuantDeck. `MetaTrader5` ships a compiled
native extension built separately for **every Python release**, and Windows
code-integrity policies (Smart App Control, WDAC, AppLocker) judge each of those
files on its own reputation. A brand-new release's wheel can therefore be blocked
while the previous release's wheel is already trusted, which surfaces as:

```text
ImportError: DLL load failed while importing _core:
An Application Control policy has blocked this file
```

**Python 3.13 is verified working on this machine; 3.14.6 was blocked on the same
machine, with no Windows changes.** Do not fight this by disabling a security
feature - install a release whose wheel Windows already accepts, and let the next
section check it for you.

Install from <https://www.python.org/downloads/> (or
`winget install --id Python.Python.3.13 --scope user --silent`) and tick **"Add
python.exe to PATH"**.

See what is installed:

```powershell
py -0p
```

The `*` marks the default version. Warning: a bare `python` often resolves to the
**newest** release, which is the one whose MT5 wheel is most likely to be blocked,
so `python -m venv .venv` can silently produce an environment in which MT5 cannot
load.

---

## 5. Virtual environment setup

From the project root, one command creates the environment, picks a Python that
can actually load MetaTrader5, and installs the dependencies:

```powershell
cd D:\Antigravity\QuantDeck
powershell -ExecutionPolicy Bypass -File scripts\create_venv.ps1
```

It tries each installed Python and keeps the first one where `import MetaTrader5`
succeeds. Recent releases are tried first and the **newest installed release last**,
because MetaTrader5 builds a separate `_core.<abi>.pyd` for every Python release in
one batch, and the newest release's build is the one least likely to have earned the
reputation Windows requires. Trying the older releases first therefore usually
succeeds without Windows needing to refuse anything.

Nothing in Windows is modified. Use `-Force` to replace an existing environment or
`-PythonVersion 3.13` to pin a specific one.

Equivalently, by hand:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import MetaTrader5; print('MT5 loads')"
```

> **Do not run a bare `python -m venv .venv`.** On a machine with several Python
> versions installed, `python` resolves to whichever one the *last installer*
> registered, which is often the newest release — the one whose MetaTrader5 build
> Windows is least likely to trust. The result is an environment where everything
> installs cleanly and `import MetaTrader5` fails, which looks like a QuantDeck bug
> and is not one. Check what a bare `python` would pick with `py -0p`, and always
> name the version explicitly (`py -3.13 -m venv .venv`) or use the script above.
>
> The same trap applies to the **Shell** integration and to any new terminal: if
> QuantDeck reports `MT5 Connection: FAILED` with an import error, run
> `.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"` first. If it
> does not print a path inside `.venv`, the wrong interpreter is running and no
> amount of reinstalling will help.

If PowerShell blocks the activation script, allow it for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Every command below then uses the virtual environment's Python.

---

## 6. Dependency installation

If you used `scripts\create_venv.ps1`, this is already done. Otherwise:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Installed packages (see `requirements.txt`):

| Package | Why |
|---|---|
| `MetaTrader5` | Official MT5 Python API — the only source of market data |
| `pandas` | Normalising MT5 rate arrays into a tidy, UTC-indexed frame |
| `python-dotenv` | Reading `.env` |
| `pytest` | Tests |
| `numpy` | Tests only (builds MT5-shaped arrays); arrives with pandas anyway |

No web framework, no message queue, no Docker, no external database.

---

## 7. `.env` setup

Copy the example file and edit the copy:

```powershell
Copy-Item .env.example .env
```

`.env` is **gitignored** and must never be committed.

| Key | Default | Meaning |
|---|---|---|
| `APP_NAME` | `QuantDeck` | Display name |
| `MT5_PATH` | *(empty)* | Path to `terminal64.exe`. Empty = auto-discover |
| `MT5_LOGIN` | *(empty)* | Account number (optional) |
| `MT5_PASSWORD` | *(empty)* | Password (optional) |
| `MT5_SERVER` | *(empty)* | Broker server name (optional) |
| `MT5_TIMEOUT_MS` | `60000` | How long `initialize()` waits for the terminal |
| `DATABASE_PATH` | `data/quantdeck.db` | SQLite file |
| `LOG_PATH` | `logs/quantdeck.log` | Log file |
| `DEFAULT_TIMEFRAME` | `M15` | Default timeframe for single-timeframe commands |
| `SYNC_TIMEFRAMES` | `M15,H1,H4` | Timeframes fetched by `sync-history` |
| `HISTORY_DAYS` | `365` | Days requested when a symbol/timeframe has no stored data |
| `SYMBOLS` | `EURUSD,GBPUSD,USDJPY,XAUUSD` | Instruments to track |
| `MT5_MAX_BARS_PER_REQUEST` | `50000` | Largest chunk per MT5 request |
| `LOG_LEVEL` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL` |

Notes:

* **Credentials are optional.** An already logged-in terminal needs none. If you
  set *any* of `MT5_LOGIN`/`MT5_PASSWORD`/`MT5_SERVER`, you must set all three —
  setting only some is a configuration error rather than a silent half-login.
* **`SYMBOLS` is the one required setting.** Which instruments get recorded must
  be an explicit choice, never a guess.
* Paths may be relative (resolved against the project root) or absolute.
* Supported timeframes: `M1 M5 M15 M30 H1 H4 D1`.

---

## 8. MT5 terminal configuration

### Already-logged-in terminal (simplest)

Leave `MT5_PATH`, `MT5_LOGIN`, `MT5_PASSWORD` and `MT5_SERVER` empty. QuantDeck
attaches to the running terminal and uses whatever account it is logged into.

### Explicit credentials

Fill in all three credential fields, plus `MT5_PATH` if several terminals are
installed:

```ini
MT5_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
MT5_LOGIN=12345678
MT5_PASSWORD=your-password
MT5_SERVER=YourBroker-Demo
```

`MT5_SERVER` must match the server name shown in the terminal's login dialog
exactly (for example `MetaQuotes-Demo`).

### Symbols in Market Watch

A symbol must exist at the broker to be usable. If it exists but is hidden from
Market Watch, QuantDeck calls `mt5.symbol_select(symbol, True)` and checks the
result. You do not need to click anything.

---

## 9. How to run

```powershell
python main.py health
python main.py symbols
python main.py sync-history
```

### `health`

```text
QuantDeck Health Check
=====================
Checked At:          2026-10-08 09:15:02 UTC
MT5 Connection:      OK
Terminal:            MetaTrader 5
Broker:              MetaQuotes Software Corp.
Server:              MetaQuotes-Demo
Account:             113801072 (DEMO, USD, 1:100)
Trade Mode:          DEMO
...
Database:            OK
Database Path:       D:\Antigravity\QuantDeck\data\quantdeck.db
Schema Version:      1
Integrity Check:     ok
...
Status:              HEALTHY
```

Exit code is `0` when healthy, non-zero otherwise. Every value is read from the
live terminal or SQLite — nothing is fabricated.

### `symbols`

Validates the `SYMBOLS` from `.env` against the broker and stores their metadata:

```text
Configured symbols
------------------
SYMBOL         DESCRIPTION                          DIGITS        POINT
EURUSD         Euro vs US Dollar                         5      0.00001
XAUUSD         Gold vs US Dollar                         2         0.01

Validated: 4/4 configured symbol(s).
```

If a symbol is missing, QuantDeck reports it and lists close matches. It **never**
silently substitutes a different symbol — for example it will tell you the broker
calls it `EURUSDm` rather than quietly switching to it.

Other options: `--all`, `--group "*USD*"`, `--search gold`, `--limit 100`.

### `sync-history`

For every configured symbol × timeframe:

1. validate the symbol against the broker;
2. work out the window (incremental by default, full with `--full`);
3. download real candles in chunks;
4. validate every candle;
5. store it, skipping duplicates and unchanged rows;
6. analyse the range for gaps;
7. record the run in `data_sync_runs`.

Before it starts, `sync-history` logs the download plan (jobs, resolution, and
worst-case bar count) and warns when the plan exceeds `HEAVY_PLAN_BARS`. A year
of `M1` across four symbols is over two million bars, and a broker demo server
usually keeps far less than that — the plan line tells you the size of the job
before it runs rather than after.

A failure for one symbol/timeframe is logged, recorded, and **does not stop** the
other combinations.

```powershell
python main.py sync-history                          # incremental
python main.py sync-history --full                   # re-request the whole window
python main.py sync-history --symbols EURUSD,XAUUSD  # override for one run
python main.py sync-history --timeframes M15,H1      # override for one run
```

Run it as often as you like. An incremental run re-fetches the last **5 bars**
as well as the new ones, for two measured reasons:

- the final candle MT5 returns is usually still forming, so re-fetching it is
  what turns a provisional closing price into the real one;
- **a broker can revise the tail of its own history.** This is not hypothetical.
  An XAUUSD M15 close the broker later changed sat wrong in the database while
  `sync-history` reported success, and two bars the broker had were missing,
  because a strictly forward window never re-reads anything older than the newest
  stored bar. Only `--full` repaired them.

The overlap makes the tail self-healing. It is deliberately small — re-verifying
five bars costs almost nothing, re-requesting a year does not — so a **hole or a
revision deeper in the history still needs `--full`**. Run `python main.py gaps
SYMBOL TIMEFRAME` to see whether any remain; that command is the tool for
answering the question, and `--full` is the tool for fixing it.

### `tick`

```powershell
python main.py tick EURUSD
python main.py tick XAUUSD --store      # also persist the snapshot
```

Prints the broker's current time, bid, ask, calculated spread (price and points),
last, volume and flags. Use the broker's exact symbol name.

### `candles` / `gaps` / `db-status`

```powershell
python main.py candles EURUSD M15 --limit 20
python main.py gaps EURUSD M15          # hidden gaps only
python main.py gaps EURUSD M15 --all    # include normal weekend closures
python main.py db-status
```

`gaps` sorts every missing run into three classes, because the useful question is
"is any of this real?" and a wall of noise destroys that:

| Class | Meaning |
|---|---|
| expected market closure | every missing bar falls in the weekend window |
| recurring break | the same gap shape appears on **5 or more distinct days** |
| **UNEXPECTED MISSING DATA** | everything else — the only class worth investigating |

Recurring breaks still appear in full, just in their own section with the number
of days they were seen on. This exists because of a real failure: **XAUUSD takes a
daily session break at 20:00–21:45 UTC**, so the history contains one gap per day
forever. All of them were being reported as unexpected — about 250 rows a year —
and a genuine two-bar hole went unnoticed in the middle of them. After the change
XAUUSD reports 23 unexpected gaps, all readily recognisable holidays (1 Jan,
MLK, Presidents' Day, Memorial Day, 3–5 Jul, Thanksgiving, Christmas). The
weekend window was also widened to the broker's **measured** schedule (the last
Friday candle is 20:45 UTC in most weeks, and 20:00 around holidays), so the
false "unexpected weekend" rows are gone too.

`db-status` ends with a **candle freshness** section: for each configured symbol
it shows the bar the engine would actually trade from, when that bar closed, when
the last usable sync finished, and whether the pair is `final`, `STALE`, or
`unconfirmed`. The entry bar is the newest bar that has *closed* — a bar still
forming is not used and is not a fault. See requirement 11 in section 20.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Unexpected error (details in `logs/quantdeck.log`) |
| `2` | Configuration problem |
| `3` | MT5 problem (not installed, not running, not logged in, bad symbol) |
| `4` | Database problem |

---

## 10. Database structure

SQLite, created automatically at `DATABASE_PATH`. Schema version `1`.

### `market_symbols`

Broker symbol metadata, refreshed by `symbols` and `health`.

`id`, `symbol` (unique), `description`, `base_currency`, `quote_currency`,
`currency_base`, `currency_profit`, `digits`, `point`, `trade_tick_size`,
`trade_tick_value`, `volume_min`, `volume_max`, `volume_step`, `is_visible`,
`is_selected`, `last_updated_at`

`base_currency`/`quote_currency` are derived from the symbol name (the leading
run of letters, six or more characters, split 3+3 — so `EURUSDm` → `EUR`/`USD`).
They are labels for reporting only and never influence which symbol is requested.

### `candles`

`id`, `symbol`, `timeframe`, `timestamp`, `open`, `high`, `low`, `close`,
`tick_volume`, `spread`, `real_volume`, `created_at`

* `id` is `INTEGER PRIMARY KEY`.
* `UNIQUE (symbol, timeframe, timestamp)` — the duplicate guard, and the index
  that also serves every read pattern (`symbol`+`timeframe`+`timestamp` order).
* `CHECK` constraints refuse impossible candles (non-positive prices, `high < low`,
  `high` below `open`/`close`, `low` above them) as a defence-in-depth backstop
  behind the Python validator.
* All timestamps are UTC text (`YYYY-MM-DD HH:MM:SS`), which sorts and compares
  correctly in SQL.

Raw MT5 values are preserved exactly; only types are pinned for storage.

### `market_ticks`

Tick **snapshots**, not a tick stream.

`id`, `symbol`, `timestamp`, `bid`, `ask`, `last`, `volume`, `time_msc`, `flags`,
`volume_real`, `received_at`, `UNIQUE (symbol, time_msc)`

**Documented decision.** Phase 1 only needs to prove real-time data can be
retrieved, so `market_ticks` stores snapshots de-duplicated by `time_msc` instead
of an unbounded tick stream. Re-fetching an unchanged tick updates in place rather
than inserting a duplicate, and `tick --store` prunes to the newest
`--keep` (default 100) rows per symbol. A high-frequency tick database is out of
scope for Phase 1.

### `data_sync_runs`

Audit trail so later phases can judge whether data is trustworthy.

`id`, `symbol`, `timeframe`, `requested_from`, `requested_to`, `rows_received`,
`rows_inserted`, `rows_updated`, `status`, `error_message`, `started_at`,
`completed_at`

`status` is one of `running`, `success`, `partial`, `empty`, `failed`.

* `partial` means the sync completed but some retrieved candles were **not**
  stored (rejected by validation, or refused by a database constraint). It exists
  so a later phase can find every such run with a single query instead of having
  to parse free text out of `error_message`.
* A `failed` run still records the rows that were already committed before the
  failure, so the audit row always matches what is actually in `candles`.
* `rows_inserted` / `rows_updated` are read from SQLite's own change counter, not
  from the number of rows QuantDeck tried to write.

### `schema_info`

Key/value metadata including `schema_version`.

---

## 11. Design decisions

**Incremental sync starts *at* the newest stored candle.** MT5's most recent bar
is usually still forming. Starting the next download exactly at that timestamp
(not after it) means the provisional bar gets overwritten with its final values.
Older bars are protected because a candle whose values are byte-identical to what
is stored is left completely untouched.

### Closed vs. currently-forming candles (read this before Phase 2)

`mt5.copy_rates_*` returns the bar that is *currently forming* as the last element
of the array, with its values so far. Consequences:

* The newest stored candle for a symbol/timeframe **may be provisional** — it can
  still change until its period ends.
* QuantDeck never pretends otherwise: the next `sync-history` re-fetches that bar
  (the window starts *at* the newest stored timestamp) and updates it, which is
  exactly what turns a provisional close into the final one.
* Phase 1 stores candles as retrieved and does **not** add a closed/forming flag —
  the Phase 1 schema is fixed by the specification. A consumer therefore cannot
  tell from the row alone whether the last bar has closed.

**Rule for Phase 2 and later:** treat the newest stored candle as possibly
unclosed. Either ignore it, or decide closed-ness yourself from
`timestamp + timeframe_duration <= now(UTC)`, before using it for a signal. Never
assume the last row in `candles` is a finished bar.

> The MT5 behaviour above follows the documented API contract for
> `copy_rates_range` / `copy_rates_from_pos`. It could not be confirmed
> empirically on this machine because the MetaTrader5 native extension is blocked
> by a Windows code-integrity policy (see Troubleshooting). The design around it
> is covered by tests; the live confirmation remains to be done.

**`sync-history` failures are isolated.** A bad symbol records a `failed` sync run
and the loop continues. Silently aborting the whole sync would hide incomplete
data.

**Real candles are never repaired.** Requirement: correctness over speed. A candle
failing validation is rejected, counted, logged with its reason, and recorded on
the sync run. Nothing is filled, interpolated or clamped.

**Bounded memory.** A year of `M1` is roughly 525,000 bars per symbol. The
downloaded frame is converted, validated and stored in slices of 10,000 bars, so
peak memory stays flat regardless of how much history a broker returns, and each
slice commits separately — a long sync makes visible progress instead of one
giant transaction at the end. Slice size is `STORE_SLICE` in
`app/services/history_service.py`.

**Chunked downloads.** A long range at `M1` can exceed the terminal's `maxbars`
limit, so ranges are split into windows of at most
`MT5_MAX_BARS_PER_REQUEST` bars. Overlapping boundary bars are collapsed before
counting, and the unique constraint is the final backstop.

**Write counts come from SQLite, not from the parameter list.**
`INSERT OR IGNORE` skips rows the database refuses, so `total_changes` deltas are
used to report what was *actually* written. Rows refused by a constraint are
surfaced as `discarded` and logged as a validation bug rather than being hidden.

**Gap detection distinguishes closure from corruption.** See below.

**Gap detection assumptions (requirement 19).** Every missing bar inside a gap is
checked against the weekend window, and the gap is then sorted into one of three
classes. All times UTC:

* the market closes Friday at/after **20:00 UTC**;
* nothing trades on **Saturday**;
* the market reopens Sunday at/after **22:00 UTC**.

Those hours are the **measured** schedule of MetaQuotes-Demo, not the textbook
one. The textbook window (Friday 21:00) classified the whole weekend as unexpected
in the weeks where the last Friday candle is 20:00 or 20:15, and a report full of
benign rows is a report nobody reads — which is exactly how a real two-bar hole
stayed invisible.

A gap whose shape (start time of day, end time of day, bar count) recurs on **5 or
more distinct days** is reported as a *recurring break* rather than as unexpected
missing data, because that is what a scheduled instrument session looks like and a
one-off hole does not. Five is chosen so a daily break is caught within a week of
data while a **weekly** pattern never qualifies on its own — weekends have to be
explained by the closure window above, not excused by repetition. Recurring breaks
are still printed in full, with the number of days they appeared on.

The remaining conservatism is unchanged and deliberate: public holidays,
broker-specific maintenance windows and unusual session times are **not** assumed,
so those periods are still reported as *unexpected* — QuantDeck would rather show
you a gap that turns out to be a holiday than hide a real hole. Only intervals
*between* stored candles are examined; the region before the first and after the
last stored candle is outside the known range.

**UTC everywhere (requirement 31).** Database timestamps, log timestamps and
in-memory datetimes are UTC; naïve datetimes are rejected during validation rather
than guessed at.

**MT5 gives broker server time, not UTC.** This was measured against a live
terminal, not assumed: every epoch MT5 returns (`symbol_info_tick`,
`copy_rates_from_pos`, `copy_rates_range`) is the *terminal's* wall clock, which
for FX brokers is broker server time (MetaQuotes-Demo runs at GMT+3). QuantDeck
therefore:

1. measures the terminal's lead over UTC from the newest `M1` bar
   (`MarketDataService.detect_server_utc_offset`), snapped to a whole 30 minutes;
2. subtracts that lead from every candle and tick, so what reaches SQLite is true
   UTC (before this fix, a year of history was stored three hours out);
3. shifts the **request** window by the same lead before calling MT5, because
   `copy_rates_range` reads its date arguments as a server wall clock too;
4. records the applied offset in `schema_info`, so the timestamps stay auditable.

`MT5_SERVER_UTC_OFFSET` overrides the measurement, in minutes (`180` for GMT+3,
`-300` for GMT-5). Set it explicitly if you sync while the market is closed: bar
times alone cannot distinguish "the broker clock is ahead" from "the market has
been closed for that long", and QuantDeck refuses to guess rather than mis-stamp
every candle.

**Date arguments must stay timezone-aware.** Measured behaviour: MT5 uses an
*aware* datetime verbatim as a server wall clock, but runs a naïve one through the
OS timezone first. Stripping the tzinfo silently shifts the requested window by
the machine's own UTC offset, so `_mt5_argument()` deliberately keeps it aware.

**Known limitation — DST.** The server clock moves by an hour at DST transitions.
QuantDeck measures the offset of the *current* period, so bars on the other side of
a transition can be up to one hour out. Serving exact historical UTC would require
modelling the broker's own timezone rules, which Phase 1 does not guess at.

**Logging (requirement 23).** Both console and `logs/quantdeck.log`, with UTC
timestamps. The console gets one readable line per event while the log file keeps
full tracebacks (requirement 24). A redaction filter scrubs any configured secret
from every record as a second line of defence on top of never logging
credentials. The log file rotates at 5 MB and keeps 3 backups
(`LOG_MAX_BYTES` / `LOG_BACKUP_COUNT` in `app/logging_config.py`), so a
long-running install cannot fill the disk.

---

## 12. Testing

```powershell
pytest
```

The suite is designed so it **never fails because MT5 is unavailable**: the live
tests skip themselves automatically.

| File | Covers |
|---|---|
| `tests/test_config.py` | Valid/missing/malformed configuration, `.env` handling, secret hygiene |
| `tests/test_database.py` | Schema creation, insertion, duplicate prevention, updates, latest-candle queries, validation backstops, sync-run recording, transactions |
| `tests/test_data_validation.py` | Every candle validation rule, UTC normalisation, gap detection and closure classification |
| `tests/test_market_data.py` | Rate normalisation, UTC conversion, de-duplication, chunking, graceful degradation |
| `tests/test_history_service.py` | Incremental vs. full windows, storage, rejection recording, sync-run audit, failure isolation |
| `tests/test_cli.py` | Exit codes and output for every command, including failure paths |
| `tests/test_symbols.py` | Symbol resolution, advisory suggestions that never raise, no silent substitution |
| `tests/test_resources.py` | MT5 and SQLite lifecycle: cleanup on exception, rollback, idempotent close |
| `tests/test_live_mt5.py` | **Live** — real terminal, real tick, real candles (auto-skipped) |

Run the live tests explicitly:

```powershell
pytest -m live_mt5 -v
```

Standalone connectivity check, with a per-step PASS/FAIL report:

```powershell
python scripts/test_mt5_connection.py
```

---

## 13. Troubleshooting

### `MT5 Connection: FAILED` — terminal unavailable

* Is the terminal installed? Check `C:\Program Files\MetaTrader 5\terminal64.exe`.
* Is it running? Start it and log in.
* Several terminals installed? Set `MT5_PATH` to the exact executable.
* Check `logs/quantdeck.log`; the real MT5 error code and message are recorded there.

### `DLL load failed while importing _core: An Application Control policy has blocked this file`

The `MetaTrader5` package is installed but its native extension cannot load
because a Windows code-integrity policy is blocking it — typically **Smart App
Control** (Windows 11) or a WDAC/AppLocker rule. This is a machine policy, not a
QuantDeck bug.

Check the state:

```powershell
Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy" |
    Select-Object VerifiedAndReputablePolicyState
```

`1` means Smart App Control is enforcing.

**Preferred remedy: use a Python whose wheel Windows already trusts.** Smart App
Control allows unsigned binaries that have accumulated reputation and blocks ones
it has never seen. `MetaTrader5` ships a separate wheel per CPython version, and
the brand-new `cp314` build has no reputation while the `cp313`/`cp312` builds do.
Switching interpreter fixes this with **no Windows change at all** — verified on
this exact machine, where `cp314` was blocked and `cp313` loaded:

```powershell
winget install --id Python.Python.3.13 --scope user --silent
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import MetaTrader5; print('MT5 loads')"
```

Check before installing anything: download the wheel for another Python version and
let the Windows loader try to map it. A policy block reports "Application Control
policy has blocked this file"; any other error (typically a missing `python313.dll`)
means the policy **allowed** the file.

Other options (both are your decision):

* Turn off Smart App Control under **Windows Security → App & browser control →
  Smart App Control**. This is a **one-way** setting: re-enabling it requires
  reinstalling Windows.
* Run QuantDeck on a machine where the policy permits the extension.

QuantDeck detects this case specifically and says so in the error message.

### `Windows Security: Part of this app has been blocked` notification

> Some features of Python may not work because we can't confirm who published
> `_core.cp314-win_amd64.pyd` that the app tried to load.

This is the notification for the block described above. Smart App Control shows it
when a process actually *attempts* to load the untrusted native extension, and the
`cp314` part of the filename is the ABI tag: it is the build for **Python 3.14**,
so a 3.14 process tried to import MetaTrader5.

What to check:

```powershell
# Which build does this environment have? cp313 = 3.13, cp314 = 3.14
Get-ChildItem .\.venv\Lib\site-packages\MetaTrader5\_core*.pyd | Select-Object Name

# Is MetaTrader5 installed for any interpreter, and where?
py -3.14 -c "import importlib.util as u; s=u.find_spec('MetaTrader5'); print(s.origin if s else 'NOT INSTALLED')"
```

A correct QuantDeck environment contains **`_core.cp313-win_amd64.pyd`** and reports
`NOT INSTALLED` for 3.14. In that state the notification cannot recur, because
nothing on the machine has a 3.14 build of MetaTrader5 to load.

If `find_spec` does report a path under 3.14, remove that copy - it can never work,
and every attempt produces this notification:

```powershell
py -3.14 -m pip uninstall MetaTrader5
```

Note that a *blocked load is still a load*: this notification is raised by the
policy refusing the file, so it is expected whenever an unsupported Python is
probed, and it is harmless to everything else on the machine.

### `MT5 Connection: FAILED` — not logged in

The terminal is running but has no active account. Log in through the terminal, or
supply `MT5_LOGIN`, `MT5_PASSWORD` and `MT5_SERVER` together.

### Invalid credentials

`mt5.initialize()` fails with authorisation error `-6`. Check the password, and
that `MT5_SERVER` matches the terminal's server name exactly.

### Symbol unavailable

`Symbol 'XYZ' does not exist at this broker`. Run `python main.py symbols --all`
or `--search` and use the broker's exact name. Suffixed names such as `EURUSDm`,
`EURUSD.a`, `XAUUSDm` or `GOLD` are common and must be put into `SYMBOLS`
verbatim.

### Symbol hidden

A symbol that exists but is not in Market Watch is selected automatically via
`mt5.symbol_select(symbol, True)`. If that call fails, the real MT5 error is
reported — usually the symbol has been removed by the broker or is unavailable
for the account.

### Insufficient history

MT5 returns fewer bars than requested, or none. This is normal: free demo servers
often keep limited depth (sometimes only a few weeks for `M1`). QuantDeck logs
`MT5 returned no candles for ... The broker may not keep history that far back.`
and records an `empty` sync run. Reduce `HISTORY_DAYS`, or use a broker with more
history. QuantDeck never invents the missing bars.

### Connection failure / no data

* Confirm the terminal shows live prices (not "No connection").
* Re-run `python main.py health`.
* Market closed? Forex is closed from roughly Friday 20:00–22:00 UTC until Sunday
  21:00–22:00 UTC (MetaQuotes-Demo's measured schedule; see the gap-detection
  assumptions in section 11). Weekends are not data corruption.
* Check `logs/quantdeck.log` for the MT5 error code and message.

### Unexpected gaps reported

`python main.py gaps <SYMBOL> <TIMEFRAME> --all` shows every gap, in three
groups: expected weekend closures, recurring session breaks, and unexpected
missing data. Only the last group needs investigating.

The report is designed to be *short*. If it is not, the assumption is wrong
rather than the data: widen the weekend window, or check whether the instrument
has a session schedule QuantDeck does not know about. The recurring-break rule
catches a daily instrument break automatically once five days of data exist.

A typical remaining list is public holidays (the report does not assume any),
broker maintenance windows, and genuine holes. When it says the history diverges
from the broker, `python main.py sync-history --symbols <SYMBOL> --full` re-reads
and repairs the stored window.

### `signal` says a bar "may be partial"

That is requirement 11 working, not an error. A sync captured the bank while it
was still forming and no later sync has read it since it closed, so its
high/low/close may be incomplete. Fix it by refreshing:

```powershell
python main.py sync-history          # then re-run the signal
python main.py signal EURUSD M15 --sync   # or refresh as part of the analysis
```

The `Candle freshness` section of `python main.py db-status` shows the state of
every configured symbol before you hit this, and `python main.py watch --sync`
keeps a monitoring loop's bars fresh automatically.

### Database problems

* `Database: FAILED` — check the log for the SQLite error.
* The database is a single file; back it up by copying `data/quantdeck.db` while
  the app is not running.
* To rebuild from scratch, delete `data/quantdeck.db` (and any `-wal`/`-shm`
  sidecars) and run `python scripts/init_database.py`, then `sync-history`.

---

## 14. Security

* `.env` is gitignored and must never be committed.
* No credentials are hardcoded anywhere.
* Passwords are never printed and never written to logs; a redaction filter
  scrubs configured secrets from every log record as a second defence.
* Credentials go only to `mt5.initialize()`.
* No telemetry, no analytics, no external market-data service, no cloud storage.
* The SQLite database stays on your machine.
* **No order-placement code exists.** `order_send`, `order_modify`, `order_close`
  and `positions_close` are used nowhere in the codebase, in either phase.

If you paste credentials into a chat, ticket or commit, rotate them.

---

## 15. Project layout

```text
quantdeck/
├── app/
│   ├── config.py            # .env loading + validation
│   ├── errors.py            # exception hierarchy (and CLI exit codes)
│   ├── logging_config.py    # UTC console + file logging, secret redaction
│   ├── timeframes.py        # canonical timeframe names/durations
│   ├── timeutils.py         # UTC-only time helpers
│   ├── mt5/
│   │   ├── connection.py    # terminal lifecycle, terminal/account info, errors
│   │   ├── symbols.py       # discovery, validation, selection, suggestions
│   │   └── market_data.py   # real candles, real ticks, normalisation, chunking
│   ├── analysis/            # Phase 2 - pure, infrastructure-free analysis
│   │   ├── indicators.py    # EMA, RSI, MACD, ATR, ADX, volume ratio
│   │   ├── candles.py       # closed-candle policy + look-ahead guards
│   │   ├── trend.py         # EMA-stack trend classification
│   │   ├── momentum.py      # RSI/MACD/ADX states and RSI extremes
│   │   ├── volatility.py    # ATR/price regime
│   │   ├── structure.py     # swings, HH/HL/LH/LL, break of structure
│   │   ├── levels.py        # nearest support/resistance
│   │   └── context.py       # multi-timeframe context assembly
│   ├── signals/             # Phase 2 - the engine itself
│   │   ├── settings.py      # periods, thresholds, score weights (from .env)
│   │   ├── models.py        # Check, ScoreComponent, RiskPlan, SignalDecision
│   │   ├── scoring.py       # the documented 0-100 scoring model
│   │   ├── risk.py          # reference entry, stop, target, R:R, level room
│   │   ├── strategy.py      # Trend Pullback V1
│   │   └── explanation.py   # explanation text + immutable context snapshot
│   ├── database/
│   │   ├── connection.py    # SQLite wrapper with explicit transactions
│   │   ├── schema.py        # DDL, schema version (v2 adds `signals`)
│   │   └── repositories.py  # every SQL statement
│   └── services/
│       ├── history_service.py   # sync orchestration
│       ├── health_service.py    # health reporting
│       ├── signal_service.py    # Phase 2 load -> analyse -> decide -> store
│       └── validation.py        # candle validation + gap classification
├── scripts/
│   ├── create_venv.ps1          # build a .venv on a Python whose MT5 wheel loads
│   ├── init_database.py         # create the schema
│   └── test_mt5_connection.py   # live MT5 PASS/FAIL verification
├── tests/                   # pytest suite
├── data/                    # SQLite database (gitignored)
├── logs/                    # quantdeck.log (gitignored)
├── main.py                  # CLI entry point
├── pytest.ini
├── requirements.txt
├── .env.example
└── .gitignore
```

Extension points: the analysis and strategy layers are pure functions over candle
frames, so a future backtest can drive them bar by bar without touching MT5 or
SQLite at all, and `signals.context_json` already holds everything the decision saw.

---

## 16. Known limitations

* **Windows only**, because the official `MetaTrader5` package is.
* **Which Python version works depends on Windows' code-integrity policy.** A
  brand-new CPython's `MetaTrader5` wheel may have no reputation yet and be
  blocked. `3.13.15` is verified working here; `3.14.6` was blocked. See
  Troubleshooting for the 30-second check.
* **Historical timestamps can be one hour out across a DST transition**, because
  the broker's server clock moves and QuantDeck measures the offset of the current
  period. Exact historical UTC needs the broker's own timezone rules, which Phase
  1 does not guess at. `MT5_SERVER_UTC_OFFSET` pins the value if you need it.
* **Non-FX instruments show many "unexpected" gaps.** Gold and indices have daily
  trading breaks that do not match the FX week model, so `gaps` reports those hours
  as unexpected. That is the detector telling the truth — those hours really have
  no bars — not corruption.
* **`M1` depth is capped by the terminal**, not by `HISTORY_DAYS`. With
  `Max bars in chart = 100000`, a 365-day `M1` request returned ~100,000 bars
  (~3 months). `M5` and `M15` returned the full year.
* **One writer.** SQLite in WAL mode, single-process. Fine for a personal system;
  not designed for concurrent writers.
* **No scheduler.** `sync-history` is run manually. Repeated runs are safe and
  incremental, so a Windows Scheduled Task wrapping it is a reasonable next step.
* **Tick history is not stored.** Only snapshots (see `market_ticks` above).
* **No holiday calendar.** Public holidays and broker-specific closures are
  reported as unexpected gaps by design.
* **`M1` over a long window is expensive.** `HISTORY_DAYS=365` with `M1` means
  ~525,000 bars per symbol, so the SQLite file and the first sync's runtime grow
  accordingly (12 symbol×timeframe jobs for the default 4 symbols × 3
  timeframes). Memory stays flat, but consider narrowing `SYMBOLS`,
  `SYNC_TIMEFRAMES` or `HISTORY_DAYS` if you do not need that resolution.
* **Broker history depth limits what you get.** Many demo servers keep only a few
  weeks of `M1`. Requesting 365 days is not an error — QuantDeck records an `empty`
  sync run and logs a warning for the windows the broker has no data for. It
  never invents the missing bars.
* **No broker-side validation of spread/volume semantics.** `spread` is stored in
  MT5 points and `real_volume` is `0` for many FX symbols; both are stored raw.

---

# Part 2 — Phase 2: the signal engine

## 17. Phase 2: overview and scope

Phase 2 consumes the candles Phase 1 stored and produces **structured, explainable
decisions**. Given the same market data it always produces the same answer, and
every decision is accompanied by the exact values that produced it.

```text
MT5  ->  Phase 1 data layer  ->  candles (SQLite)
                                     |
                         indicators + market analysis
                                     |
                            multi-timeframe context
                                     |
                              Trend Pullback V1
                                     |
                          deterministic 0-100 score
                                     |
                         entry / stop / target / R:R gates
                                     |
                       BUY | SELL | WAIT  +  explanation
                                     |
                               signals journal
```

**In scope:** indicators, trend, momentum, volatility, market structure, break of
structure, support/resistance, multi-timeframe alignment, one deterministic
strategy, a documented scoring model, ATR-based risk levels, an optional spread
filter, an immutable signal journal, and a CLI.

**Deliberately out of scope, and absent from the code:**

* automated trading — no `order_send`, `order_modify`, `order_close`, no trade
  requests of any kind;
* machine learning of any sort — no neural networks, gradient boosting,
  reinforcement learning or LLM calls;
* backtesting and outcome tracking (Phase 3);
* any web, mobile or service surface — no FastAPI, Flask, React, PHP, cloud APIs
  or message queues. It is a local CLI over a local SQLite file.

`BUY` and `SELL` mean "the configured conditions are met and the score reached the
threshold". `WAIT` is a first-class result, not an error: the engine would rather
say nothing than force a trade, and `WAIT` is explained as carefully as an entry.

---

## 18. Phase 2: pipeline and architecture

````text
app/analysis/   pure functions over candle frames. No clock, no database, no MT5.
app/signals/    settings, models, scoring, risk, strategy, explanation.
app/services/   orchestration and persistence.
````

The layering is one-directional and enforced by imports: nothing in
`app/analysis` or `app/signals` imports SQLite or MetaTrader 5, so a strategy can
be evaluated in a test from a hand-built context with no infrastructure at all —
which is how the BUY and SELL paths are asserted exactly rather than probed.

One command runs the whole pipeline (`app/services/signal_service.py`):

1. load the newest closed candles for the entry timeframe and every context
   timeframe;
2. compute the indicators;
3. build the multi-timeframe context, with higher timeframes truncated to what had
   closed by the signal moment;
4. classify trend, momentum, volatility, structure and levels per timeframe;
5. run Trend Pullback V1 for the long side and the short side;
6. score each direction and build its risk plan;
7. decide `BUY` / `SELL` / `WAIT`;
8. persist the signal with its full snapshot (duplicate-safe);
9. render the explanation.

**Determinism.** `now` is always passed in; nothing reads the wall clock except to
stamp `generated_at`. The stored snapshot deliberately excludes wall-clock values
so that two runs over identical candles produce a byte-identical snapshot — which
is what makes the reproducibility test meaningful rather than decorative.

---

## 19. Phase 2: indicators

Implemented in `app/analysis/indicators.py`, all from the candle data Phase 1
stored. Nothing is hardcoded and nothing is fetched from a third party.

| Indicator | Default | Notes |
|---|---|---|
| EMA | 20 / 50 / 200 | recursive form (`adjust=False`), so bar *n* depends only on bars ≤ *n* |
| RSI | 14 | Wilder smoothing |
| MACD | 12 / 26 / 9 | histogram = MACD − signal |
| ATR | 14 | Wilder smoothing of true range |
| ADX | 14 | with `+DI` / `−DI`, Wilder smoothing throughout |
| Volume | — | `tick_volume`, `real_volume`, and a volume ratio vs. a rolling mean |

**Missing is not zero.** When an indicator cannot be computed — too little
history, a division by zero, a gap — the value stays `NaN` internally and becomes
`None` in the snapshot the strategy sees. `RSI = 0` means "maximally oversold";
`RSI = NaN` means "unknown", and conflating them would let the engine trade on
data it does not have.

**Warm-up is honest.** `EMA(200)` from a 40-bar series is `None`, not the
recursive seed. The alternative silently produces a number that looks plausible
and means something else.

**Boundary cases are defined, not left to chance.** A series with no losses gives
`RSI = 100` (the usual convention); a perfectly flat series gives `RSI = 50`,
because returning 100 would claim maximum bullish momentum from a series that
never moved. A zero ATR — a perfectly flat market — yields `DI = 0` and `ADX = 0`
("no trend") rather than infinity.

**Volume is not exchange volume.** For FX, `tick_volume` counts price updates, not
traded contracts. It is reported as a *relative activity* measure and is never
presented as traded size.

---

## 20. Phase 2: the Trend Pullback V1 strategy

Trade with the higher-timeframe trend, entering after a pullback toward the entry
timeframe's fast average. Nothing about the idea is novel; what matters is that
every condition is explicit, testable and reproducible.

### Hard requirements — either direction

These **veto** a direction. All of them must hold.

| # | Requirement | Why it vetoes |
|---|---|---|
| 1 | All timeframes have enough closed history | an EMA200 from 40 bars is not an EMA200 |
| 2 | H4 trend agrees with the direction | trading against the highest timeframe is the worst setup the engine can produce |
| 3 | H1 trend agrees with the direction | confirms the H4 direction is current, not stale |
| 4 | M15 close on the correct side of EMA50 | the trend on the timeframe being acted on |
| 5 | Momentum not *severely* opposed | RSI **and** MACD histogram both against the entry is catching a falling knife |
| 6 | Market structure not opposed | structure breaking the other way invalidates the pullback premise |
| 7 | ATR available | an ATR-scaled stop cannot be placed without it |
| 8 | Planned R:R ≥ `MIN_RISK_REWARD` | requirement 28 |
| 9 | Room to the nearest opposing level ≥ `MIN_LEVEL_ROOM_R` | a 2R target 0.2R below support is a plan to hold through support |
| 10 | Spread ≤ `MAX_SPREAD_POINTS` (when configured) | untradable fills |
| 11 | The entry bar is known to be complete | see below — a partial bar is not a closed bar |

Because a long requires H4 to be bullish and a short requires it to be bearish,
**at most one direction can ever pass**. The choice is therefore unambiguous
rather than a preference.

### Requirement 11: the entry bar must be complete, not merely past its close time

"Closed candle" is a statement about the **clock**, and the clock alone cannot see
this problem. A sync that runs at 11:37 stores the M15 bar that opened at 11:30,
but that bar does not close until 11:45, so what gets written is a snapshot of a
bar that was still forming — a real open, but a **partial** high, low and close.
By the time a signal is requested the bar *has* closed, so `closed_candles`
accepts it and the engine silently analyses incomplete prices.

The stored row cannot reveal this on its own: a later sync refreshes the values but
does not change `created_at`. The **sync audit trail** can, because a sync that
finished at or after the bar's close time must have fetched the finished bar:

```
OK M15 bar 2026-10-08 11:45 was fetched after it closed (2026-10-08 12:02 >= 2026-10-08 12:00)
```

When the most recent usable sync of the entry timeframe completed **before** the
entry bar closed, the decision is `WAIT` with the reason stated, and the fix is
simply to re-sync:

```
python main.py sync-history          # then re-run the signal
python main.py scan --sync           # or let the scan refresh first
python main.py watch --sync          # or let the monitor refresh each pass
```

Consequences worth knowing:

- **Historical analysis is unaffected.** Any sync that completed after a historical
  bar's close proves that bar complete, so the most recent sync covers every earlier
  bar. Replaying a past candle still works.
- **A `running` or `empty` sync is not coverage.** An unfinished run has no
  completion time, and a run that returned zero candles cannot have refreshed
  anything. Only `success` and `partial` runs count.
- **No sync records at all is treated as *unknown*, not as bad.** The engine warns
  (`the entry bar's completeness could not be confirmed`) and continues, because
  refusing to analyse every database without an audit trail would be worse than
  saying so.

This is a data-integrity guard on the **input**. It is not a look-ahead guard: no
future information is used either way — see section 23.

### Conflict handling

`H4 bullish / H1 bearish / M15 bullish` fails the long side's H1 requirement and
the short side's H4 requirement. Neither direction qualifies, so the answer is
`WAIT` with both failures named. The engine prefers **no trade** over a weak one by
construction, not by a special case.

### Scoring

Passing the hard requirements does not produce a signal on its own: the score must
also reach `MIN_SIGNAL_SCORE`. A setup can satisfy every requirement and still be
refused for being unremarkable — see section 21.

---

## 21. Phase 2: signal scoring

A documented, deterministic 0-100 score. `Score: 81/100` means "81 of the 100
available points for this rule set were earned". **It is not a probability.**

| Component | Weight | What it grades |
|---|---|---|
| `h4_alignment` | 15 | fully stacked H4 trend = 1.0; merely aligned = 0.6; opposed = 0.0 |
| `h1_alignment` | 15 | the same one level down |
| `m15_trend` | 15 | the entry timeframe's own EMA stack |
| `pullback` | 10 | how well price retraced toward EMA20 (see below) |
| `momentum` | 15 | RSI in band, MACD histogram agreeing, ADX above threshold — one third each |
| `structure` | 10 | swing structure plus break of structure |
| `levels` | 10 | chart space to the nearest opposing level, in ATR |
| `volatility` | 5 | ATR/price regime: normal 1.0, quiet 0.5, elevated 0.25 |
| `risk_reward` | 5 | whether this plan's own target fits before the level, in R |

Reasoning for the weights is in `ScoreWeights`' docstring, not here, so the
explanation cannot drift from the code. In short: the three trend-alignment
components and momentum are joint-largest because they are what the strategy is
actually about; structure and levels are lower because they partly restate the
same price series; volatility and R:R quality are smallest because they are
tradability filters rather than directional ones.

`levels` and `risk_reward` both read the distance to the nearest opposing level —
deliberately. A level immediately overhead fails for two distinct reasons, so it is
penalised twice, which is intended.

**The pullback ladder is calibrated, not guessed.** Measuring
`(close − EMA20) / ATR` over ~12,000 in-uptrend M15 bars of real EURUSD, GBPUSD,
USDJPY and XAUUSD data gives a median of **+0.5 ATR**, a mean absolute distance of
**1.0 ATR**, a 75th percentile of +1.3 and a 95th percentile of +2.5. A bar whose
low actually reaches EMA20 and closes back above it occurs on **~16%** of uptrend
bars — so that, not mere proximity, is the genuine pullback. The rungs follow those
numbers directly:

| Condition | Fraction |
|---|---|
| wick into EMA20, closing back on the trend side | 1.00 |
| within 0.5 ATR (the median) | 0.85 |
| within 1.0 ATR (the mean absolute distance) | 0.65 |
| within 2.0 ATR (≈95th percentile) | 0.30 |
| beyond that | 0.00 — entering is chasing |
| closed beyond EMA20 but still on the trend side of EMA50 | 0.50 |
| closed through EMA50 | 0.00 — the trend structure is broken |

**Thresholds are configuration.** `MIN_SIGNAL_SCORE` defaults to 75 but is not
presented as optimal; Phase 3 is what would test it. Weights, periods and every
threshold above are configurable and listed in section 24.

**Conflicting conditions collapse the score.** Scoring a long against a bearish
market produces a low number rather than something respectable by averaging, which
is asserted by a test.

---

## 22. Phase 2: entry, stop loss and take profit

* **Reference entry** — the close of the signal candle, stored and labelled as
  *Signal Reference Entry*. Nothing claims you will be filled there; no slippage,
  commission or swap is modelled in Phase 2.
* **Stop loss** — `entry ∓ ATR × ATR_STOP_MULTIPLIER` (default 1.5). ATR is used so
  the same multiplier means the same thing on EURUSD and on gold.
* **Take profit** — `entry ± risk × MIN_RISK_REWARD` (default 2.0, i.e. 2R).

**Why the level check is separate.** Because the target *is* `risk × minimum R:R`, a
"does the plan meet minimum R:R" test would always pass and be worthless. What
makes a plan tradable is whether there is that much room before the market's own
structure. So the engine reports `room_r` — the distance to the nearest opposing
confirmed swing level, in R multiples — and treats too little room as a veto.
Live example from real EURUSD data:

```text
reference entry: 1.11780
stop loss:       1.11879 (1.50 ATR risk = 0.00099)
take profit:     1.11583 (1:2.00 reward:risk)
room to level:   0.18R before the nearest opposing level
-> WAIT: 0.18R before the nearest support (minimum 1.00R)
```

The score was 78/100, above the 75 threshold, and the engine still refused —
because a 2R target sat 0.18R above support. That is requirement 28 working.

**Prices are internally consistent.** Levels are rounded to 10 decimal places (far
finer than any broker's precision) purely to remove floating-point noise, and the
stored R:R is computed from the stored prices, so recomputing R:R from a signal's
own row reproduces its R:R.

---

## 23. Phase 2: multi-timeframe logic and look-ahead protection

For every M15 signal the engine analyses **H4** (highest), **H1** (intermediate)
and **M15** (entry). All three are configurable.

### Closed candles only

A candle is usable only once its own period has ended. The M15 bar stamped 10:15
covers 10:15 → 10:30; at 10:20 it is still forming and its high/low/close will
change. Using it is repainting: the same instant would produce a different signal a
minute later. So the engine always acts on the most recent **completed** bar, and
`WAIT` is the outcome while a bar is still open.

### No future data from higher timeframes

This is the multi-timeframe trap. The H4 and H1 series in the database always
contain a partially formed final bar, and reading "the latest H1 candle" without a
filter imports the future into the present. Every context frame is truncated to the
**close time of the entry candle**:

```text
M15 bar 11:15 closes at 11:30  -> that is the signal moment
H4 bar 09:00 closes at 13:00   -> EXCLUDED (still forming)
H4 bar 05:00 closes at 09:00   -> used
H1 bar 11:00 closes at 12:00   -> EXCLUDED (still forming)
H1 bar 10:00 closes at 11:00   -> used
```

That is not an illustration — it is the audited output of the current database,
reproduced by `scripts`-style verification against the real symbols. Without the
guard, an H4 view up to four hours into the future would inform every decision.

### Swing confirmation

A swing point needs `SWING_RIGHT` bars **after** it to exist, so `SwingPoint`
records a `confirmed_index` and every consumer filters on it. A live signal can only
use swings confirmed by the signal bar. Historical labelling may use everything
confirmed by the bar being labelled, and nothing later.

### Other protections

* Indicators are recursive (`adjust=False`) and depend only on bars ≤ *n*;
  appending bars cannot change an earlier value, which is asserted by a test.
* Directional decisions use the **close**, never the high or low, so a wick
  through a level that closes back inside does not count as a break.
* `generated_at` is excluded from the stored snapshot, so the snapshot is a pure
  function of the candles and reproducibility is measurable.
* A test appends candles that open *after* the signal moment and asserts the
  decision for that candle is byte-identical, snapshot included.

---

## 24. Phase 2: CLI, configuration and the signal journal

### Commands

```bash
python main.py indicators EURUSD M15    # every indicator + analysis for the last closed candle
python main.py signal EURUSD M15        # full explanation, and stores the signal
python main.py signal EURUSD --no-store # analyse without writing to the journal
python main.py signal EURUSD --sync     # refresh candles from MT5 first
python main.py scan                     # score every configured instrument
python main.py scan --sync              # refresh candles from MT5 first
python main.py watch                    # analyse each newly closed candle, once
python main.py watch --sync             # ...refreshing candles on every pass
python main.py signals                  # list the journal
python main.py signals --symbol EURUSD --limit 20 --type BUY
```

All Phase 1 commands are unchanged and still work.

`--sync` is available on `signal`, `scan` and `watch` and is governed by a
measured rule rather than a preference: the newest bar is usually captured while
it is still forming, and a closed bar is only usable once a sync has read it after
it closed (requirement 11 in section 20). Without `--sync`, a freshly closed bar is
refused and the reason is printed. With it, the entry bar is refreshed and
verified before analysis:

```text
OK M15 bar 2026-10-08 12:15 was fetched after it closed (2026-10-08 12:37 >= 2026-10-08 12:30)
```

### `watch` and signal spam
The **candle timestamp is the signal's identity**. `watch` re-analyses a symbol only
when its newest closed candle changes, and on start it seeds itself from the journal
so a restart does not re-announce a candle that already produced a signal. An
identical signal for the same symbol, timeframe, strategy and candle is never
created twice — enforced by the repository *and* by a database constraint.

`watch` reads stored candles by default and therefore never needs MT5. That also
means it cannot refresh a bar, so a bar whose stored values were captured while it
was still forming will be refused (requirement 11) until something re-syncs it:

```bash
python main.py watch --sync      # refresh candles on each pass, then analyse
```

With `--sync`, a failed refresh is reported and the loop continues on the stored
data it already has rather than exiting, so a brief MT5 outage does not stop the
monitor.

### Storage policy for `WAIT`

Actionable signals are always stored. `WAIT` decisions are stored only when
`STORE_WAIT_SIGNALS=true` (**default off**), because a watch loop emits one decision
per closed candle and the overwhelming majority are refusals — roughly 140k rows a
year for four symbols, each with a multi-kilobyte JSON snapshot. The explanation is
still printed in full; it is simply not archived by default. Phase 3 can enable it
when a study needs the full series.

### Phase 2 configuration

All optional; defaults shown. Set them in `.env`.

| Key | Default | Meaning |
|---|---|---|
| `SIGNAL_TIMEFRAME` | `M15` | the timeframe signals are generated on |
| `CONTEXT_TIMEFRAMES` | `H4,H1` | higher timeframes, strongest first |
| `SIGNAL_HISTORY_BARS` | `300` | minimum closed bars required before signalling |
| `EMA_FAST` / `EMA_SLOW` / `EMA_LONG` | `20` / `50` / `200` | EMA periods |
| `RSI_PERIOD` | `14` | RSI period |
| `MACD_FAST` / `MACD_SLOW` / `MACD_SIGNAL` | `12` / `26` / `9` | MACD periods |
| `ATR_PERIOD` / `ADX_PERIOD` | `14` / `14` | ATR and ADX periods |
| `SWING_LEFT` / `SWING_RIGHT` | `2` / `2` | bars either side of a swing point |
| `SWING_LOOKBACK` | `12` | confirmed swings kept for structure and levels |
| `ADX_TREND_THRESHOLD` | `20` | ADX above this counts as a trend |
| `RSI_OVERBOUGHT` / `RSI_OVERSOLD` | `70` / `30` | reported as warnings only |
| `RSI_LONG_MIN` / `RSI_LONG_MAX` | `45` / `70` | acceptable RSI band for a long |
| `RSI_SHORT_MIN` / `RSI_SHORT_MAX` | `30` / `55` | acceptable RSI band for a short |
| `VOLATILITY_LOW_ATR_PERCENT` | `0.03` | below this = quiet regime |
| `VOLATILITY_HIGH_ATR_PERCENT` | `0.35` | above this = elevated regime |
| `PULLBACK_MAX_ATR_DISTANCE` | `1.0` | a normal pullback distance (measured) |
| `ATR_STOP_MULTIPLIER` | `1.5` | stop distance in ATR |
| `MIN_RISK_REWARD` | `2.0` | required reward:risk |
| `MIN_LEVEL_ROOM_R` | `1.0` | required room before the nearest opposing level |
| `MAX_SPREAD_POINTS` | *(empty)* | empty = spread filter inactive |
| `MIN_SIGNAL_SCORE` | `75` | score needed to act |
| `STORE_WAIT_SIGNALS` | `false` | archive `WAIT` decisions too |
| `SCORE_WEIGHT_*` | per section 21 | one key per score component |

### The `signals` table (schema v2)

Schema 1 → 2 is purely additive: it creates this table and its indexes. No existing
table or column changes and no stored data is rewritten, so `create_schema` remains
safe to run against a populated database.

> **The plan columns are not a trade record.** `reference_entry_price`, `stop_loss`,
> `take_profit` and `risk_reward_ratio` are written whenever the *assessed candidate
> direction* produced a mathematically valid plan — **including on `WAIT` rows**,
> where they record the plan that was considered and rejected. A refusal that comes
> from the level-room or R:R requirement still has a perfectly computable stop and
> target. Therefore:
>
> - `signal_type` is the **only** field that says whether a signal may be acted on
>   (`BUY`/`SELL`); `WAIT` never is.
> - A consumer must filter on `signal_type`. Reading "a trade happened" from
>   `stop_loss IS NOT NULL` will act on refused signals.
>
> This is deliberate: the rejected plan is exactly the evidence a later study needs
> to ask "what would have happened if the room requirement were looser?".

| Column | Notes |
|---|---|
| `id`, `uuid` | surrogate key and a stable external identifier |
| `symbol`, `timeframe` | timeframes are constrained to the supported set |
| `strategy_name`, `strategy_version` | which rule set produced the row |
| `signal_type`, `signal_score` | `BUY`/`SELL`/`WAIT`; score constrained to 0-100 |
| `candle_timestamp`, `generated_at` | the bar decided on, and when |
| `reference_entry_price`, `stop_loss`, `take_profit`, `risk_reward_ratio` | the plan — **see the warning below**, these are populated on `WAIT` rows too |
| `atr`, `rsi`, `macd`, `macd_signal`, `macd_histogram`, `adx` | entry-timeframe values |
| `ema20`, `ema50`, `ema200` | entry-timeframe averages |
| `h4_trend`, `h1_trend`, `m15_trend` | context trends, by configured order |
| `market_structure`, `nearest_support`, `nearest_resistance`, `spread` | context |
| `explanation` | the full rendered explanation |
| `context_json` | the complete immutable snapshot (see below) |
| `status` | `GENERATED` today; `TRACKING`/`COMPLETED`/`EXPIRED` reserved for Phase 3 |

Constraints: `UNIQUE (symbol, timeframe, strategy_name, candle_timestamp)` enforces
duplicate prevention, no-spam on repeated scans, and immutability in one line — a
row is never updated, so a stored signal cannot change because newer candles
arrived. Indexes cover journal listing per symbol, global newest-first, and
filtering by type or status.

**Immutability is real, not nominal.** `INSERT OR IGNORE` plus the unique constraint
means re-running a signal for a candle returns the *existing* row rather than
rewriting its score. Only `status` is mutable, so Phase 3 can track an outcome
without being able to rewrite history. `context_json` holds every indicator, trend
label, structure state, level, check and score component that produced the
decision — the row is self-contained, because a Phase 3 replay must be able to see
exactly what was known at signal time even after the candle history is extended.

---

## 25. Phase 2: limitations

* **A signal score is not a probability of profit.** It grades rule satisfaction.
* **No evidence of edge is claimed or measured.** Phase 2 builds the instrument;
  Phase 3 is what would test it. Nothing here says the strategy is profitable.
* **The thresholds are untested starting points.** `MIN_SIGNAL_SCORE=75`, the
  weights and the regime boundaries are reasonable defaults, not optimised values.
  The pullback ladder is the exception — it is calibrated against real data
  (section 21).
* **One strategy.** Trend Pullback V1 is a baseline. A single rule set cannot
  establish that "technical analysis works"; it can only be measured.
* **Long-only bias in the fixture, not in the code.** The synthetic BUY/SELL
  scenarios are mirror images, but real live data tested so far produced `WAIT` for
  all four instruments — which is the engine working, not a defect.
* **The ATR stop ignores structure.** A structure-based stop (below the last swing
  low) is often better placed; the ATR stop was chosen because it is simple,
  volatility-scaled and deterministic.
* **No slippage, spread cost, commission or swap modelling.** The reference entry
  is a reference, not a fill. `spread` is read from the candle, which is a
  snapshot, not the spread at execution time.
* **Tick volume is not traded volume.** FX has no central exchange volume.
* **Structure and levels depend on swing settings.** `SWING_LEFT`/`SWING_RIGHT`
  change what counts as a swing, and therefore the levels and the score. The
  defaults suit M15/H1/H4; other timeframes may want different values.
* **`WAIT` is not archived by default**, so the journal is a record of actionable
  signals rather than of every decision (section 24).
* **Spread filtering is off unless configured.** There is no sensible universal
  default, and inventing one would silently veto valid setups.
* **Indicators are seeded recursively**, so values differ slightly from a
  platform that seeds EMA/ATR from an SMA of the first period. The difference
  decays; a handful of bars in, they agree.

---

## 26. Phase 5: Production Readiness & Live Signal Monitoring

Phase 5 completes QuantDeck by unifying the components from Phases 1–4 into an integrated, locally operated production monitoring and manual decision-support system:

1. **Local Operation**: Operates 100% locally on Windows 11 with Python 3.13 and MetaTrader 5. No cloud services, no mandatory web servers, and no paid third-party AI APIs.
2. **Reliable Live Monitoring Loop**: Polls market data on configurable intervals, detects closed-candle boundaries with strict synchronization, evaluates strategy conditions, records signals, and updates outcomes.
3. **Resilient Error Recovery**: Gracefully handles temporary MT5 terminal disconnections using exponential backoff retry schedules (up to a bounded maximum delay), recovering cleanly upon terminal reconnection.
4. **Automated Outcome Re-evaluation**: Runs the Phase 3 simulation engine during each monitoring pass to resolve pending signals against newly closed bars without human intervention.
5. **Zero Execution Guarantee**: Rigorously verified by automated regression test guards (`TestNoOrderExecution`), ensuring that live order placement or position management endpoints cannot be reached from any signal or monitoring workflow.

---

## 27. Phase 5: Single-Instance Process Lock

To prevent race conditions, database deadlocks, and duplicate journal entries from concurrent monitoring runs, Phase 5 provides an OS-level file lock (`ProcessLock`) located at `data/monitor.lock`:

- **Atomic Stamping**: Records process ID (`PID`), creation UTC timestamp, hostname, and operating system platform.
- **Windows Process Liveness Verification**: Inspects active Windows process handles via `ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)`. If an old lockfile exists but the PID is inactive, it automatically cleans the stale lock and acquires ownership safely.
- **Graceful Release**: Automatically unlinks the lockfile upon clean shutdown or unhandled exception.

---

## 28. Phase 5: System Preflight Auditing

Before starting live market monitoring, the operator can execute a comprehensive preflight verification:

```bash
python main.py preflight
```

The preflight audit verifies:
1. **Python Environment**: Confirms Python >= 3.11 (running 3.13.15 64-bit on Windows).
2. **Disk Storage**: Verifies > 100 MB free storage available on the database partition.
3. **Database Schema & Completeness**: Confirms Schema Version 4 and verifies all 15 operational SQLite tables exist.
4. **Database Integrity**: Runs SQLite `PRAGMA integrity_check` to ensure zero file corruption.
5. **Codebase Safety Audit**: Recursively scans all `.py` source files to prove zero MT5 live order execution endpoints exist.
6. **Adaptive Learning Subsystem**: Verifies model registry status and checks whether an approved model artifact exists.
7. **MetaTrader 5 Connectivity**: Confirms IPC connection to the configured MT5 terminal, broker account state, and symbol availability.

---

## 29. Phase 5: Closed-Candle Boundary Synchronization

QuantDeck never generates signals on forming, unclosed bars:

- **Strict Boundary Check**: A candle with open timestamp $T$ and duration $\Delta$ is closed only when $T + \Delta \le \text{now}_{\text{UTC}}$.
- **In-Memory Tracking**: `MonitoringService` seeds its memory from the local database on startup (`_last_processed_timestamps`) to guarantee that application restarts never duplicate signals.
- **Database Unique Constraints**: `UNIQUE(symbol, timeframe, strategy_name, candle_timestamp)` enforces idempotent journal writes at the SQLite engine level.

---

## 30. Phase 5: Risk & Manual Decision Support Calculator

When evaluating a signal for manual execution in MetaTrader 5, QuantDeck provides real-time risk assessment and position sizing:

```bash
# Calculate sizing based on fixed lots
python main.py signal EURUSD --lots 0.10

# Calculate sizing based on monetary cash risk amount (e.g. $50 risk)
python main.py signal EURUSD --risk-amount 50.0

# Calculate sizing based on percentage of account balance (e.g. 1.5% of $10,000)
python main.py signal EURUSD --balance 10000 --risk-pct 1.5

# Inspect a previously stored signal by its UUID
python main.py signal <SIGNAL_UUID> --lots 0.25
```

### Risk Calculation Capabilities
- **Broker Volume Constraints**: Enforces `volume_min`, `volume_max`, and clamps sizing to exact broker lot steps (`volume_step`).
- **Tick-Accurate Monetary Risk/Reward**: Uses broker contract size, point size, tick value, and currency exchange rates. Correctly models 3-digit JPY pip scaling ($1\text{ pip} = 10\text{ points}$).
- **Spread-to-Stop Ratio & Warnings**: Computes estimated spread transaction cost and alerts the trader if spread exceeds 10% of the stop-loss distance.
- **Non-Execution Notice**: Clearly marks all calculations as hypothetical informational planning support for manual trader evaluation.

---

## 31. Phase 5: Operational Commands & CLI Reference

| Operational Task | Command |
|---|---|
| **System Preflight Audit** | `python main.py preflight` |
| **System Preflight (JSON output)** | `python main.py preflight --json` |
| **System Preflight (Offline / No MT5)** | `python main.py preflight --no-mt5` |
| **Operational Status Overview** | `python main.py status` |
| **Live Market Monitoring** | `python main.py monitor` |
| **Custom Monitoring Interval** | `python main.py monitor --interval 15` |
| **Monitor Specific Symbols** | `python main.py monitor --symbols EURUSD,GBPUSD` |
| **Single Monitoring Pass (Batch)** | `python main.py monitor --once` |
| **Bounded Iterations** | `python main.py monitor --iterations 10` |
| **Evaluate Signal with Risk Sizing** | `python main.py signal EURUSD --lots 0.10` |
| **Inspect Stored Signal by UUID** | `python main.py signal <UUID>` |
| **View Historical Performance** | `python main.py performance` |
| **Performance by Symbol & Timeframe** | `python main.py performance --symbol EURUSD --timeframe M15` |
| **Generate Comprehensive Markdown Report**| `python main.py report --report-file data/report.md` |
| **Launch Desktop Trading Terminal (Phase 6)** | `python main.py dashboard` or `python main.py gui` |
| **Launch Web Dashboard (Streamlit Alternative)** | `python main.py dashboard --web` or `streamlit run ui/dashboard.py` |

---

## 32. Phase 6: Local Trading Dashboard & Visual Controls

Phase 6 introduces a unified graphical user interface for QuantDeck, designed as a desktop-native trading decision-support terminal.

### Architecture and Design Principles
1. **Local-First & Zero Extra Core Dependencies**: Built natively on standard-library `tkinter`/`ttk`. It starts in <50ms without opening external ports or installing heavy web server daemons.
2. **Institutional Dark Navy Design System**:
   - Deep navy backgrounds (`#070D1E`, `#0A1128`, `#111C38`)
   - High-contrast emerald green accents (`#10B981`, `#00E676`)
   - Crisp white typography (`#F8FAFC`) with Segoe UI and Consolas fonts
   - Color-coded badges for system and signal lifecycle states (`BUY`, `SELL`, `WAIT`, `OK`, `WARN`, `FAIL`)
3. **Strict Zero-Order Execution Safeguard**:
   - The UI layer strictly acts as a decision-support visualization and planning surface.
   - It contains zero order submission, modification, or cancellation buttons.
   - All trade entries must be evaluated and placed manually by the trader inside the MetaTrader 5 terminal.

### The 10 Native Functional Views
- **1. Overview**: Real-time KPI summary cards (symbols, stored bars, signals, outcomes, active model version), unified health overview, and latest system signals table.
- **2. Live Signals**: Filterable signal journal table with symbol, timeframe, direction, and score filters, plus one-click signal inspection.
- **3. Signal Detail & Risk Calculator**: Full point-in-time immutable feature snapshot, decision explanation, and interactive client-side position sizing calculator with broker volume step clamping.
- **4. Market Monitor**: Multi-instrument freshness table, non-blocking asynchronous monitoring start/stop lifecycle controls, and live streaming console telemetry.
- **5. MT5 & Preflight**: Comprehensive 7-point readiness audit table with live status badges and one-click "Run Preflight" button.
- **6. Backtesting**: Replay configuration form (symbol, timeframe, date range), asynchronous replay execution, performance metrics summary, and simulated trades list.
- **7. Performance**: Historical signal outcome metrics, win rates, profit factor, average R-multiples, and symbol/timeframe breakdown tables.
- **8. Learning & Models**: Controlled model governance table, candidate training, walk-forward validation, and safe confirmation dialogs for model promotion and rollback.
- **9. Reports & Export**: Formatted markdown health reports and CSV signal history/outcomes data export with data provenance metadata.
- **10. Settings & Diagnostics**: Active configuration parameters viewer, safe `.env` inspection, and one-click copyable diagnostic log for troubleshooting.

### Launching the Dashboard

```bash
# 1. Native Institutional Desktop Terminal (Standard Library Tkinter/ttk)
python main.py dashboard
# or using the short alias:
python main.py gui

# 2. Standalone Streamlit Web Dashboard Alternative (Requires streamlit)
python main.py dashboard --web
# or direct streamlit invocation:
streamlit run ui/dashboard.py
```


