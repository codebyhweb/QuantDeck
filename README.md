# QuantDeck

> Local MT5 quantitative research: deterministic signals, tick-accurate backtests, walk-forward learning.

`Python 3.11+` · `NumPy` · `SQLite` · `MetaTrader5` · `Tkinter` · `Streamlit`

---

## Overview

QuantDeck is a local-first quantitative research and decision-support system for MetaTrader 5. It pulls
real broker data, runs a deterministic technical engine, backtests with no look-ahead bias, calibrates
probabilities with walk-forward cross-validation, and monitors live signals in a desktop dashboard.
It never places orders — it is research infrastructure, not an execution bot.

## Features

- Real MT5 market data ingestion with validation and local SQLite storage
- Deterministic engine: trend, momentum, volatility, market structure, S/R, multi-timeframe context
- Chronological replay backtester with spread, slippage and realistic SL/TP resolution
- Point-in-time feature snapshots and pure-NumPy logistic calibration
- Walk-forward cross-validation with Wilson score confidence intervals
- Live monitoring loop, signal journaling and broker-constrained position sizing
- Tkinter desktop terminal plus an optional Streamlit dashboard

## Tech Stack

- Python 3.11+
- NumPy
- SQLite
- MetaTrader5
- Tkinter
- Streamlit

## Project Structure

```
QuantDeck/
├── `app/` — services: data, engine, backtest, learning, monitoring
├── `ui/` — Tkinter terminal and Streamlit dashboard
├── `tests/` — pytest suite covering each layer
├── `scripts/` — operational entry points
```

## Getting Started

```bash
git clone https://github.com/codebyhweb/QuantDeck
```

```
python -m venv .venv && .venv\Scripts\activate
```

```
pip install -r requirements.txt
```

```
cp .env.example .env  # set your MT5 install path
```

```
python main.py dashboard
```

## Configuration

Secrets are never committed. Copy `.env.example` to `.env` and supply your own values.

Requires a locally installed MT5 terminal. Zero order-execution paths by design.

## License

MIT — see [LICENSE](LICENSE).

---

Built by [CodeByHWeb](https://github.com/codebyhweb).
