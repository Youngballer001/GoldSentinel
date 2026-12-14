# GoldSentinel — Development Roadmap

Build order: **foundation → data → analysis → decision → risk → proof → live → real money.**
We build one phase at a time. A phase is finished only when its **exit gate** is met.

## Rules of engagement

1. One phase at a time; no skipping ahead.
2. Every component ships with unit tests. Failing tests block the next phase.
3. No hard-coded numbers; everything tunable lives in `config/`.
4. Signals use **closed candles only**. Backtest and live share the same decision code.
5. Any uncertainty (bad data, error, disconnect) results in **NO TRADE**.
6. Every strategy decision is justified by measured results, not opinion.
7. Status key: `[ ]` not started, `[~]` in progress, `[x]` done.

---

## Phase 0 — Foundations & environment `[x]`
**Goal:** a clean, reproducible project that talks to MT5.
- Install Python 3.11/3.12 (64-bit), create virtual environment, `pyproject.toml`, git repo
- Install MT5 terminal, log in to an **Exness demo account** (we do not touch the live account yet)
- Confirm the exact gold symbol name on your account (e.g. `XAUUSD` vs a suffixed variant) and its contract size, minimum lot, tick size, stop level
- Review account type and balance, set the **total loss budget** and risk-per-trade cap
- Logging, config loader (YAML), pytest setup, folder structure from README
**Exit gate:** `python -m goldsentinel.check` connects to MT5, prints account and symbol info, tests pass.

## Phase 1 — Market data layer `[x]`
**Goal:** trustworthy candles for D1, H4, H1, M15, M5 (and M1 for backtests).
- MT5 client wrapper with reconnect and error handling
- Fetch historical bars and live ticks; store in SQLite/Parquet
- **Time handling:** convert MT5 server time to UTC, then to Nairobi (UTC+3) for display
- Validator: duplicates, gaps, out-of-order bars, zero/negative prices, stale data, weekend/holiday handling
- Spread tracking
**Exit gate:** as much history as the broker provides (target 5+ years on M5 and above; report actual depth per timeframe) stored with zero structural validation errors; every gap reported and classified; server-time offset verified against a live tick; tests cover every validation rule.

## Phase 2 — Indicators & market structure library `[x]`
**Goal:** correct building blocks.
- EMA/SMA, ATR, RSI, MACD, ADX, Bollinger, rate of change
- Swing high/low detection (confirmed swings only, no repainting)
- Support/resistance, previous day/week high-low, session highs/lows, round-number levels
- Session clock (Asia, London, New York)
**Exit gate:** each indicator matches a trusted reference (TradingView values on the same candles) within tolerance; swing logic proven non-repainting by test.

## Phase 3 — Strategy modules `[x]`
**Goal:** independent voters with explainable output.
- Common interface: `vote [-1..+1]`, `confidence [0..1]`, `reasons[]`
- Modules: Trend, Market Structure (BOS/CHoCH), Levels reaction, Momentum, Volatility regime, Session
- Each module testable alone on historical slices
**Exit gate:** every module produces deterministic output on fixed test data; each module's standalone behaviour is documented.

## Phase 4 — Multi-timeframe confluence & decision engine `[x]`
**Goal:** combine votes into BUY / SELL / NO TRADE.
- Top-down logic: D1/H4 bias → H1 structure → M15 setup → M5 trigger
- Weighted confluence score (initial weights are placeholders, calibrated in Phase 7)
- Entry price, stop-loss (structure + ATR), take-profit (next level / R multiple)
- Signal object with full reasons and veto list
**Exit gate:** decision function is pure and deterministic (same input gives same output); veto cases fully covered by tests.

## Phase 5 — Risk manager & safety filters `[ ]`
**Goal:** the part that protects your money.
- Position sizing from risk %, stop distance and MT5 contract specs
- Refuse trade if minimum lot exceeds risk cap
- Spread filter, volatility filter, news filter (calendar source chosen here, with a manual-file fallback)
- Daily loss limit, max trades per day, consecutive-loss lockout, **total loss budget lock**
- Weekend/rollover/low-liquidity blackout windows
**Exit gate:** simulated scenarios prove each limit blocks trades exactly when it should; sizing maths verified by hand-calculated cases.

## Phase 6 — Backtesting engine `[ ]`
**Goal:** honest historical testing.
- Bar-by-bar replay using the **same** decision code as live (no look-ahead)
- Realistic costs: spread, slippage, commission, stop/limit fill rules
- Metrics: expectancy, win rate, profit factor, max drawdown, average R, trade count, Sharpe/Sortino
- Equity curve and trade-by-trade report in `reports/`
- Walk-forward framework and Monte Carlo drawdown estimator
**Exit gate:** engine verified on a toy dataset with hand-computed results; costs and fills behave as documented.

## Phase 7 — Strategy validation & calibration `[ ]`
**Goal:** find out whether there is a real edge, and keep only what works.
- Test each module alone, then in combinations
- Calibrate weights/thresholds on a **training period only**; judge on untouched **out-of-sample** data
- Robustness: results must hold across nearby parameter values, different years and market regimes
- Drop modules that do not help. Fewer, proven rules beat many untested ones
- Written validation report with the verdict
**Exit gate:** positive expectancy after costs on out-of-sample data, sufficient trade count (hundreds, not dozens), acceptable max drawdown versus your loss budget. **If this gate fails we revise the strategy, not the gate.**

## Phase 8 — Real-time engine `[ ]`
**Goal:** live analysis on demand and on every new candle.
- Live loop that detects new closed bars on each timeframe
- "Analyse now" command returning a full signal in seconds
- Health checks: data freshness, MT5 connection, clock drift, spread
- Automatic safe-mode (NO TRADE) on any fault
- Signal and decision logging
**Exit gate:** runs 48+ hours on the demo feed without crashes; deliberate disconnects and bad data are handled safely.

## Phase 9 — Dashboard, alerts & journal `[ ]`
**Goal:** usable every day.
- FastAPI backend and web dashboard: current decision, per-timeframe view, module votes, veto list, risk status
- Alerts (desktop / Telegram) when a valid setup appears
- Trade journal: signals, whether taken, result, notes, screenshots link
**Exit gate:** you can open the dashboard, press Analyse, and read a clear decision with reasons; journal records every signal.

## Phase 10 — Demo forward test `[ ]`
**Goal:** prove it works on live, unseen market conditions.
- Run on the Exness **demo** account for **4+ weeks and 50+ signals**
- Take the signals manually on demo; journal everything
- Compare to backtest expectations (win rate, R, drawdown, slippage, spread)
**Exit gate:** forward results statistically consistent with backtest; no rule violations; no unexplained errors.

## Phase 11 — Controlled live start `[ ]`
**Goal:** real money, minimum exposure.
- Start at minimum lot size with the loss budget and daily limits active
- Manual execution at first. Optional later: semi-automatic order placement with your confirmation click and a kill switch
- Weekly review of live vs demo vs backtest
**Exit gate:** 4 weeks live with results in line with expectations; scale up only in small steps and only after review.

## Phase 12 — Monitoring & continuous improvement `[ ]`
**Goal:** keep the edge honest over time.
- Monthly performance review and drift detection (live metrics vs backtest bands)
- Automatic warning when performance leaves expected range, with a pause recommendation
- Re-validation procedure before any rule or parameter change
- Backups, log rotation, dependency updates

---

## Definition of done (every phase)

- [ ] Code merged with unit tests passing
- [ ] Config documented; no magic numbers
- [ ] Edge cases and failure modes listed and tested
- [ ] Phase notes added to this file (decisions, results, known limits)
- [ ] Exit gate verified and checked off

## Suggested pace

Phases 0–5: building the analysis and safety core. Phases 6–7: where we learn if it
really works. Phases 8–9: make it usable. Phases 10–11: proof, then real money.
Phase 10 cannot be shortened: it is the main protection for your capital.