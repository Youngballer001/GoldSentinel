# GoldSentinel — XAUUSD Decision-Support System

A real-time market analysis engine for **gold (XAUUSD)** day trading.
It reads live data from MetaTrader 5, analyses multiple timeframes with several
independent strategy modules, and answers one question on demand:

> **BUY, SELL, or NO TRADE?** — with entry, stop-loss, take-profit, position size and the reasons.

---

## 1. Purpose

Remove emotion and guesswork from entries. The system exists to make sure that
every trade is (a) backed by agreement between several independent methods,
(b) sized so a loss is small and pre-defined, and (c) skipped entirely when
conditions are poor.

## 2. What this system is — and is not

| It is | It is not |
|---|---|
| A decision-support tool: analysis, entry, SL/TP, lot size, reasons | A guarantee of profit |
| Built on live MT5 data from the Exness feed | A "perfect" or error-free predictor (no such thing exists) |
| Validated with backtests, then demo forward-testing, before real money | A get-rich-quick bot |
| Strict about risk: it can and will say **NO TRADE** | Something that trades unattended (at least initially) |

**Honest expectation:** most retail day-traders lose money. Our edge, if one
exists, has to be *measured* (positive expectancy after spread and costs), not
assumed. Phases 6–7 and 10 of the roadmap exist to measure it before you risk
real capital.

## 3. Core principles

1. **Capital protection first.** A missed trade costs nothing; a bad trade costs money.
2. **Evidence over opinion.** A strategy module stays only if it improves results out-of-sample.
3. **No look-ahead, no repainting.** Signals use only closed candles. Backtest and live use the same decision code.
4. **Fail safe.** Stale data, disconnects, wide spreads or any internal error produce **NO TRADE**, never a guess.
5. **Explainable.** Every signal lists exactly which modules voted and why.
6. **Tested.** Every component has unit tests; nothing moves forward with failing tests.

## 4. How it decides (pipeline)

```
MT5 live data ─► Data validation ─► Indicators & structure ─► Strategy modules
                                                                    │
        Risk manager & filters ◄── Confluence engine (multi-timeframe)
                  │
                  ▼
   BUY / SELL / NO TRADE  +  entry, SL, TP, lot size, reasons  ─► Dashboard / alerts / journal
```

### Timeframe roles (top-down)

| Timeframe | Role |
|---|---|
| D1 / H4 | **Bias** — overall direction; trades against it are vetoed |
| H1 | **Structure** — swing points, key support/resistance, liquidity levels |
| M15 | **Setup** — pattern/condition worth trading is present |
| M5 | **Trigger** — precise entry timing and tight stop placement |

### Strategy modules (each returns a vote in [-1, +1], a confidence and reasons)

| Module | What it measures |
|---|---|
| Trend | EMA alignment/slope, ADX trend strength |
| Market structure | Higher-highs/higher-lows vs lower-highs/lower-lows, break of structure |
| Levels | Reaction at previous day/week high-low, session highs/lows, round numbers |
| Momentum | RSI, MACD, rate of change — confirmation, not prediction |
| Volatility | ATR regime; avoids dead markets and chaotic spikes; drives stop distance |
| Session | London / New York windows (Nairobi is UTC+3), avoids illiquid hours |

Module weights are **calibrated from data in Phase 7**, not hand-picked.

### Hard vetoes (any one forces NO TRADE)

- Higher-timeframe bias contradicts the trade direction
- Spread above the allowed limit
- High-impact USD news window (NFP, CPI, FOMC, etc.)
- Volatility outside the tested range
- Confluence score below threshold, or reward:risk below minimum
- Daily loss limit, trade limit or loss budget reached
- Data stale, incomplete, or MT5 disconnected

### Example output

```
XAUUSD  |  2026-12-10 10:35 (UTC+3)  |  Spread: 0.22

DECISION: SELL            Confluence: 78/100     R:R 1 : 2.1
Entry : 2650.40   Stop-loss: 2653.10 (2.7)   Take-profit: 2644.70
Lot   : 0.01      Risk: $2.70 (within your cap)

Why:  H4 bias bearish | H1 break of structure down | M15 rejection at prior-day high
      Momentum confirms | ATR normal | London/NY overlap | No news in next 90 min
Vetoes: none
```

## 5. Risk management (defaults, all configurable)

| Rule | Default |
|---|---|
| Risk per trade | ≤ 1% of equity (hard cap) |
| Minimum reward:risk | 1 : 2 |
| Max trades per day | 3 |
| Stop after consecutive losses | 2 losses → locked for the day |
| Daily loss limit | 2% of equity |
| **Total loss budget** | You set a number; when reached the system locks until you review |
| Stop-loss | Always required, based on structure + ATR |
| Position size | Calculated from stop distance and the contract size read from MT5 |

Small-account note: if the minimum lot (0.01) would risk more than your cap for
the required stop distance, the system outputs **NO TRADE** rather than breaking
the cap. We will review your Exness account type and balance in Phase 0.

Maths we will use to judge strategies: expectancy `E = p·W − (1−p)·L`
(must be positive after costs), profit factor, maximum drawdown, and Monte Carlo
drawdown estimates. At 1 : 2 reward:risk the break-even win rate is 33.3%.

## 6. Technology

| Part | Choice |
|---|---|
| Language | Python 3.11 / 3.12 (64-bit, Windows) |
| Market data & account info | `MetaTrader5` Python package (MT5 desktop terminal must be installed and logged in) |
| Data handling | pandas, numpy |
| Storage | SQLite (Parquet for large history) |
| Testing | pytest |
| Backend / API | FastAPI |
| Dashboard | Web UI (built in Phase 9) |
| Alerts | Desktop / Telegram |
| Config | YAML files, no hard-coded numbers |

**TradingView** stays your visual cross-check. It has no official free live-data
API, so the engine reads from MT5, which is also the exact price feed you trade on.

## 7. Planned structure

```
goldsentinel/
├── README.md
├── ROADMAP.md
├── pyproject.toml
├── config/            settings.yaml, risk.yaml
├── src/goldsentinel/
│   ├── data/          mt5_client, validator, store, timeframes, sync.py
│   ├── indicators/    ema, atr, rsi, macd, adx ..., snapshot.py
│   ├── structure/     swings, levels, sessions
│   ├── strategies/    trend, structure_break, levels, momentum, volatility, report.py
│   ├── engine/        confluence, decision, signal
│   ├── risk/          sizing, limits, filters, gate.py, news
│   ├── backtest/      engine, metrics, walkforward, montecarlo
│   ├── live/          realtime loop, health checks
│   ├── ui/            api + dashboard
│   ├── journal/       trade & signal log
│   └── utils/
├── tests/
├── data/              (git-ignored)
├── reports/           backtest & validation reports
└── logs/
```

## 8. Quality gates before real money

1. All unit tests pass.
2. Backtest on 5+ years of M1/M5 data **including spread and slippage**: positive expectancy.
3. Walk-forward / out-of-sample results hold up (not just the data we tuned on).
4. Demo-account forward test: at least 4 weeks and 50+ signals, results consistent with the backtest.
5. Live start at minimum lot size with the loss budget active.

If a gate fails, we fix or change the strategy. We do not skip the gate.

## 9. Disclaimer

Trading leveraged instruments such as gold CFDs carries a high risk of loss,
including loss of more than you intended. This software is an analytical aid,
not financial advice, and past performance does not predict future results.
Only trade with money you can afford to lose.