"""ANALYSIS ONLY: this software gives decision support, not financial advice. Trading gold CFDs can lose more than intended. Demo first."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from zoneinfo import ZoneInfo

from goldsentinel.engine.signal import Signal, Veto
from goldsentinel.risk.filters import (
    MarketState,
    entry_blockers,
    freshness_vetoes,
    next_flat_by,
    spread_vetoes,
)
from goldsentinel.risk.limits import (
    LedgerState,
    limit_vetoes,
    remaining_budget,
    remaining_daily,
)
from goldsentinel.risk.sizing import SizingResult, size_position
from goldsentinel.utils.config import InstrumentSettings, RiskConfig


SAFETY_BANNER = (
    "ANALYSIS ONLY: this software gives decision support, not financial advice. "
    "Trading gold CFDs can lose more than intended. Demo first."
)
VETO_ORDER = (
    "GATE_ERROR",
    "REAL_ACCOUNT",
    "MARKET_CLOSED",
    "ROLLOVER_BLACKOUT",
    "WEEKEND_BLACKOUT",
    "STALE_TICK",
    "STALE_BAR",
    "SPREAD_WIDE",
    "SPREAD_VS_STOP",
    "ENTRY_DRIFT",
    "OPEN_POSITION_LIMIT",
    "MAX_TRADES",
    "CONSEC_LOSSES",
    "DAILY_LOSS",
    "BUDGET_LOCK",
    "LOT_TOO_SMALL",
    "MARGIN",
)
_VETO_RANK = {code: index for index, code in enumerate(VETO_ORDER)}


def _decimal(value: Decimal | float | int) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


@dataclass(frozen=True)
class AccountState:
    equity: Decimal
    balance: Decimal
    free_margin: Decimal
    leverage: int
    currency: str
    is_demo: bool


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    lots: Decimal | None
    risk_amount: Decimal
    risk_pct_of_equity: Decimal
    worst_case_loss: Decimal
    binding_cap: str | None
    vetoes: tuple[Veto, ...]
    exit_by_utc: int
    notes: tuple[str, ...]
    config_fingerprint: str

    def __post_init__(self) -> None:
        if type(self.approved) is not bool:
            raise ValueError("approved must be a boolean")
        if self.approved:
            if self.lots is None or self.lots <= 0 or self.worst_case_loss <= 0:
                raise ValueError("approved decisions require positive lots and worst-case loss")
            if self.vetoes:
                raise ValueError("approved decisions cannot contain vetoes")
        elif self.lots is not None:
            raise ValueError("rejected decisions require lots=None")
        if not isinstance(self.vetoes, tuple):
            raise TypeError("vetoes must be a tuple")
        if not isinstance(self.notes, tuple):
            raise TypeError("notes must be a tuple")
        if len(self.config_fingerprint) != 12:
            raise ValueError("config_fingerprint must contain 12 characters")


def _fingerprint(risk: RiskConfig, instrument: InstrumentSettings) -> str:
    payload = {"risk": asdict(risk), "instrument": asdict(instrument)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _ordered_unique(vetoes: list[Veto]) -> tuple[Veto, ...]:
    by_code: dict[str, Veto] = {}
    for veto in vetoes:
        if veto.code in by_code:
            previous = by_code[veto.code]
            if veto.message not in previous.message:
                by_code[veto.code] = Veto(
                    veto.code, f"{previous.message}; {veto.message}"
                )
        else:
            by_code[veto.code] = veto
    return tuple(
        sorted(
            by_code.values(),
            key=lambda item: (_VETO_RANK.get(item.code, len(VETO_ORDER)), item.code),
        )
    )


def _decision_error(
    now_utc: int,
    risk: RiskConfig,
    instrument: InstrumentSettings,
) -> RiskDecision:
    try:
        fingerprint = _fingerprint(risk, instrument)
    except Exception:
        fingerprint = "0" * 12
    try:
        exit_time = next_flat_by(now_utc, risk.calendar)
    except Exception:
        exit_time = int(now_utc)
    return RiskDecision(
        approved=False,
        lots=None,
        risk_amount=Decimal(0),
        risk_pct_of_equity=Decimal(0),
        worst_case_loss=Decimal(0),
        binding_cap=None,
        vetoes=(Veto("GATE_ERROR", "unexpected error during risk gate evaluation"),),
        exit_by_utc=exit_time,
        notes=("fail-safe veto: gate evaluation failed",),
        config_fingerprint=fingerprint,
    )


def evaluate(
    signal: Signal,
    account: AccountState,
    ledger: LedgerState,
    market: MarketState,
    instrument: InstrumentSettings,
    risk: RiskConfig,
    now_utc: int,
) -> RiskDecision:
    try:
        fingerprint = _fingerprint(risk, instrument)
        exit_time = next_flat_by(now_utc, risk.calendar)
        if signal.decision == "NO_TRADE":
            return RiskDecision(
                approved=False,
                lots=None,
                risk_amount=Decimal(0),
                risk_pct_of_equity=Decimal(0),
                worst_case_loss=Decimal(0),
                binding_cap=None,
                vetoes=(),
                exit_by_utc=exit_time,
                notes=("engine produced NO_TRADE (no candidate)",),
                config_fingerprint=fingerprint,
            )

        collected: list[Veto] = []
        if not account.is_demo and not risk.allow_real_account:
            collected.append(Veto("REAL_ACCOUNT", "real-account use is disabled"))
        collected.extend(Veto(code, message) for code, message in entry_blockers(now_utc, risk.calendar))
        collected.extend(Veto(code, message) for code, message in freshness_vetoes(market, risk))

        if signal.risk_distance is None or signal.entry is None:
            raise ValueError("trade candidate is missing entry or risk distance")
        collected.extend(
            Veto(code, message)
            for code, message in spread_vetoes(
                market.bid, market.ask, signal.risk_distance, risk
            )
        )
        live_entry = market.ask if signal.decision == "BUY" else market.bid
        drift = abs(_decimal(live_entry) - _decimal(signal.entry))
        if drift > _decimal(risk.max_entry_drift):
            collected.append(
                Veto(
                    "ENTRY_DRIFT",
                    f"live entry drift {drift} exceeds {risk.max_entry_drift}",
                )
            )
        collected.extend(limit_vetoes(ledger, risk))

        sizing: SizingResult = size_position(
            equity=account.equity,
            entry=signal.entry,
            risk_distance=signal.risk_distance,
            cap_pct=risk.risk_per_trade_pct,
            remaining_daily=remaining_daily(ledger, risk),
            remaining_budget=remaining_budget(ledger, risk),
            specs=instrument,
            risk=risk,
            leverage=account.leverage,
            free_margin=account.free_margin,
        )
        collected.extend(sizing.vetoes)
        vetoes = _ordered_unique(collected)
        notes = (
            f"binding cap: {sizing.binding} ${sizing.cap_amount:.2f}",
            f"worst-case loss: ${sizing.worst_case_loss:.2f} "
            f"({sizing.risk_pct_equity:.2f}% of equity)",
        )
        approved = not vetoes and sizing.lots >= _decimal(instrument.volume_min)
        if approved:
            return RiskDecision(
                approved=True,
                lots=sizing.lots,
                risk_amount=sizing.worst_case_loss,
                risk_pct_of_equity=sizing.risk_pct_equity,
                worst_case_loss=sizing.worst_case_loss,
                binding_cap=sizing.binding,
                vetoes=(),
                exit_by_utc=exit_time,
                notes=notes,
                config_fingerprint=fingerprint,
            )
        if not vetoes:
            vetoes = (Veto("LOT_TOO_SMALL", "calculated size is below the instrument minimum"),)
        return RiskDecision(
            approved=False,
            lots=None,
            risk_amount=sizing.worst_case_loss,
            risk_pct_of_equity=sizing.risk_pct_equity,
            worst_case_loss=sizing.worst_case_loss,
            binding_cap=sizing.binding,
            vetoes=vetoes,
            exit_by_utc=exit_time,
            notes=notes,
            config_fingerprint=fingerprint,
        )
    except Exception:
        return _decision_error(now_utc, risk, instrument)


def render(decision: RiskDecision, display_tz: str) -> str:
    utc = datetime.fromtimestamp(decision.exit_by_utc, timezone.utc)
    local = utc.astimezone(ZoneInfo(display_tz))
    lines = [
        SAFETY_BANNER,
        "RISK DECISION: APPROVED" if decision.approved else "RISK DECISION: REJECTED",
        f"Lots: {decision.lots if decision.lots is not None else 'n/a'}",
        f"Worst-case loss: ${decision.worst_case_loss:.2f} "
        f"({decision.risk_pct_of_equity:.2f}% of equity)",
        f"Binding cap: {decision.binding_cap or 'n/a'}",
        "Vetoes:",
    ]
    if decision.vetoes:
        lines.extend(f"  - {veto.code}: {veto.message}" for veto in decision.vetoes)
    else:
        lines.append("  - none")
    lines.extend(
        [
            f"Be flat by: UTC={utc.isoformat()} | {display_tz}={local.isoformat()}",
            f"Config fingerprint: {decision.config_fingerprint}",
            "Notes:",
        ]
    )
    lines.extend(f"  - {note}" for note in decision.notes)
    return "\n".join(lines)


def _parse_iso(value: str) -> int:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("as-of must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp())


def main(argv: list[str] | None = None) -> int:
    print(SAFETY_BANNER)
    from goldsentinel.engine.decision import load_offline_signal
    from goldsentinel.utils.config import load_risk, load_settings
    from goldsentinel.utils.timeutils import now_utc_epoch

    settings = load_settings()
    risk = load_risk()
    parser = argparse.ArgumentParser(description="Offline risk-gate what-if")
    parser.add_argument("--as-of", type=_parse_iso)
    parser.add_argument("--symbol", default=settings.symbol)
    parser.add_argument("--equity", type=Decimal, default=Decimal("500"))
    parser.add_argument("--leverage", type=int, default=100)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--day-start-balance", type=Decimal)
    parser.add_argument("--realized-today", type=Decimal, default=Decimal(0))
    parser.add_argument("--trades-today", type=int, default=0)
    parser.add_argument("--consec-losses", type=int, default=0)
    parser.add_argument("--loss-since-epoch", type=Decimal, default=Decimal(0))
    args = parser.parse_args(argv)
    as_of = args.as_of if args.as_of is not None else now_utc_epoch()
    signal = load_offline_signal(as_of, args.symbol, settings, risk)
    last_bar_close = signal.last_bar_time + 300 if signal.last_bar_time is not None else None
    market = MarketState(
        now_utc=as_of,
        bid=signal.quote_bid,
        ask=signal.quote_ask,
        tick_time_utc=as_of,
        last_bar_close_utc=last_bar_close,
    )
    account = AccountState(
        equity=args.equity,
        balance=args.equity,
        free_margin=args.equity,
        leverage=args.leverage,
        currency="USD",
        is_demo=not args.real,
    )
    ledger = LedgerState(
        day_start_balance=args.day_start_balance or args.equity,
        realized_today=args.realized_today,
        floating_pnl=Decimal(0),
        trades_opened_today=args.trades_today,
        consecutive_losses_today=args.consec_losses,
        open_positions=0,
        loss_since_epoch=args.loss_since_epoch,
        budget_locked=False,
        lock_reason=None,
    )
    print("SIGNAL SUMMARY:")
    from goldsentinel.engine.signal import render as render_signal

    print(render_signal(signal, settings.display_timezone))
    decision = evaluate(
        signal, account, ledger, market, settings.instrument, risk, as_of
    )
    print(render(decision, settings.display_timezone))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
