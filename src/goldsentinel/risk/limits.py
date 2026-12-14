"""ANALYSIS ONLY: this software gives decision support, not financial advice. Trading gold CFDs can lose more than intended. Demo first."""

from dataclasses import dataclass
from decimal import Decimal

from goldsentinel.engine.signal import Veto
from goldsentinel.utils.config import RiskConfig


def _decimal(value: Decimal | float | int) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


@dataclass(frozen=True)
class LedgerState:
    day_start_balance: Decimal
    realized_today: Decimal
    floating_pnl: Decimal
    trades_opened_today: int
    consecutive_losses_today: int
    open_positions: int
    loss_since_epoch: Decimal
    budget_locked: bool
    lock_reason: str | None

    def __post_init__(self) -> None:
        if self.loss_since_epoch < 0:
            raise ValueError("loss_since_epoch must be >= 0")
        for field in ("trades_opened_today", "consecutive_losses_today", "open_positions"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if type(self.budget_locked) is not bool:
            raise ValueError("budget_locked must be a boolean")


def remaining_daily(ledger: LedgerState, risk: RiskConfig) -> Decimal:
    allowance = (
        _decimal(ledger.day_start_balance)
        * _decimal(risk.daily_loss_limit_pct)
        / Decimal(100)
    )
    realized_with_float = _decimal(ledger.realized_today) + _decimal(ledger.floating_pnl)
    return allowance + min(realized_with_float, Decimal(0))


def remaining_budget(ledger: LedgerState, risk: RiskConfig) -> Decimal:
    return _decimal(risk.total_loss_budget) - _decimal(ledger.loss_since_epoch)


def limit_vetoes(ledger: LedgerState, risk: RiskConfig) -> list[Veto]:
    vetoes: list[Veto] = []
    if ledger.trades_opened_today >= risk.max_trades_per_day:
        vetoes.append(
            Veto("MAX_TRADES", f"daily trade limit reached ({risk.max_trades_per_day})")
        )
    if ledger.consecutive_losses_today >= risk.max_consecutive_losses:
        vetoes.append(
            Veto(
                "CONSEC_LOSSES",
                f"consecutive-loss limit reached ({risk.max_consecutive_losses})",
            )
        )
    daily = remaining_daily(ledger, risk)
    if daily <= 0:
        vetoes.append(Veto("DAILY_LOSS", "daily loss allowance is exhausted"))
    budget = remaining_budget(ledger, risk)
    if ledger.budget_locked or budget <= 0:
        reason = ledger.lock_reason or "total loss budget exhausted"
        vetoes.append(Veto("BUDGET_LOCK", f"budget locked: {reason}"))
    if ledger.open_positions >= risk.max_open_positions:
        vetoes.append(
            Veto(
                "OPEN_POSITION_LIMIT",
                f"open-position limit reached ({risk.max_open_positions})",
            )
        )
    return vetoes
