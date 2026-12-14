"""ANALYSIS ONLY: this software gives decision support, not financial advice. Trading gold CFDs can lose more than intended. Demo first."""

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR

from goldsentinel.engine.signal import Veto
from goldsentinel.utils.config import InstrumentSettings, RiskConfig, load_risk, load_settings


def _decimal(value: object) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


@dataclass(frozen=True)
class SizingResult:
    lots: Decimal
    loss_per_lot: Decimal
    cap_amount: Decimal
    binding: str
    worst_case_loss: Decimal
    risk_pct_equity: Decimal
    min_lot_risk: Decimal
    required_margin: Decimal
    vetoes: tuple[Veto, ...]


def size_position(
    equity: Decimal | float | int,
    entry: Decimal | float | int,
    risk_distance: Decimal | float | int,
    cap_pct: Decimal | float | int,
    remaining_daily: Decimal | float | int,
    remaining_budget: Decimal | float | int,
    specs: InstrumentSettings,
    risk: RiskConfig,
    leverage: int,
    free_margin: Decimal | float | int,
) -> SizingResult:
    equity_d = _decimal(equity)
    entry_d = _decimal(entry)
    distance_d = _decimal(risk_distance)
    cap_pct_d = _decimal(cap_pct)
    daily_d = _decimal(remaining_daily)
    budget_d = _decimal(remaining_budget)
    free_margin_d = _decimal(free_margin)
    if equity_d <= 0 or entry_d <= 0 or distance_d <= 0 or cap_pct_d <= 0:
        raise ValueError("equity, entry, risk_distance, and cap_pct must be positive")
    if isinstance(leverage, bool) or not isinstance(leverage, int) or leverage < 1:
        raise ValueError("leverage must be a positive integer")
    if free_margin_d < 0:
        raise ValueError("free_margin must not be negative")

    tick_size = _decimal(specs.tick_size)
    tick_value = _decimal(specs.tick_value)
    volume_min = _decimal(specs.volume_min)
    volume_step = _decimal(specs.volume_step)
    volume_max = _decimal(specs.volume_max)
    eff_distance = distance_d + _decimal(risk.stop_slippage_allowance)
    loss_per_lot = eff_distance / tick_size * tick_value
    if loss_per_lot <= 0:
        raise ValueError("loss_per_lot must be positive")
    cap_trade = cap_pct_d / Decimal(100) * equity_d
    candidates = (
        ("per_trade", cap_trade),
        ("daily", daily_d),
        ("budget", budget_d),
    )
    binding, cap_amount = candidates[0]
    for candidate_binding, candidate_amount in candidates[1:]:
        if candidate_amount < cap_amount:
            binding, cap_amount = candidate_binding, candidate_amount

    vetoes: list[Veto] = []
    if daily_d <= 0:
        vetoes.append(Veto("DAILY_LOSS", "daily loss allowance is exhausted"))
    if budget_d <= 0:
        vetoes.append(Veto("BUDGET_LOCK", "total loss budget is exhausted"))
    min_lot_risk = volume_min * loss_per_lot
    required_margin = Decimal(0)
    lots = Decimal(0)
    worst_case_loss = Decimal(0)
    risk_pct_equity = Decimal(0)
    if not vetoes:
        lots_raw = cap_amount / loss_per_lot
        lots = (lots_raw / volume_step).to_integral_value(rounding=ROUND_FLOOR) * volume_step
        max_grid_lots = (volume_max / volume_step).to_integral_value(rounding=ROUND_FLOOR) * volume_step
        lots = min(lots, max_grid_lots)
        if lots < volume_min:
            min_lot_pct = min_lot_risk / equity_d * Decimal(100)
            vetoes.append(
                Veto(
                    "LOT_TOO_SMALL",
                    f"minimum lot {volume_min} would risk ${min_lot_risk:.2f} "
                    f"({min_lot_pct:.2f}% of equity) but the binding cap is "
                    f"${cap_amount:.2f} ({binding})",
                )
            )
            lots = Decimal(0)
        else:
            worst_case_loss = lots * loss_per_lot
            risk_pct_equity = worst_case_loss / equity_d * Decimal(100)
            required_margin = (
                lots * _decimal(specs.contract_size) * entry_d / Decimal(leverage)
            )
            margin_limit = (
                _decimal(risk.margin_use_max_pct) / Decimal(100) * free_margin_d
            )
            if required_margin > margin_limit:
                vetoes.append(
                    Veto(
                        "MARGIN",
                        f"required margin ${required_margin:.2f} exceeds "
                        f"{risk.margin_use_max_pct}% of free margin (${margin_limit:.2f})",
                    )
                )
    return SizingResult(
        lots=lots,
        loss_per_lot=loss_per_lot,
        cap_amount=cap_amount,
        binding=binding,
        worst_case_loss=worst_case_loss,
        risk_pct_equity=risk_pct_equity,
        min_lot_risk=min_lot_risk,
        required_margin=required_margin,
        vetoes=tuple(vetoes),
    )


def _parse_decimals(value: str) -> list[Decimal]:
    try:
        values = [_decimal(item.strip()) for item in value.split(",")]
    except Exception as exc:
        raise argparse.ArgumentTypeError("values must be comma-separated numbers") from exc
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("values must be positive")
    return values


def main(argv: list[str] | None = None) -> int:
    print("ANALYSIS ONLY: this software gives decision support, not financial advice. Trading gold CFDs can lose more than intended. Demo first.")
    parser = argparse.ArgumentParser(description="Offline position-sizing what-if table")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--equities", type=_parse_decimals, default=_parse_decimals("100,500,1000,3000"))
    parser.add_argument("--stops", type=_parse_decimals, default=_parse_decimals("5,8,12,20,30"))
    parser.add_argument("--price", type=Decimal, default=Decimal("3732.3"))
    args = parser.parse_args(argv)
    if not args.table:
        parser.error("--table is required")

    settings = load_settings()
    risk = load_risk()
    specs = settings.instrument
    steps = []
    for stop in args.stops:
        eff_distance = stop + _decimal(risk.stop_slippage_allowance)
        loss_per_lot = eff_distance / _decimal(specs.tick_size) * _decimal(specs.tick_value)
        min_lot_risk = _decimal(specs.volume_min) * loss_per_lot
        steps.append((stop, loss_per_lot, min_lot_risk))
    print("Lots allowed at the per-trade cap (cell: lots, minimum-lot risk %)")
    print("Equity | " + " | ".join(f"stop {stop}" for stop in args.stops))
    for equity in args.equities:
        cells = []
        for stop, _, min_lot_risk in steps:
            result = size_position(
                equity, args.price, stop, risk.risk_per_trade_pct,
                Decimal("1e30"), Decimal("1e30"), specs, risk, 10**9, Decimal("1e30"),
            )
            lots_text = "no" if any(v.code == "LOT_TOO_SMALL" for v in result.vetoes) else str(result.lots)
            minimum_pct = min_lot_risk / equity * Decimal(100)
            cells.append(f"{lots_text} ({minimum_pct:.2f}%)")
        print(f"{equity} | " + " | ".join(cells))
    print("\nMinimum equity needed for the minimum lot at the per-trade cap")
    print("Stop distance | Minimum equity")
    cap_fraction = _decimal(risk.risk_per_trade_pct) / Decimal(100)
    for stop, _, min_lot_risk in steps:
        print(f"{stop} | {min_lot_risk / cap_fraction:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
