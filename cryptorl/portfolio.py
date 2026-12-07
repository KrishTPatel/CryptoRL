"""Spot simulation using the registered fee, slippage and trade fraction."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fill:
    side: str
    price: float
    quantity: float
    notional: float
    fee: float
    slippage: float
    cash: float
    btc: float
    basis: float
    realized: float


def execute(cash, btc, basis, action, reference, fraction, fee, slippage):
    if action == 1 and cash > 0:
        budget = cash * fraction
        notional = budget / (1 + fee)
        price = reference * (1 + slippage)
        quantity = notional / price
        return Fill("buy", price, quantity, notional, budget - notional,
                    quantity * (price - reference), cash - budget, btc + quantity, basis + budget, 0.)
    if action == 2 and btc > 0:
        quantity = btc * fraction
        price = reference * (1 - slippage)
        notional = quantity * price
        commission = notional * fee
        removed_basis = basis * fraction
        proceeds = notional - commission
        return Fill("sell", price, quantity, notional, commission, quantity * (reference - price),
                    cash + proceeds, btc - quantity, basis - removed_basis, proceeds - removed_basis)
    return None


def mark(cash, btc, basis, initial, price, peak):
    btc_value = btc * price
    equity = cash + btc_value
    peak = max(peak, equity)
    return {"equity": equity, "btc_value": btc_value, "pnl": equity - initial,
            "return": equity / initial - 1, "exposure": btc_value / equity,
            "peak": peak, "drawdown": 1 - equity / peak, "unrealized": btc_value - basis}
