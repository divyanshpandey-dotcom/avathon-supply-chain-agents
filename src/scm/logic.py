"""Pure, deterministic business rules for supplier-disruption response.

No I/O here: every function takes plain values. ``scm.tools`` reads SQLite and
feeds these functions; the data generator's answer key is produced through
``scm.tools`` as well, so there is one executable definition of each rule.

Rules (all arithmetic is exact decimal, never binary floating point):

* Demand is deterministic and equal to the SKU's mean daily demand.
* ``cover_days = floor(on_hand / daily_demand)`` and the stock-out date is
  ``as_of + cover_days``: the first day on which a full day of demand cannot
  be served. Safety stock is informational and is NOT subtracted.
* ``new_eta = current_eta + delay_days`` (the carrier's current ETA, not the
  original or promised date).
* A delivery landing ON the stock-out date is in time. A SKU is at risk only
  if ``new_eta`` is strictly after the stock-out date. ``days_short =
  max(0, new_eta - stockout)``; ``spare_days = max(0, stockout - new_eta)``.
* Every option costs ``action_cost + residual_shortage_days x daily_demand x
  stockout_penalty_per_unit`` where ``residual_shortage_days = max(0,
  option arrival - stockout)``. See :func:`mitigation_options`.
* Money is rounded half-up to cents per component; totals are sums of
  rounded components.
* Best option = lowest total cost; ties go to the earliest arrival, then to
  ``OPTION_ORDER``, then to the lowest supplier id.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Iterable, Sequence

from scm.errors import InvalidDelayError, InvalidQuantityError

SIM_DATE = date(2026, 12, 1)

EXPEDITE = "expedite"
ALTERNATE = "alternate_supplier"
WAIT = "wait"
#: Final tie-break order (after total cost, then arrival date).
OPTION_ORDER: tuple[str, ...] = (EXPEDITE, ALTERNATE, WAIT)

MITIGATE = "mitigate"
MONITOR = "monitor"
NO_EXPOSURE = "no_exposure"
ESCALATE = "escalate"
OUTCOMES: tuple[str, ...] = (MITIGATE, MONITOR, NO_EXPOSURE, ESCALATE)

#: Booking, loading and flying premium freight takes time: an expedited order
#: cannot land sooner than this many days from today.
EXPEDITE_MIN_DAYS = 3
#: Flat cost of raising a purchase order with a supplier that is not the
#: incumbent (vendor set-up, paperwork).
SWITCH_ADMIN_COST = Decimal("250")
#: First-lot incoming inspection of a new source, as % of the replacement
#: order's value: the inspection effort grows with the lot.
FIRST_LOT_INSPECTION_PCT = Decimal("2")
#: Annual inventory carrying cost as % of stock value (capital, storage,
#: obsolescence); applied to the surplus created by the replacement order.
ANNUAL_HOLDING_RATE_PCT = Decimal("25")
DAYS_PER_YEAR = Decimal("365")

_CENT = Decimal("0.01")
_HUNDRED = Decimal("100")


@dataclass(frozen=True)
class SupplyTerms:
    """Commercial terms of one sku-supplier link."""

    supplier_id: str
    unit_price: float
    lead_time_days: int
    expedite_days_saved: int
    expedite_premium_pct: float


@dataclass(frozen=True)
class MitigationOption:
    """One way of responding to a delayed order, fully costed."""

    option: str
    supplier_id: str
    action_cost: float
    arrival_date: date
    residual_shortage_days: int
    shortage_penalty: float
    total_cost: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation."""
        return {
            "option": self.option,
            "supplier_id": self.supplier_id,
            "action_cost": self.action_cost,
            "arrival_date": self.arrival_date.isoformat(),
            "residual_shortage_days": self.residual_shortage_days,
            "shortage_penalty": self.shortage_penalty,
            "total_cost": self.total_cost,
        }


@dataclass(frozen=True)
class OrderAssessment:
    """Impact of a delay on the SKU replenished by one open order."""

    cover_days: int
    stockout_date: date
    current_eta: date
    new_eta: date
    at_risk: bool
    days_short: int
    spare_days: int
    options: tuple[MitigationOption, ...]
    best_option: MitigationOption

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation."""
        return {
            "cover_days": self.cover_days,
            "stockout_date": self.stockout_date.isoformat(),
            "current_eta": self.current_eta.isoformat(),
            "new_eta": self.new_eta.isoformat(),
            "at_risk": self.at_risk,
            "days_short": self.days_short,
            "spare_days": self.spare_days,
            "options": [o.to_dict() for o in self.options],
            "best_option": self.best_option.to_dict(),
        }


# --------------------------------------------------------------------------
# Value coercion
# --------------------------------------------------------------------------


def _dec(value: Any, name: str) -> Decimal:
    """Exact decimal for an int, float, Decimal or numeric string."""
    if isinstance(value, bool) or value is None:
        raise InvalidQuantityError(f"{name} must be a number, got {value!r}")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise InvalidQuantityError(f"{name} must be a number, got {value!r}") from exc
    if not number.is_finite():
        raise InvalidQuantityError(f"{name} must be finite, got {value!r}")
    return number


def _cents(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def to_whole_days(value: Any, name: str = "delay_days") -> int:
    """Coerce ``7``, ``7.0`` or ``"7"`` to ``7``; reject anything else.

    Rule: a delay is a non-negative whole number of days. Booleans, ``None``,
    negative values and fractions such as ``2.5`` raise ``InvalidDelayError``.
    """
    try:
        number = _dec(value, name)
    except InvalidQuantityError as exc:
        raise InvalidDelayError(str(exc)) from exc
    if number != number.to_integral_value() or number < 0:
        raise InvalidDelayError(
            f"{name} must be a non-negative whole number of days, got {value!r}")
    return int(number)


def to_date(value: Any, name: str = "date") -> date:
    """Accept a ``date`` or an ISO ``YYYY-MM-DD`` string."""
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise InvalidQuantityError(f"{name} must be an ISO date, got {value!r}") from exc


# --------------------------------------------------------------------------
# Stock-out and risk
# --------------------------------------------------------------------------


def cover_days(on_hand: Any, daily_demand: Any) -> int:
    """Whole days the stock lasts: ``floor(on_hand / daily_demand)``, exactly.

    Computed in decimal arithmetic, so 33 units at 2.2 per day is 15 days
    (binary floats give 14.999... and lose a day).
    """
    stock, demand = _dec(on_hand, "on_hand"), _dec(daily_demand, "daily_demand")
    if demand <= 0:
        raise InvalidQuantityError("daily_demand must be positive")
    if stock < 0:
        raise InvalidQuantityError("on_hand must be non-negative")
    return int(stock // demand)


def stockout_date(on_hand: Any, daily_demand: Any, as_of: date = SIM_DATE) -> date:
    """First day on which a full day of mean demand cannot be served."""
    return as_of + timedelta(days=cover_days(on_hand, daily_demand))


def delayed_eta(current_eta: date, delay_days: Any) -> date:
    """ETA after a disruption: ``current_eta + delay_days`` whole days."""
    return current_eta + timedelta(days=to_whole_days(delay_days))


def days_short(stockout: date, arrival: date) -> int:
    """Days between running out and the delivery arriving (0 if in time)."""
    return max(0, (arrival - stockout).days)


def spare_days(stockout: date, arrival: date) -> int:
    """Days of stock left when the delivery arrives (0 if at risk)."""
    return max(0, (stockout - arrival).days)


def is_at_risk(stockout: date, arrival: date) -> bool:
    """True only when ``arrival`` is strictly after the stock-out date."""
    return arrival > stockout


def event_outcome(n_orders: int, n_at_risk: int) -> str:
    """Scenario-level outcome of a usable notice.

    ``no_exposure`` when no open order is in scope, ``mitigate`` when at
    least one affected SKU is at risk, otherwise ``monitor``. (``escalate``
    is decided before any arithmetic: the notice itself is unusable.)
    """
    if n_orders == 0:
        return NO_EXPOSURE
    return MITIGATE if n_at_risk > 0 else MONITOR


# --------------------------------------------------------------------------
# Costing
# --------------------------------------------------------------------------


def shortage_penalty(shortage_days: int, daily_demand: Any, stockout_penalty: Any) -> float:
    """``shortage_days x daily_demand x stockout_penalty_per_unit``, in cents."""
    cost = shortage_days * _dec(daily_demand, "daily_demand") * _dec(
        stockout_penalty, "stockout_penalty")
    return float(_cents(cost))


def expedite_cost(quantity: int, unit_price: Any, premium_pct: Any) -> float:
    """Premium freight surcharge: ``quantity x unit_price x premium_pct / 100``."""
    cost = quantity * _dec(unit_price, "unit_price") * _dec(premium_pct, "premium_pct")
    return float(_cents(cost / _HUNDRED))


def expedite_arrival(new_eta: date, current_eta: date, days_saved: int,
                     as_of: date = SIM_DATE) -> date:
    """Arrival of an expedited order.

    ``new_eta - days_saved``, but never earlier than the pre-disruption
    ``current_eta`` (expediting wins back disruption delay, it does not beat
    the schedule the order was already on) and never sooner than
    ``EXPEDITE_MIN_DAYS`` from ``as_of``. It is never later than ``new_eta``.
    """
    floor = max(current_eta, as_of + timedelta(days=EXPEDITE_MIN_DAYS))
    return min(new_eta, max(new_eta - timedelta(days=days_saved), floor))


def alternate_cost(quantity: int, current_price: Any, alternate_price: Any,
                   daily_demand: Any) -> float:
    """Action cost of re-placing ``quantity`` with an alternate supplier.

    Sum of four components, each rounded to cents:

    * ``SWITCH_ADMIN_COST`` (flat);
    * first-lot inspection: ``FIRST_LOT_INSPECTION_PCT`` % of the replacement
      order value at the alternate's price;
    * price premium: ``quantity x max(0, alternate - current price)`` (a
      cheaper alternate earns no credit);
    * surplus carrying cost: the delayed order is NOT cancelled, it still
      arrives, so ``quantity`` units are surplus for the ``quantity /
      daily_demand`` days demand needs to absorb them, carried at
      ``ANNUAL_HOLDING_RATE_PCT`` % of their value per year.
    """
    current = _dec(current_price, "current_price")
    alternate = _dec(alternate_price, "alternate_price")
    demand = _dec(daily_demand, "daily_demand")
    inspection = quantity * alternate * FIRST_LOT_INSPECTION_PCT / _HUNDRED
    premium = quantity * max(Decimal(0), alternate - current)
    surplus_days = quantity / demand
    holding = (quantity * current * ANNUAL_HOLDING_RATE_PCT / _HUNDRED
               * surplus_days / DAYS_PER_YEAR)
    total = SWITCH_ADMIN_COST + _cents(inspection) + _cents(premium) + _cents(holding)
    return float(total)


def price_option(option: str, supplier_id: str, action_cost: float, arrival: date,
                 stockout: date, daily_demand: Any, stockout_penalty: Any) -> MitigationOption:
    """Cost one option: action cost plus the penalty for its residual shortage."""
    residual = days_short(stockout, arrival)
    penalty = shortage_penalty(residual, daily_demand, stockout_penalty)
    total = _cents(_dec(action_cost, "action_cost")) + _dec(penalty, "penalty")
    return MitigationOption(
        option=option,
        supplier_id=supplier_id,
        action_cost=float(_cents(_dec(action_cost, "action_cost"))),
        arrival_date=arrival,
        residual_shortage_days=residual,
        shortage_penalty=penalty,
        total_cost=float(total),
    )


def mitigation_options(
    *,
    quantity: int,
    current: SupplyTerms,
    alternates: Sequence[SupplyTerms],
    current_eta: date,
    new_eta: date,
    stockout: date,
    daily_demand: Any,
    stockout_penalty: Any,
    as_of: date = SIM_DATE,
) -> list[MitigationOption]:
    """All responses to an order now due on ``new_eta``, each fully costed.

    * ``expedite``: pay :func:`expedite_cost`; arrive on
      :func:`expedite_arrival`.
    * ``alternate_supplier`` (one per supplier in ``alternates``, which the
      caller must already have filtered to eligible ones): pay
      :func:`alternate_cost`; arrive ``as_of`` + the alternate's standard
      lead time.
    * ``wait``: pay nothing; arrive on ``new_eta``.

    Options are returned for safe SKUs too; ``wait`` then costs 0 and wins.
    """
    args = (stockout, daily_demand, stockout_penalty)
    options = [price_option(
        EXPEDITE,
        current.supplier_id,
        expedite_cost(quantity, current.unit_price, current.expedite_premium_pct),
        expedite_arrival(new_eta, current_eta, current.expedite_days_saved, as_of),
        *args,
    )]
    for alt in sorted(alternates, key=lambda t: t.supplier_id):
        options.append(price_option(
            ALTERNATE,
            alt.supplier_id,
            alternate_cost(quantity, current.unit_price, alt.unit_price, daily_demand),
            as_of + timedelta(days=alt.lead_time_days),
            *args,
        ))
    options.append(price_option(WAIT, current.supplier_id, 0.0, new_eta, *args))
    return options


def best_option(options: Iterable[MitigationOption]) -> MitigationOption:
    """Lowest total cost; ties: earliest arrival, ``OPTION_ORDER``, supplier id."""
    return min(
        options,
        key=lambda o: (o.total_cost, o.arrival_date, OPTION_ORDER.index(o.option),
                       o.supplier_id),
    )


def assess(
    *,
    on_hand: Any,
    daily_demand: Any,
    stockout_penalty: Any,
    quantity: int,
    current_eta: date,
    delay_days: Any,
    current: SupplyTerms,
    alternates: Sequence[SupplyTerms],
    as_of: date = SIM_DATE,
) -> OrderAssessment:
    """Stock-out risk and costed options for one open order, from plain values.

    ``alternates`` must contain only eligible suppliers: active, and not hit
    by the same event (``scm.tools`` applies that filter from the database).
    """
    stockout = stockout_date(on_hand, daily_demand, as_of)
    new_eta = delayed_eta(current_eta, delay_days)
    options = mitigation_options(
        quantity=quantity, current=current, alternates=alternates,
        current_eta=current_eta, new_eta=new_eta, stockout=stockout,
        daily_demand=daily_demand, stockout_penalty=stockout_penalty, as_of=as_of,
    )
    return OrderAssessment(
        cover_days=(stockout - as_of).days,
        stockout_date=stockout,
        current_eta=current_eta,
        new_eta=new_eta,
        at_risk=is_at_risk(stockout, new_eta),
        days_short=days_short(stockout, new_eta),
        spare_days=spare_days(stockout, new_eta),
        options=tuple(options),
        best_option=best_option(options),
    )
