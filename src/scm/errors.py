"""Typed errors raised by the supply-chain rules and tools.

Every error derives from :class:`ScmError`, so a tool wrapper can catch one
class and turn it into a structured tool result. The second base class keeps
each error catchable the conventional way (``ValueError`` for bad arguments,
``LookupError`` for ids that do not exist).
"""

from __future__ import annotations


class ScmError(Exception):
    """Base class for every error raised by ``scm``."""


class InvalidDelayError(ScmError, ValueError):
    """The delay is not a non-negative whole number of days."""


class InvalidEntityTypeError(ScmError, ValueError):
    """The entity type is not one of supplier / port / region."""


class InvalidQuantityError(ScmError, ValueError):
    """A stock, demand, price or quantity value is outside its valid range."""


class UnknownEntityError(ScmError, LookupError):
    """No supplier id, port or region with this identifier exists."""


class UnknownOrderError(ScmError, LookupError):
    """No purchase order with this id exists."""


class UnknownSkuError(ScmError, LookupError):
    """No SKU with this id exists."""


class OrderNotOpenError(ScmError, ValueError):
    """The purchase order exists but is not open, so it cannot be delayed."""


class OrderNotInScopeError(ScmError, ValueError):
    """The purchase order is not exposed to the stated disruption."""


class MissingShipmentError(ScmError, LookupError):
    """An open purchase order has no shipment row (no ETA to delay)."""


class MissingSupplyLinkError(ScmError, LookupError):
    """The order's supplier has no commercial terms for the ordered SKU."""


class InvalidNameError(ScmError, ValueError):
    """An entity name is not a string (``None``, a number)."""


class InvalidIdError(ScmError, ValueError):
    """An id argument (PO, SKU, event) is not a non-empty string."""


class UnknownEventError(ScmError, LookupError):
    """No disruption event (notice) with this id exists."""


class UnknownShipmentError(ScmError, LookupError):
    """No shipment with this id exists."""


def error_payload(exc: BaseException) -> dict:
    """Structured, JSON-ready description of a failed tool call.

    Tool wrappers return this to the model instead of crashing or swallowing
    the failure: ``error_type`` is the class name the caller can branch on,
    ``category`` separates a bad argument (fix the call) from a lookup miss
    (the id does not exist: do not invent another one) from an internal
    fault (stop and escalate).
    """
    if isinstance(exc, ScmError):
        category = "not_found" if isinstance(exc, LookupError) else "invalid_argument"
    else:
        category = "internal_error"
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "category": category,
        "message": str(exc),
    }
