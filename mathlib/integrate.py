"""Numerical integration, implemented from scratch.

A slit is not a single point: every point across its width sends out its own
wave. The total wave arriving at a screen point is therefore an integral over
the slit's width. This module approximates such integrals with the trapezoid
rule: cut the interval into ``n`` equal pieces and sum the trapezoids.

The integrand may return plain floats or ``Complex`` values: the rule only
needs ``+`` between results and multiplication by a float.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from mathlib._validation import _validate_real

__all__ = ["trapezoid"]

T = TypeVar("T")


def _validate_steps(n: object) -> int:
    """Check that ``n`` is a positive integer (bools rejected) and return it.

    Raises:
        TypeError: If ``n`` is not an ``int``.
        ValueError: If ``n`` is smaller than 1.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return n


def trapezoid(f: Callable[[float], T], a: float, b: float, n: int = 100) -> T:
    """Approximate the integral of ``f`` from ``a`` to ``b``.

    Uses the composite trapezoid rule with ``n`` equal steps of width
    ``h = (b - a) / n``::

        integral ~= h * (f(x0)/2 + f(x1) + ... + f(x_{n-1}) + f(xn)/2)

    The error shrinks roughly like ``1 / n**2``: doubling ``n`` makes the
    result about four times more accurate.

    Args:
        f: The function to integrate. Takes a float, returns a float or a
            ``Complex``.
        a: Start of the interval.
        b: End of the interval. If ``b < a`` the result is negated, as in
            ordinary calculus.
        n: Number of steps. Must be a positive integer.

    Returns:
        The approximate integral, of the same type ``f`` returns.

    Raises:
        TypeError: If ``f`` is not callable, ``a``/``b`` are not real numbers,
            or ``n`` is not an int.
        ValueError: If ``a``/``b`` are not finite or ``n < 1``.

    Example:
        >>> round(trapezoid(lambda x: x, 0, 1, 10), 12)
        0.5
    """
    if not callable(f):
        raise TypeError(f"f must be callable, got {type(f).__name__}")
    a = _validate_real(a, "a")
    b = _validate_real(b, "b")
    n = _validate_steps(n)

    h = (b - a) / n
    total = (f(a) + f(b)) * 0.5
    for i in range(1, n):
        total = total + f(a + i * h)
    return total * h
