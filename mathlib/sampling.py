"""Random sampling from a discrete distribution, implemented from scratch.

This is where the "particle" side of the simulation comes from. The wave
model gives an intensity at each point across the screen; bright points
should receive many photons and dark points almost none. ``DiscreteSampler``
turns those intensities into probabilities and draws photon landing
positions from them.

Method (inverse CDF sampling):
    1. Normalize the weights so they sum to 1.
    2. Build the cumulative distribution (CDF): a running total that
       splits the interval [0, 1) into one segment per weight, with
       lengths proportional to the weights.
    3. Draw a uniform random number ``u`` in [0, 1) and find, by binary
       search, the segment it falls in. That segment's index is the sample.

Only Python's ``random`` module is used, as the source of uniform numbers.
"""

from __future__ import annotations

import random
from typing import Sequence

from mathlib._validation import _validate_real

__all__ = ["build_cdf", "find_segment", "DiscreteSampler"]


def build_cdf(weights: Sequence[float]) -> list[float]:
    """Build the normalized cumulative distribution of ``weights``.

    Args:
        weights: Non-negative, finite real numbers, at least one of them
            positive. They do not need to sum to 1.

    Returns:
        A list ``cdf`` of the same length where ``cdf[i]`` is the total
        probability of indices ``0..i``. The last entry is exactly ``1.0``.

    Raises:
        TypeError: If ``weights`` is not a list or tuple, or contains
            non-real values.
        ValueError: If ``weights`` is empty, contains negative or non-finite
            values, or sums to zero.

    Example:
        >>> build_cdf([1, 1, 2])
        [0.25, 0.5, 1.0]
    """
    if not isinstance(weights, (list, tuple)):
        raise TypeError(f"weights must be a list or tuple, got {type(weights).__name__}")
    if len(weights) == 0:
        raise ValueError("weights must not be empty")

    clean = []
    for i, w in enumerate(weights):
        w = _validate_real(w, f"weights[{i}]")
        if w < 0:
            raise ValueError(f"weights[{i}] must be non-negative, got {w}")
        clean.append(w)

    total = sum(clean)
    if total == 0:
        raise ValueError("weights must not all be zero")

    cdf = []
    running = 0.0
    for w in clean:
        running += w / total
        cdf.append(running)
    cdf[-1] = 1.0  # remove floating-point drift so the last segment ends at 1
    return cdf


def find_segment(cdf: Sequence[float], u: float) -> int:
    """Return the index of the first entry of ``cdf`` that is greater than ``u``.

    Binary search, O(log n). Because the comparison is strict (``>``), an
    index whose weight was zero (so ``cdf[i] == cdf[i-1]``) is never
    returned.

    Args:
        cdf: A non-empty, non-decreasing list ending in ``1.0``, as returned
            by ``build_cdf``.
        u: A number in [0, 1).

    Returns:
        The index of the segment containing ``u``.

    Raises:
        ValueError: If ``cdf`` is empty or ``u`` is outside [0, 1).
    """
    if len(cdf) == 0:
        raise ValueError("cdf must not be empty")
    u = _validate_real(u, "u")
    if not 0.0 <= u < 1.0:
        raise ValueError(f"u must be in [0, 1), got {u}")

    lo, hi = 0, len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


class DiscreteSampler:
    """Draws random indices with probability proportional to given weights.

    Example:
        >>> sampler = DiscreteSampler([0, 1, 3], seed=42)
        >>> sampler.sample() in (1, 2)
        True
    """

    def __init__(self, weights: Sequence[float], seed: int | None = None) -> None:
        """Create a sampler.

        Args:
            weights: Non-negative weights, at least one positive.
            seed: Optional seed for reproducible results (used in tests).

        Raises:
            TypeError: If ``weights`` is invalid (see ``build_cdf``) or
                ``seed`` is not an int or None.
            ValueError: If ``weights`` is invalid (see ``build_cdf``).
        """
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
        self._cdf = build_cdf(weights)
        self._rng = random.Random(seed)

    @property
    def size(self) -> int:
        """The number of possible outcomes."""
        return len(self._cdf)

    def sample(self) -> int:
        """Draw one index."""
        return find_segment(self._cdf, self._rng.random())

    def sample_many(self, count: int) -> list[int]:
        """Draw ``count`` independent indices.

        Args:
            count: How many samples to draw. Must be a non-negative int.

        Raises:
            TypeError: If ``count`` is not an int.
            ValueError: If ``count`` is negative.
        """
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count must be an int, got {type(count).__name__}")
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        return [self.sample() for _ in range(count)]
