"""The particle side of light: where each single photon lands.

A photon always lands in one spot. Which spot is random, but the brightness
pattern from ``wave_model`` sets the odds: a point twice as bright is twice
as likely to be hit. Fire enough photons and their dots build up the same
striped pattern the wave model predicts.
"""

from mathlib.sampling import DiscreteSampler

__all__ = ["PhotonSource"]


class PhotonSource:
    """Fires photons at the screen, one landing position at a time.

    Example:
        >>> source = PhotonSource([-1.0, 0.0, 1.0], [0, 1, 0], seed=1)
        >>> source.fire()
        0.0
    """

    def __init__(self, positions, intensities, seed=None):
        """Create a photon source for one brightness pattern.

        Args:
            positions: The x positions across the screen (from
                ``wave_model.screen_positions``).
            intensities: The brightness at each of those positions (from
                ``wave_model.intensity_pattern``).
            seed: Optional seed so the random hits can be repeated (for tests).

        Raises:
            TypeError: If ``positions`` is not a list or tuple, or the
                intensities or seed are invalid.
            ValueError: If the two lists have different lengths, or the
                intensities are invalid (negative, all zero, ...).
        """
        if not isinstance(positions, (list, tuple)):
            raise TypeError(f"positions must be a list or tuple, got {type(positions).__name__}")
        if not isinstance(intensities, (list, tuple)):
            raise TypeError(
                f"intensities must be a list or tuple, got {type(intensities).__name__}"
            )
        if len(positions) != len(intensities):
            raise ValueError("positions and intensities must have the same length")

        self._positions = list(positions)
        self._sampler = DiscreteSampler(intensities, seed)

    def fire(self):
        """Fire one photon and return the x position where it lands."""
        index = self._sampler.sample()
        return self._positions[index]

    def fire_many(self, count):
        """Fire ``count`` photons and return their landing positions.

        Raises:
            TypeError: If ``count`` is not an int.
            ValueError: If ``count`` is negative.
        """
        hits = []
        for index in self._sampler.sample_many(count):
            hits.append(self._positions[index])
        return hits
