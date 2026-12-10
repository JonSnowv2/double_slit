"""The settings of one double-slit experiment.

All lengths are in metres. The default values describe a realistic setup:
green light, slits a few hundredths of a millimetre wide, and a screen one
metre away. With these numbers the bright fringes on the screen are about
5 mm apart.

Picture of the setup, seen from above (z is the direction the light travels):

                     slit_width
                       <-->
    light  ---->   ====    ====   barrier at z = 0
                   <-------->
                slit_separation           screen at z = screen_distance
"""

import math

from mathlib._validation import _validate_real

__all__ = ["SimulationParameters"]

# Upper limits that keep one calculation fast enough for an interactive app.
MAX_SCREEN_POINTS = 2001
MAX_SLIT_SAMPLES = 200


def _positive_number(value, name):
    """Return ``value`` as a float if it is a finite number greater than 0.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is not finite or not greater than 0.
    """
    value = _validate_real(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value}")
    return value


def _int_in_range(value, name, low, high):
    """Return ``value`` if it is an int between ``low`` and ``high`` (inclusive).

    Raises:
        TypeError: If ``value`` is not an int (bools are rejected).
        ValueError: If ``value`` is outside the range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


class SimulationParameters:
    """All the numbers that define one run of the simulation.

    Every value is checked when the object is created, so the rest of the
    program can trust it. To change a setting, create a new object.

    Attributes:
        wavelength: Wavelength of the light, in metres (green is 550e-9).
        slit_width: Width of each slit, in metres.
        slit_separation: Distance between the centres of the two slits.
        screen_distance: Distance from the barrier to the screen.
        screen_half_width: The screen goes from ``-screen_half_width`` to
            ``+screen_half_width``.
        screen_points: How many points across the screen are calculated.
        slit_samples: How many pieces each slit is cut into for integration.
        both_slits_open: If False, only the left slit lets light through.
    """

    def __init__(
        self,
        wavelength=550e-9,
        slit_width=20e-6,
        slit_separation=100e-6,
        screen_distance=1.0,
        screen_half_width=0.02,
        screen_points=401,
        slit_samples=20,
        both_slits_open=True,
    ):
        """Create a set of parameters. See the class docstring for meanings.

        Raises:
            TypeError: If a value has the wrong type.
            ValueError: If a value is out of range, or if the slits are so
                wide that they overlap (``slit_width >= slit_separation``).
        """
        self.wavelength = _positive_number(wavelength, "wavelength")
        self.slit_width = _positive_number(slit_width, "slit_width")
        self.slit_separation = _positive_number(slit_separation, "slit_separation")
        self.screen_distance = _positive_number(screen_distance, "screen_distance")
        self.screen_half_width = _positive_number(screen_half_width, "screen_half_width")
        self.screen_points = _int_in_range(screen_points, "screen_points", 2, MAX_SCREEN_POINTS)
        self.slit_samples = _int_in_range(slit_samples, "slit_samples", 1, MAX_SLIT_SAMPLES)

        if not isinstance(both_slits_open, bool):
            raise TypeError(
                f"both_slits_open must be a bool, got {type(both_slits_open).__name__}"
            )
        self.both_slits_open = both_slits_open

        if self.slit_width >= self.slit_separation:
            raise ValueError("slit_width must be smaller than slit_separation, or the slits overlap")

    def wavenumber(self):
        """Return k = 2*pi / wavelength.

        A wave that travels a distance r has turned through an angle of
        k * r radians. This is how distance becomes phase.
        """
        return 2 * math.pi / self.wavelength

    def open_slits(self):
        """Return the open slits as a list of (left_edge, right_edge) pairs.

        The two slits are centred at x = -slit_separation/2 and
        x = +slit_separation/2. When only one slit is open, it is the left one.
        """
        half_width = self.slit_width / 2
        left_centre = -self.slit_separation / 2
        right_centre = self.slit_separation / 2

        slits = [(left_centre - half_width, left_centre + half_width)]
        if self.both_slits_open:
            slits.append((right_centre - half_width, right_centre + half_width))
        return slits
