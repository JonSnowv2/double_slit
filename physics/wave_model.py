"""The wave side of light: how bright each point of the screen is.

Model (Huygens-Fresnel principle):
    Every point inside an open slit sends out a new wave in all directions.
    A wave that travels a distance r arrives as the complex number

        e^(i*k*r) / r

    Its angle k*r is the wave's phase (where in its up-down cycle it is);
    the 1/r makes it weaker the further it travels.

    The total wave at a screen point is the sum of the waves from every point
    of every open slit. Because a slit has infinitely many points, that sum is
    an integral over the slit's width, computed with ``trapezoid``.

    The brightness (intensity) is |total|^2. Where waves arrive in step they
    add up (bright fringe); where they arrive out of step they cancel (dark
    fringe).

Coordinates: x runs across the screen, z points from the barrier to the
screen. The barrier is at z = 0 and the screen at z = screen_distance.
"""

from mathlib.complex import Complex
from mathlib.integrate import trapezoid
from mathlib.vector import Vector
from physics.parameters import SimulationParameters

__all__ = ["screen_positions", "wave_at", "intensity_pattern"]


def _check_parameters(params):
    """Raise TypeError if ``params`` is not a SimulationParameters object."""
    if not isinstance(params, SimulationParameters):
        raise TypeError(f"params must be SimulationParameters, got {type(params).__name__}")


def screen_positions(params):
    """Return the x positions of the calculated points across the screen.

    The points are evenly spaced from -screen_half_width to +screen_half_width,
    both ends included.

    Args:
        params: The simulation settings.

    Returns:
        A list of ``params.screen_points`` floats, from left to right.

    Raises:
        TypeError: If ``params`` is not a SimulationParameters object.
    """
    _check_parameters(params)
    start = -params.screen_half_width
    step = 2 * params.screen_half_width / (params.screen_points - 1)
    positions = []
    for i in range(params.screen_points):
        positions.append(start + i * step)
    return positions


def wave_at(params, screen_x):
    """Return the total wave (a Complex number) arriving at one screen point.

    Args:
        params: The simulation settings.
        screen_x: Position of the point across the screen, in metres.

    Returns:
        The sum of the waves from all open slits, as a Complex number.

    Raises:
        TypeError: If ``params`` is not a SimulationParameters object, or
            ``screen_x`` is not a real number.
        ValueError: If ``screen_x`` is not finite.
    """
    _check_parameters(params)
    screen_point = Vector(screen_x, 0, params.screen_distance)
    k = params.wavenumber()

    def wave_from(slit_x):
        """The wave sent from the point ``slit_x`` of a slit to the screen point."""
        r = Vector(slit_x, 0, 0).distance(screen_point)
        return Complex.exp_i(k * r) * (1 / r)

    total = Complex(0, 0)
    for left_edge, right_edge in params.open_slits():
        total = total + trapezoid(wave_from, left_edge, right_edge, params.slit_samples)
    return total


def intensity_pattern(params):
    """Return the brightness at every screen point, scaled so the brightest is 1.

    The i-th value belongs to the i-th position of ``screen_positions(params)``.

    Args:
        params: The simulation settings.

    Returns:
        A list of floats between 0 and 1.

    Raises:
        TypeError: If ``params`` is not a SimulationParameters object.
    """
    intensities = []
    for x in screen_positions(params):
        intensities.append(wave_at(params, x).modulus_squared())

    brightest = max(intensities)
    scaled = []
    for value in intensities:
        scaled.append(value / brightest)
    return scaled
