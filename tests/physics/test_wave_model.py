"""Tests for physics.wave_model.

Besides checking the code, these tests check the physics: the computed
pattern must match the textbook double-slit formula, the dark and bright
fringes must be where theory puts them, and closing one slit must remove
the interference stripes.
"""

import math

import pytest

from mathlib.complex import Complex
from physics.parameters import SimulationParameters
from physics.wave_model import intensity_pattern, screen_positions, wave_at

# Default setup: green light, 20 um slits, 100 um apart, screen 1 m away.
TWO_SLITS = SimulationParameters()
ONE_SLIT = SimulationParameters(both_slits_open=False)

# Where theory puts the first dark and bright fringes next to the centre.
FIRST_DARK_X = TWO_SLITS.wavelength * TWO_SLITS.screen_distance / (2 * TWO_SLITS.slit_separation)
FIRST_BRIGHT_X = 2 * FIRST_DARK_X


def textbook_intensity(params, x):
    """The far-field double-slit formula, normalized to 1 at the centre.

        I(x) = cos^2(pi * d * x / (lambda * L)) * sinc^2(pi * a * x / (lambda * L))

    The cos^2 part is the two-slit interference, the sinc^2 part is the
    single-slit envelope.
    """
    scale = params.wavelength * params.screen_distance
    beta = math.pi * params.slit_width * x / scale
    envelope = 1.0 if beta == 0 else (math.sin(beta) / beta) ** 2
    fringes = math.cos(math.pi * params.slit_separation * x / scale) ** 2
    return fringes * envelope


def brightness_at(params, x):
    """Brightness at x, relative to the brightness at the centre of the screen."""
    return wave_at(params, x).modulus_squared() / wave_at(params, 0.0).modulus_squared()


# --------------------------------------------------------------------- #
# screen_positions
# --------------------------------------------------------------------- #
class TestScreenPositions:
    def test_count_and_ends(self):
        p = SimulationParameters(screen_half_width=0.01, screen_points=5)
        xs = screen_positions(p)
        assert len(xs) == 5
        assert math.isclose(xs[0], -0.01)
        assert math.isclose(xs[-1], 0.01)

    def test_evenly_spaced(self):
        xs = screen_positions(SimulationParameters(screen_half_width=1.0, screen_points=5))
        assert xs == pytest.approx([-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_two_points_are_the_ends(self):
        xs = screen_positions(SimulationParameters(screen_half_width=1.0, screen_points=2))
        assert xs == pytest.approx([-1.0, 1.0])


# --------------------------------------------------------------------- #
# wave_at
# --------------------------------------------------------------------- #
class TestWaveAt:
    def test_returns_complex(self):
        assert isinstance(wave_at(TWO_SLITS, 0.0), Complex)

    def test_centre_is_bright(self):
        assert wave_at(TWO_SLITS, 0.0).modulus() > 0

    def test_first_dark_fringe_is_dark(self):
        assert brightness_at(TWO_SLITS, FIRST_DARK_X) < 0.01

    def test_first_bright_fringe_is_bright(self):
        # Slightly below 1 because the single-slit envelope dims it a little.
        assert brightness_at(TWO_SLITS, FIRST_BRIGHT_X) > 0.8

    def test_one_slit_has_no_dark_fringe_there(self):
        # Close one slit and the stripes disappear: the same point is now bright.
        assert brightness_at(ONE_SLIT, FIRST_DARK_X) > 0.9

    def test_two_slits_are_brighter_than_one_at_centre(self):
        # In step, two equal waves give twice the amplitude: four times the intensity.
        ratio = wave_at(TWO_SLITS, 0.0).modulus_squared() / wave_at(ONE_SLIT, 0.0).modulus_squared()
        assert math.isclose(ratio, 4.0, rel_tol=0.01)

    @pytest.mark.parametrize("bad", [None, "params", 3])
    def test_rejects_bad_params(self, bad):
        with pytest.raises(TypeError):
            wave_at(bad, 0.0)

    def test_rejects_bad_position(self):
        with pytest.raises(TypeError):
            wave_at(TWO_SLITS, "0")
        with pytest.raises(ValueError):
            wave_at(TWO_SLITS, math.nan)


# --------------------------------------------------------------------- #
# intensity_pattern
# --------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def pattern():
    """The default two-slit pattern, computed once and shared by the tests below."""
    return intensity_pattern(TWO_SLITS)


class TestIntensityPattern:
    def test_one_value_per_screen_point(self, pattern):
        assert len(pattern) == TWO_SLITS.screen_points

    def test_values_between_0_and_1(self, pattern):
        assert all(0.0 <= value <= 1.0 for value in pattern)
        assert max(pattern) == 1.0

    def test_brightest_point_is_the_centre(self, pattern):
        centre = TWO_SLITS.screen_points // 2
        assert pattern[centre] == 1.0

    def test_symmetric(self, pattern):
        for left, right in zip(pattern, reversed(pattern)):
            assert math.isclose(left, right, abs_tol=1e-9)

    def test_matches_textbook_formula(self, pattern):
        for x, value in zip(screen_positions(TWO_SLITS), pattern):
            assert math.isclose(value, textbook_intensity(TWO_SLITS, x), abs_tol=0.01)

    def test_rejects_bad_params(self):
        with pytest.raises(TypeError):
            intensity_pattern(None)
