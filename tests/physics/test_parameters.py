"""Tests for physics.parameters."""

import math

import pytest

from physics.parameters import MAX_SCREEN_POINTS, MAX_SLIT_SAMPLES, SimulationParameters


class TestDefaults:
    def test_defaults_are_valid(self):
        p = SimulationParameters()
        assert p.wavelength == 550e-9
        assert p.screen_points == 401
        assert p.both_slits_open is True

    def test_wavenumber(self):
        p = SimulationParameters(wavelength=1.0)
        assert math.isclose(p.wavenumber(), 2 * math.pi)


class TestOpenSlits:
    def test_two_slits_symmetric_around_centre(self):
        p = SimulationParameters(slit_width=2.0, slit_separation=10.0)
        assert p.open_slits() == [(-6.0, -4.0), (4.0, 6.0)]

    def test_one_slit_is_the_left_one(self):
        p = SimulationParameters(slit_width=2.0, slit_separation=10.0, both_slits_open=False)
        assert p.open_slits() == [(-6.0, -4.0)]


class TestValidation:
    NUMBER_FIELDS = [
        "wavelength",
        "slit_width",
        "slit_separation",
        "screen_distance",
        "screen_half_width",
    ]

    @pytest.mark.parametrize("field", NUMBER_FIELDS)
    @pytest.mark.parametrize("bad", ["1", None, True])
    def test_numbers_reject_wrong_type(self, field, bad):
        with pytest.raises(TypeError):
            SimulationParameters(**{field: bad})

    @pytest.mark.parametrize("field", NUMBER_FIELDS)
    @pytest.mark.parametrize("bad", [0, -1e-6, math.nan, math.inf])
    def test_numbers_reject_bad_values(self, field, bad):
        with pytest.raises(ValueError):
            SimulationParameters(**{field: bad})

    @pytest.mark.parametrize("field", ["screen_points", "slit_samples"])
    @pytest.mark.parametrize("bad", [10.0, "10", None, True])
    def test_counts_reject_wrong_type(self, field, bad):
        with pytest.raises(TypeError):
            SimulationParameters(**{field: bad})

    @pytest.mark.parametrize("bad", [1, 0, -5, MAX_SCREEN_POINTS + 1])
    def test_screen_points_range(self, bad):
        with pytest.raises(ValueError):
            SimulationParameters(screen_points=bad)

    @pytest.mark.parametrize("bad", [0, -1, MAX_SLIT_SAMPLES + 1])
    def test_slit_samples_range(self, bad):
        with pytest.raises(ValueError):
            SimulationParameters(slit_samples=bad)

    def test_range_limits_are_allowed(self):
        SimulationParameters(screen_points=2, slit_samples=1)
        SimulationParameters(screen_points=MAX_SCREEN_POINTS, slit_samples=MAX_SLIT_SAMPLES)

    @pytest.mark.parametrize("bad", [1, "yes", None])
    def test_both_slits_open_must_be_bool(self, bad):
        with pytest.raises(TypeError):
            SimulationParameters(both_slits_open=bad)

    @pytest.mark.parametrize("width", [100e-6, 150e-6])
    def test_overlapping_slits_rejected(self, width):
        with pytest.raises(ValueError):
            SimulationParameters(slit_width=width, slit_separation=100e-6)
