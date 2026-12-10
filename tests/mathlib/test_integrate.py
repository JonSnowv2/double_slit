"""Tests for mathlib.integrate."""

import math

import pytest

from mathlib.complex import Complex
from mathlib.integrate import trapezoid


class TestExactCases:
    """The trapezoid rule is exact for straight lines."""

    def test_constant(self):
        assert math.isclose(trapezoid(lambda x: 3.0, 0, 2, 1), 6.0)

    def test_linear(self):
        assert math.isclose(trapezoid(lambda x: x, 0, 1, 1), 0.5)

    def test_linear_with_many_steps(self):
        assert math.isclose(trapezoid(lambda x: 2 * x + 1, -1, 3, 50), 12.0)


class TestApproximations:
    def test_quadratic_converges(self):
        # integral of x^2 from 0 to 1 is 1/3
        assert math.isclose(trapezoid(lambda x: x * x, 0, 1, 1000), 1 / 3, rel_tol=1e-6)

    def test_sine_over_half_period(self):
        assert math.isclose(trapezoid(math.sin, 0, math.pi, 1000), 2.0, rel_tol=1e-5)

    def test_error_shrinks_about_four_times_when_n_doubles(self):
        exact = 1 / 3
        e1 = abs(trapezoid(lambda x: x * x, 0, 1, 10) - exact)
        e2 = abs(trapezoid(lambda x: x * x, 0, 1, 20) - exact)
        assert 3.5 < e1 / e2 < 4.5


class TestIntervalEdgeCases:
    def test_empty_interval_is_zero(self):
        assert trapezoid(lambda x: x * x, 2, 2, 10) == 0.0

    def test_reversed_interval_negates(self):
        forward = trapezoid(lambda x: x * x, 0, 1, 100)
        backward = trapezoid(lambda x: x * x, 1, 0, 100)
        assert math.isclose(backward, -forward)

    def test_default_steps(self):
        assert math.isclose(trapezoid(lambda x: x, 0, 1), 0.5)


class TestComplexIntegrand:
    def test_complex_linear(self):
        # integral of (x + 2xi) from 0 to 1 = 0.5 + 1i
        result = trapezoid(lambda x: Complex(x, 2 * x), 0, 1, 10)
        assert result.is_close(Complex(0.5, 1.0))

    def test_full_turn_of_phase_cancels(self):
        # Waves with phases spread evenly over a full cycle cancel out:
        # integral of e^(i*theta) over [0, 2*pi] is 0.
        result = trapezoid(Complex.exp_i, 0, 2 * math.pi, 1000)
        assert result.is_close(Complex(0, 0), tol=1e-9)


class TestValidation:
    @pytest.mark.parametrize("bad", [None, 3, "f"])
    def test_rejects_non_callable(self, bad):
        with pytest.raises(TypeError):
            trapezoid(bad, 0, 1)

    @pytest.mark.parametrize("bad", ["0", None, True])
    def test_rejects_non_real_bounds(self, bad):
        with pytest.raises(TypeError):
            trapezoid(math.sin, bad, 1)
        with pytest.raises(TypeError):
            trapezoid(math.sin, 0, bad)

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_rejects_non_finite_bounds(self, bad):
        with pytest.raises(ValueError):
            trapezoid(math.sin, 0, bad)

    @pytest.mark.parametrize("bad", [1.0, "10", True, None])
    def test_rejects_non_int_steps(self, bad):
        with pytest.raises(TypeError):
            trapezoid(math.sin, 0, 1, bad)

    @pytest.mark.parametrize("bad", [0, -5])
    def test_rejects_too_few_steps(self, bad):
        with pytest.raises(ValueError):
            trapezoid(math.sin, 0, 1, bad)
