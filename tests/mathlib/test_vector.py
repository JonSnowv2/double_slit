"""Tests for mathlib.vector.Vector."""

import math

import pytest

from mathlib.vector import Vector

X, Y, Z = Vector(1, 0, 0), Vector(0, 1, 0), Vector(0, 0, 1)


# --------------------------------------------------------------------- #
# Construction and validation
# --------------------------------------------------------------------- #
class TestConstruction:
    def test_default_is_zero(self):
        assert Vector() == Vector.zero() == Vector(0, 0, 0)

    def test_properties(self):
        v = Vector(1, 2, 3)
        assert (v.x, v.y, v.z) == (1.0, 2.0, 3.0)
        assert all(isinstance(c, float) for c in (v.x, v.y, v.z))

    @pytest.mark.parametrize("bad", ["1", None, [1], True])
    def test_rejects_non_real(self, bad):
        for args in ((bad, 0, 0), (0, bad, 0), (0, 0, bad)):
            with pytest.raises(TypeError):
                Vector(*args)

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite(self, bad):
        with pytest.raises(ValueError):
            Vector(bad, 0, 0)

    def test_immutable(self):
        v = Vector(1, 2, 3)
        with pytest.raises(AttributeError):
            v.x = 5
        with pytest.raises(AttributeError):
            v.extra = 5


# --------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------- #
class TestOperators:
    def test_add_sub_neg(self):
        a, b = Vector(1, 2, 3), Vector(4, 5, 6)
        assert a + b == Vector(5, 7, 9)
        assert b - a == Vector(3, 3, 3)
        assert -a == Vector(-1, -2, -3)

    def test_scalar_mul_both_sides(self):
        v = Vector(1, -2, 3)
        assert v * 2 == Vector(2, -4, 6)
        assert 2 * v == Vector(2, -4, 6)
        assert v * 0.5 == Vector(0.5, -1, 1.5)

    def test_div(self):
        assert Vector(2, 4, 6) / 2 == Vector(1, 2, 3)

    def test_div_by_zero(self):
        with pytest.raises(ZeroDivisionError):
            Vector(1, 1, 1) / 0

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_non_finite_scalar(self, bad):
        with pytest.raises(ValueError):
            Vector(1, 1, 1) * bad
        with pytest.raises(ValueError):
            Vector(1, 1, 1) / bad

    @pytest.mark.parametrize("bad", ["x", None, [1], True, 3])
    def test_add_sub_reject_non_vectors(self, bad):
        v = Vector(1, 1, 1)
        for op in (lambda: v + bad, lambda: bad + v, lambda: v - bad, lambda: bad - v):
            with pytest.raises(TypeError):
                op()

    @pytest.mark.parametrize("bad", ["x", None, [1], True, Vector(1, 1, 1)])
    def test_mul_div_reject_non_scalars(self, bad):
        v = Vector(1, 1, 1)
        for op in (lambda: v * bad, lambda: bad * v, lambda: v / bad):
            with pytest.raises(TypeError):
                op()


# --------------------------------------------------------------------- #
# Products, norms, distance
# --------------------------------------------------------------------- #
class TestProducts:
    def test_dot(self):
        assert Vector(1, 2, 3).dot(Vector(4, 5, 6)) == 32.0

    def test_perpendicular_dot_is_zero(self):
        assert X.dot(Y) == 0.0

    def test_unit_cross_products(self):
        assert X.cross(Y) == Z
        assert Y.cross(Z) == X
        assert Z.cross(X) == Y

    def test_cross_is_anticommutative(self):
        a, b = Vector(1, 2, 3), Vector(-4, 0.5, 2)
        assert a.cross(b) == -(b.cross(a))

    def test_cross_is_perpendicular_to_inputs(self):
        a, b = Vector(1, 2, 3), Vector(-4, 0.5, 2)
        c = a.cross(b)
        assert math.isclose(a.dot(c), 0.0, abs_tol=1e-12)
        assert math.isclose(b.dot(c), 0.0, abs_tol=1e-12)

    def test_parallel_cross_is_zero(self):
        a = Vector(1, 2, 3)
        assert a.cross(a * 2) == Vector.zero()

    @pytest.mark.parametrize("method", ["dot", "cross", "distance"])
    @pytest.mark.parametrize("bad", ["x", None, 3, (1, 2, 3)])
    def test_methods_reject_non_vectors(self, method, bad):
        with pytest.raises(TypeError):
            getattr(Vector(1, 1, 1), method)(bad)


class TestNorms:
    def test_norm(self):
        v = Vector(2, 3, 6)
        assert v.norm_squared() == 49.0
        assert v.norm() == 7.0

    def test_normalize_has_unit_norm(self):
        n = Vector(3, -4, 12).normalize()
        assert math.isclose(n.norm(), 1.0)

    def test_normalize_keeps_direction(self):
        assert Vector(0, 0, 5).normalize() == Z

    def test_normalize_zero_raises(self):
        with pytest.raises(ValueError):
            Vector.zero().normalize()

    def test_distance(self):
        assert Vector(0, 0, 0).distance(Vector(3, 4, 0)) == 5.0
        assert Vector(1, 1, 1).distance(Vector(1, 1, 1)) == 0.0

    def test_distance_is_symmetric(self):
        a, b = Vector(1, 2, 3), Vector(-1, 5, 0)
        assert a.distance(b) == b.distance(a)


# --------------------------------------------------------------------- #
# Comparison and display
# --------------------------------------------------------------------- #
class TestComparisonAndDisplay:
    def test_eq_with_other_types_is_false(self):
        v = Vector(1, 2, 3)
        assert v != None  # noqa: E711
        assert v != "a"
        assert v not in [1, "a", None]

    def test_hash_consistent_with_eq(self):
        assert hash(Vector(1, 2, 3)) == hash(Vector(1, 2, 3))
        assert len({Vector(1, 2, 3), Vector(1, 2, 3), Vector(3, 2, 1)}) == 2

    def test_is_close(self):
        a = Vector(1, 1, 1)
        assert a.is_close(Vector(1, 1, 1 + 1e-12))
        assert not a.is_close(Vector(1, 1, 1.1))
        assert a.is_close(Vector(1, 1, 1.1), tol=0.2)

    def test_is_close_validation(self):
        a = Vector(1, 1, 1)
        with pytest.raises(TypeError):
            a.is_close((1, 1, 1))
        with pytest.raises(TypeError):
            a.is_close(a, tol="0.1")
        with pytest.raises(ValueError):
            a.is_close(a, tol=-1)
        with pytest.raises(ValueError):
            a.is_close(a, tol=math.nan)

    def test_repr_and_str(self):
        assert repr(Vector(1, 2, 3)) == "Vector(1.0,2.0,3.0)"
        assert str(Vector(1, 2, 3)) == "(1.0,2.0,3.0)"
