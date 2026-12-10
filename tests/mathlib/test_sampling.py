"""Tests for mathlib.sampling."""

import math

import pytest

from mathlib.sampling import DiscreteSampler, build_cdf, find_segment


# --------------------------------------------------------------------- #
# build_cdf
# --------------------------------------------------------------------- #
class TestBuildCdf:
    def test_basic(self):
        assert build_cdf([1, 1, 2]) == [0.25, 0.5, 1.0]

    def test_accepts_tuple(self):
        assert build_cdf((1, 3)) == [0.25, 1.0]

    def test_single_weight(self):
        assert build_cdf([5]) == [1.0]

    def test_ends_exactly_at_one(self):
        cdf = build_cdf([0.1] * 10)  # 0.1 * 10 drifts in floating point
        assert cdf[-1] == 1.0

    def test_is_non_decreasing(self):
        cdf = build_cdf([3, 0, 1, 0, 0, 2])
        assert all(a <= b for a, b in zip(cdf, cdf[1:]))

    def test_zero_weight_adds_nothing(self):
        assert build_cdf([1, 0, 1]) == [0.5, 0.5, 1.0]

    @pytest.mark.parametrize("bad", [None, "abc", 5, {1, 2}])
    def test_rejects_non_sequence(self, bad):
        with pytest.raises(TypeError):
            build_cdf(bad)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            build_cdf([])

    @pytest.mark.parametrize("bad", ["1", None, True])
    def test_rejects_non_real_entries(self, bad):
        with pytest.raises(TypeError):
            build_cdf([1, bad])

    @pytest.mark.parametrize("bad", [-1, math.nan, math.inf])
    def test_rejects_bad_values(self, bad):
        with pytest.raises(ValueError):
            build_cdf([1, bad])

    def test_rejects_all_zero(self):
        with pytest.raises(ValueError):
            build_cdf([0, 0, 0])


# --------------------------------------------------------------------- #
# find_segment (binary search)
# --------------------------------------------------------------------- #
class TestFindSegment:
    CDF = [0.25, 0.5, 1.0]

    @pytest.mark.parametrize(
        "u, expected",
        [(0.0, 0), (0.1, 0), (0.25, 1), (0.3, 1), (0.5, 2), (0.99, 2)],
    )
    def test_segments(self, u, expected):
        assert find_segment(self.CDF, u) == expected

    def test_skips_zero_weight_segments(self):
        cdf = build_cdf([1, 0, 0, 1])  # [0.5, 0.5, 0.5, 1.0]
        assert find_segment(cdf, 0.5) == 3
        assert find_segment(cdf, 0.49) == 0

    def test_single_segment(self):
        assert find_segment([1.0], 0.7) == 0

    def test_rejects_empty_cdf(self):
        with pytest.raises(ValueError):
            find_segment([], 0.5)

    @pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
    def test_rejects_u_out_of_range(self, bad):
        with pytest.raises(ValueError):
            find_segment(self.CDF, bad)

    def test_rejects_non_real_u(self):
        with pytest.raises(TypeError):
            find_segment(self.CDF, "0.5")


# --------------------------------------------------------------------- #
# DiscreteSampler
# --------------------------------------------------------------------- #
class TestDiscreteSampler:
    def test_size(self):
        assert DiscreteSampler([1, 2, 3]).size == 3

    def test_samples_are_valid_indices(self):
        s = DiscreteSampler([1, 2, 3], seed=0)
        assert all(0 <= i < 3 for i in s.sample_many(500))

    def test_zero_weight_never_sampled(self):
        s = DiscreteSampler([1, 0, 1, 0], seed=1)
        assert set(s.sample_many(2000)) <= {0, 2}

    def test_frequencies_match_weights(self):
        s = DiscreteSampler([1, 2, 7], seed=2)
        draws = s.sample_many(20000)
        for index, expected in enumerate([0.1, 0.2, 0.7]):
            freq = draws.count(index) / len(draws)
            assert abs(freq - expected) < 0.02

    def test_same_seed_same_results(self):
        a = DiscreteSampler([1, 2, 3], seed=7).sample_many(50)
        b = DiscreteSampler([1, 2, 3], seed=7).sample_many(50)
        assert a == b

    def test_sample_many_zero(self):
        assert DiscreteSampler([1]).sample_many(0) == []

    @pytest.mark.parametrize("bad", ["1", 1.5, True])
    def test_rejects_bad_seed(self, bad):
        with pytest.raises(TypeError):
            DiscreteSampler([1, 2], seed=bad)

    def test_rejects_bad_weights(self):
        with pytest.raises(ValueError):
            DiscreteSampler([])

    @pytest.mark.parametrize("bad", ["3", 2.0, None, True])
    def test_sample_many_rejects_non_int(self, bad):
        with pytest.raises(TypeError):
            DiscreteSampler([1]).sample_many(bad)

    def test_sample_many_rejects_negative(self):
        with pytest.raises(ValueError):
            DiscreteSampler([1]).sample_many(-1)
