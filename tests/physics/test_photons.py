"""Tests for physics.photons."""

import pytest

from physics.parameters import SimulationParameters
from physics.photons import PhotonSource
from physics.wave_model import intensity_pattern, screen_positions


class TestFiring:
    def test_fire_lands_on_a_screen_position(self):
        positions = [-1.0, 0.0, 1.0]
        source = PhotonSource(positions, [1, 1, 1], seed=0)
        assert source.fire() in positions

    def test_dark_point_never_hit(self):
        source = PhotonSource([-1.0, 0.0, 1.0], [1, 0, 1], seed=0)
        assert 0.0 not in source.fire_many(1000)

    def test_bright_point_hit_more_often(self):
        source = PhotonSource([-1.0, 1.0], [1, 9], seed=0)
        hits = source.fire_many(5000)
        assert hits.count(1.0) > 4 * hits.count(-1.0)

    def test_fire_many_count(self):
        source = PhotonSource([0.0], [1], seed=0)
        assert source.fire_many(7) == [0.0] * 7
        assert source.fire_many(0) == []

    def test_same_seed_same_hits(self):
        a = PhotonSource([1.0, 2.0, 3.0], [1, 2, 3], seed=5).fire_many(30)
        b = PhotonSource([1.0, 2.0, 3.0], [1, 2, 3], seed=5).fire_many(30)
        assert a == b

    def test_accepts_tuples(self):
        assert PhotonSource((1.0,), (1,)).fire() == 1.0


class TestWithRealPattern:
    def test_photons_avoid_dark_fringes(self):
        # Photons fired one by one rebuild the wave pattern: almost none land
        # near the first dark fringe, many land near the bright centre.
        params = SimulationParameters(screen_points=201)
        positions = screen_positions(params)
        source = PhotonSource(positions, intensity_pattern(params), seed=3)
        hits = source.fire_many(5000)

        dark_x = params.wavelength * params.screen_distance / (2 * params.slit_separation)
        window = 0.0003  # 0.3 mm around each point
        near_dark = sum(1 for x in hits if abs(x - dark_x) < window)
        near_centre = sum(1 for x in hits if abs(x) < window)
        assert near_centre > 10 * near_dark


class TestValidation:
    @pytest.mark.parametrize("bad", [None, "abc", 5])
    def test_rejects_bad_positions(self, bad):
        with pytest.raises(TypeError):
            PhotonSource(bad, [1, 1])

    @pytest.mark.parametrize("bad", [None, "abc", 5])
    def test_rejects_bad_intensities(self, bad):
        with pytest.raises(TypeError):
            PhotonSource([1.0, 2.0], bad)

    def test_rejects_different_lengths(self):
        with pytest.raises(ValueError):
            PhotonSource([1.0, 2.0], [1])

    def test_rejects_all_dark(self):
        with pytest.raises(ValueError):
            PhotonSource([1.0, 2.0], [0, 0])

    def test_rejects_bad_count(self):
        source = PhotonSource([1.0], [1])
        with pytest.raises(TypeError):
            source.fire_many("3")
        with pytest.raises(ValueError):
            source.fire_many(-1)
