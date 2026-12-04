"""Tests for the local tangent frame and bearing-convention conversions."""

import numpy as np
import pytest

from bluepebble.platform import (
    LocalTangentFrame,
    compass_to_math_azimuth_rad,
    math_azimuth_to_compass_deg,
)

# SWellEx-96 HLA North, element 1.
ORIGIN_LAT = 32.0 + 39.24 / 60.0
ORIGIN_LON = -(117.0 + 21.72 / 60.0)


@pytest.fixture
def frame():
    """Return a tangent frame about the SWellEx-96 HLA North."""
    return LocalTangentFrame(origin_lat_deg=ORIGIN_LAT, origin_lon_deg=ORIGIN_LON)


class TestAngleConventions:
    """Conversion between compass bearings and steering-grid azimuths."""

    @pytest.mark.parametrize(
        ("compass", "azimuth_deg"),
        [(0.0, 90.0), (90.0, 0.0), (180.0, -90.0), (270.0, -180.0)],
    )
    def test_compass_maps_to_math_azimuth(self, compass, azimuth_deg):
        """North is +y, east is +x, so azimuth = 90 - compass, wrapped to [-pi, pi)."""
        assert np.rad2deg(compass_to_math_azimuth_rad(compass)) == pytest.approx(azimuth_deg)

    def test_round_trip_is_the_identity(self):
        """Converting there and back recovers the original bearing."""
        bearings = np.arange(0.0, 360.0, 7.0)
        recovered = math_azimuth_to_compass_deg(compass_to_math_azimuth_rad(bearings))
        assert np.allclose(recovered, bearings)

    def test_output_is_wrapped(self):
        """Azimuths come back in [-pi, pi) and bearings in [0, 360)."""
        azimuths = compass_to_math_azimuth_rad(np.arange(0.0, 720.0, 13.0))
        assert np.all(azimuths >= -np.pi) and np.all(azimuths < np.pi)
        bearings = math_azimuth_to_compass_deg(np.linspace(-4 * np.pi, 4 * np.pi, 50))
        assert np.all(bearings >= 0.0) and np.all(bearings < 360.0)

    def test_scalars_stay_scalars(self):
        """A scalar in gives a plain float out."""
        assert isinstance(compass_to_math_azimuth_rad(45.0), float)
        assert isinstance(math_azimuth_to_compass_deg(0.5), float)


class TestLocalTangentFrame:
    """Geodetic to local-metres conversion."""

    def test_origin_maps_to_zero(self, frame):
        """The frame origin is the local origin."""
        east, north = frame.to_local(ORIGIN_LAT, ORIGIN_LON)
        assert float(east) == pytest.approx(0.0, abs=1e-9)
        assert float(north) == pytest.approx(0.0, abs=1e-9)

    def test_round_trip_recovers_the_position(self, frame):
        """Converting to local metres and back is lossless."""
        lat, lon = frame.to_geodetic(*frame.to_local(32.63, -117.35))
        assert float(lat) == pytest.approx(32.63, abs=1e-9)
        assert float(lon) == pytest.approx(-117.35, abs=1e-9)

    def test_one_minute_of_latitude_is_a_nautical_mile(self, frame):
        """A minute of latitude spans about 1852 m, as it must."""
        _, north = frame.to_local(ORIGIN_LAT + 1.0 / 60.0, ORIGIN_LON)
        assert float(north) == pytest.approx(1852.0, rel=0.005)

    def test_longitude_degrees_shrink_with_latitude(self, frame):
        """Away from the equator a degree of longitude is shorter than one of latitude."""
        east, _ = frame.to_local(ORIGIN_LAT, ORIGIN_LON + 1.0)
        _, north = frame.to_local(ORIGIN_LAT + 1.0, ORIGIN_LON)
        assert float(east) < float(north)
        ratio = float(east) / float(north)
        assert ratio == pytest.approx(np.cos(np.deg2rad(ORIGIN_LAT)), rel=0.01)

    def test_arrays_convert_elementwise(self, frame):
        """Vectorised input returns vectorised output."""
        east, north = frame.to_local(np.array([32.64, 32.65]), np.array([-117.36, -117.35]))
        assert east.shape == (2,)
        assert north.shape == (2,)
