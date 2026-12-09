"""A local tangent-plane frame and conversions between bearing conventions.

:class:`LocalTangentFrame` converts latitude and longitude to local ``x`` east and ``y``
north about a fixed origin. Compass bearings (degrees clockwise from north) convert to and
from mathematical azimuth (radians anticlockwise from east).
"""

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from stonesoup.base import Base, Property

FloatArray: TypeAlias = NDArray[np.floating[Any]]

# WGS84 ellipsoid.
_WGS84_SEMI_MAJOR_M = 6378137.0
_WGS84_FLATTENING = 1.0 / 298.257223563
_WGS84_ECC_SQ = _WGS84_FLATTENING * (2.0 - _WGS84_FLATTENING)


def compass_to_math_azimuth_rad(compass_deg: FloatArray | float) -> FloatArray | float:
    """Convert a compass bearing to the azimuth convention the steering grid uses.

    Compass bearings run clockwise from north; the steering grid runs anticlockwise
    from east, which in an east/north frame means ``azimuth = 90 deg - compass``.

    Parameters
    ----------
    compass_deg : numpy.ndarray or float
        Bearing in degrees clockwise from north.

    Returns
    -------
    numpy.ndarray or float
        Azimuth in radians anticlockwise from east, wrapped to ``[-pi, pi)``.

    """
    azimuth = np.deg2rad(90.0 - np.asarray(compass_deg, dtype=np.float64))
    wrapped = (azimuth + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.isscalar(compass_deg) else wrapped


def math_azimuth_to_compass_deg(azimuth_rad: FloatArray | float) -> FloatArray | float:
    """Convert a steering-grid azimuth back to a compass bearing.

    Parameters
    ----------
    azimuth_rad : numpy.ndarray or float
        Azimuth in radians anticlockwise from east.

    Returns
    -------
    numpy.ndarray or float
        Bearing in degrees clockwise from north, wrapped to ``[0, 360)``.

    """
    compass = (90.0 - np.rad2deg(np.asarray(azimuth_rad, dtype=np.float64))) % 360.0
    return float(compass) if np.isscalar(azimuth_rad) else compass


class LocalTangentFrame(Base):
    """A local east/north tangent plane about a fixed geodetic origin.

    Uses the WGS84 meridional and prime-vertical radii of curvature evaluated at the
    origin latitude. Over the few kilometres a single sonar run spans this is accurate to
    well under a metre, far below the resolution of any of the inputs.

    Parameters
    ----------
    origin_lat_deg, origin_lon_deg : float
        Geodetic origin of the frame, in degrees.

    """

    origin_lat_deg: float = Property(doc="Latitude of the frame origin, in degrees")
    origin_lon_deg: float = Property(doc="Longitude of the frame origin, in degrees")

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Precompute the radii of curvature at the origin latitude."""
        super().__init__(*args, **kwargs)
        sin_lat = np.sin(np.deg2rad(self.origin_lat_deg))
        denominator = 1.0 - _WGS84_ECC_SQ * sin_lat**2
        meridional = _WGS84_SEMI_MAJOR_M * (1.0 - _WGS84_ECC_SQ) / denominator**1.5
        prime_vertical = _WGS84_SEMI_MAJOR_M / np.sqrt(denominator)
        self._metres_per_deg_north = float(np.deg2rad(1.0) * meridional)
        self._metres_per_deg_east = float(
            np.deg2rad(1.0) * prime_vertical * np.cos(np.deg2rad(self.origin_lat_deg))
        )

    def to_local(
        self,
        lat_deg: FloatArray | float,
        lon_deg: FloatArray | float,
    ) -> tuple[FloatArray, FloatArray]:
        """Convert geodetic coordinates to local east/north metres.

        Parameters
        ----------
        lat_deg, lon_deg : numpy.ndarray or float
            Geodetic position in degrees.

        Returns
        -------
        tuple of numpy.ndarray
            ``(east_m, north_m)`` relative to the frame origin.

        """
        east = (np.asarray(lon_deg, dtype=np.float64) - self.origin_lon_deg) * (
            self._metres_per_deg_east
        )
        north = (np.asarray(lat_deg, dtype=np.float64) - self.origin_lat_deg) * (
            self._metres_per_deg_north
        )
        return east, north

    def to_geodetic(
        self,
        east_m: FloatArray | float,
        north_m: FloatArray | float,
    ) -> tuple[FloatArray, FloatArray]:
        """Convert local east/north metres back to geodetic coordinates.

        Parameters
        ----------
        east_m, north_m : numpy.ndarray or float
            Position relative to the frame origin, in metres.

        Returns
        -------
        tuple of numpy.ndarray
            ``(lat_deg, lon_deg)``.

        """
        lat = np.asarray(north_m, dtype=np.float64) / self._metres_per_deg_north
        lon = np.asarray(east_m, dtype=np.float64) / self._metres_per_deg_east
        return lat + self.origin_lat_deg, lon + self.origin_lon_deg
