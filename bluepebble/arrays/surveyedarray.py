"""Defines a surveyed array: sensors at measured positions, such as a seabed line array."""

from datetime import datetime

import numpy as np
from stonesoup.base import Property
from stonesoup.types.state import State

from .base import FloatArray, PlatformState, RigidArray

# Below this horizontal length, the line between the end sensors is too near vertical to
# give the array an axis.
_MIN_AXIS_LENGTH_M = 1e-9


class SurveyedArray(RigidArray):
    """An array with sensors at measured positions, such as a bowed seabed line array.

    Mount it with the platform's ``add_sensor``. The array axis defaults to the direction
    from the last sensor towards sensor 0. On a fixed platform,
    :meth:`get_platform_state_at` answers for any timestamp, so a recording can be
    beamformed against it without moving the platform.
    """

    sensor_offsets_m: FloatArray = Property(
        doc="Sensor positions, shape (3, num_sensors), relative to the mounting point in the "
        "array frame (+z up). On a fixed, unrotated platform these are east, north and height.",
    )
    axis_azimuth_rad: float | None = Property(
        default=None,
        doc="Azimuth of the array axis in the array frame, in radians anticlockwise from +x. "
        "Defaults to the horizontal direction from the last sensor towards sensor 0.",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the array from its surveyed sensor positions.

        Parameters
        ----------
        *args : tuple
            Positional arguments passed to the superclass.
        **kwargs : dict
            Keyword arguments passed to the superclass.

        Raises
        ------
        ValueError
            If ``sensor_offsets_m`` is not of shape ``(3, num_sensors)`` with at least one
            sensor, or holds non-finite values.

        """
        super().__init__(*args, **kwargs)
        offsets = np.array(self.sensor_offsets_m, dtype=np.float64)
        if offsets.ndim != 2 or offsets.shape[0] != 3 or offsets.shape[1] < 1:
            raise ValueError(
                f"sensor_offsets_m must have shape (3, num_sensors), got {offsets.shape}."
            )
        if not np.all(np.isfinite(offsets)):
            raise ValueError("sensor_offsets_m must be finite.")
        self._local_offsets = offsets
        self._local_axis = self._axis(offsets)

    def _axis(self, offsets: FloatArray) -> FloatArray | None:
        """Return the unit axis, shape ``(3, 1)``, or None if the array has no horizontal line."""
        if self.axis_azimuth_rad is not None:
            azimuth = float(self.axis_azimuth_rad)
            return np.array([[np.cos(azimuth)], [np.sin(azimuth)], [0.0]])
        delta = offsets[:2, 0] - offsets[:2, -1]
        length = float(np.hypot(delta[0], delta[1]))
        if length < _MIN_AXIS_LENGTH_M:
            return None
        return np.array([[delta[0] / length], [delta[1] / length], [0.0]])

    def get_platform_state_at(self, timestamp: datetime) -> PlatformState | None:
        """Return the platform and array state at ``timestamp``.

        Parameters
        ----------
        timestamp : datetime
            The timestamp to query.

        Returns
        -------
        PlatformState or None
            On a fixed platform, the fixed geometry stamped with ``timestamp``. On a moving
            platform, the state if the platform has been moved to ``timestamp``, otherwise
            ``None``.

        """
        if self._velocity_mapping is not None:
            return super().get_platform_state_at(timestamp)
        state = State.from_state(self._controller.state, timestamp=timestamp)
        return PlatformState(
            timestamp=timestamp, host=self._host_state(state), array=self._array_state(state)
        )

    @property
    def platform_history(self) -> list[PlatformState]:
        """The platform and array state at each of the platform's recorded states.

        For a fixed platform this is normally its one initial state, which is all that
        :func:`~bluepebble.plotter.plot_world` needs to mark where it is.
        """
        return [
            PlatformState(
                timestamp=state.timestamp,
                host=self._host_state(state),
                array=self._array_state(state),
            )
            for state in self._controller.states
        ]
