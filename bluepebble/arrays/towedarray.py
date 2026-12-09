"""Defines a towed array: a line of sensors trailing behind a platform on a tow cable."""

import math
from datetime import datetime
from typing import cast

import numpy as np
from stonesoup.base import Property
from stonesoup.types.array import StateVector
from stonesoup.types.groundtruth import GroundTruthState
from stonesoup.types.state import State

from .base import ArrayState, FloatArray, PlatformState, SensorArray

# Largest spacing of the points TowedArray.cable_nodes returns, along the cable.
_CABLE_NODE_SPACING_M = 10.0


class _TowChain:
    r"""A tow cable and the sensors behind it, following the tow point's path.

    The chain keeps the tow point's horizontal path as a polyline through its positions,
    with the arc length :math:`s` along it. With the tow point at arc length :math:`s_0`,
    sensor :math:`k` is on the path a distance :math:`d_k` behind it, at the array's depth:

    .. math::

        \mathbf{p}_k = \left(\mathbf{r}(s_0 - d_k),\; z_a\right), \qquad
        d_k = \sqrt{L^2 - (z_a - z_0)^2} + k\,\Delta,

    where :math:`\mathbf{r}(s)` is the path's horizontal position at arc length :math:`s`,
    :math:`L` the cable's length, :math:`z_0` the tow point's depth, :math:`z_a` the
    array's depth and :math:`\Delta` the sensor spacing. The square root is zero when the
    cable is no longer than its drop.

    This is the solution [GAB1]_ call "water pulley": "The simplified equation predicts
    that transverse displacements propagate down the array at the tow speed with no damping
    and this behavior is termed water pully motion" (p. 544), a solution "termed 'water
    pulley' by Kennedy" (p. 546). It holds "For disturbances whose wavelengths are
    comparable or greater than the length of the array" (p. 544).

    Assumptions
    -----------
    - Every point of the cable and array follows the tow point's horizontal path, with no
      damping.
    - The motion is kinematic: there is no drag, tension, inertia or buoyancy.
    - The tow point's path changes slowly over the length of the array (long wavelengths,
      as quoted above).
    - The path is straight between the tow point's positions at successive moves, so a turn
      is cut by chords, which shorten as the step does.
    - Behind the oldest kept position the path runs straight on, along its first segment.
    - The cable runs straight in depth from the tow point to the array, and every sensor is
      at :math:`z_a`. A change of tow depth moves the whole cable at once.
    - Neither the cable nor the sensor spacing stretches. Distances are measured along the
      path, so on a curve neighbouring sensors are slightly closer than :math:`\Delta` in a
      straight line.

    Only the path from the tow point back to the last sensor is kept.

    Parameters
    ----------
    cable_length_m : float
        Length of the cable in metres.
    num_sensors : int
        Number of sensors.
    sensor_spacing_m : float
        Spacing between sensors in metres.
    array_depth_m : float
        Depth of the sensors.

    References
    ----------
    .. [GAB1] Gray, D. A., Anderson, B. D. O. and Bitmead, R. R. "Towed array shape
       estimation using Kalman filters - theoretical models." IEEE Journal of Oceanic
       Engineering 18(4), 543-556, 1993.

    """

    def __init__(
        self,
        cable_length_m: float,
        num_sensors: int,
        sensor_spacing_m: float,
        array_depth_m: float,
    ) -> None:
        self.cable_length_m = cable_length_m
        self.sensor_spacing_m = sensor_spacing_m
        self.array_depth_m = array_depth_m
        self.tow_point: FloatArray = np.zeros(3)
        # The tow point's horizontal path, oldest first, and the arc length at each point.
        self.path_xy: FloatArray = np.empty((0, 2))
        self.arc_length_m: FloatArray = np.empty(0)
        self.sensors: FloatArray = np.zeros((num_sensors, 3))

    def _cable_reach(self, tow_depth_m: float) -> float:
        """Return the cable's horizontal reach from the tow point at ``tow_depth_m``."""
        drop = self.array_depth_m - tow_depth_m
        return math.sqrt(max(self.cable_length_m**2 - drop**2, 0.0))

    def _depths_and_reaches(self, tow_depth_m: float) -> tuple[FloatArray, FloatArray]:
        """Return each sensor's depth and its horizontal distance from the one ahead."""
        num_sensors = len(self.sensors)
        depths = np.full(num_sensors, self.array_depth_m)
        reaches = np.full(num_sensors, self.sensor_spacing_m)
        reaches[:1] = self._cable_reach(tow_depth_m)
        return depths, reaches

    def _along_path(self, distances: FloatArray) -> FloatArray:
        """Return the horizontal positions ``distances`` behind the tow point along the path."""
        arc = self.arc_length_m
        targets = arc[-1] - distances
        x, y = self.path_xy.T
        xy = np.column_stack((np.interp(targets, arc, x), np.interp(targets, arc, y)))
        before = targets < arc[0]
        if before.any():
            direction = (self.path_xy[1] - self.path_xy[0]) / (arc[1] - arc[0])
            xy[before] = self.path_xy[0] + (targets[before] - arc[0])[:, np.newaxis] * direction
        return xy

    def _place(self) -> None:
        """Put every sensor at its distance behind the tow point, and drop the path beyond."""
        depths, reaches = self._depths_and_reaches(float(self.tow_point[2]))
        distances = np.cumsum(reaches)
        self.sensors[:, :2] = self._along_path(distances)
        self.sensors[:, 2] = depths
        furthest = distances[-1] if len(distances) else self._cable_reach(float(self.tow_point[2]))
        # Keep the segment the furthest point lies on, and at least one segment.
        arc = self.arc_length_m
        first = int(np.searchsorted(arc, arc[-1] - furthest, side="right")) - 1
        first = min(max(first, 0), len(arc) - 2)
        if first > 0:
            self.path_xy = self.path_xy[first:]
            # Rebase, so the arc length stays small however far the array is towed.
            self.arc_length_m = arc[first:] - arc[first]

    def lay_astern(self, tow_point: StateVector, astern_xy: FloatArray) -> None:
        """Lay the chain out straight from ``tow_point`` along the unit vector ``astern_xy``."""
        self.tow_point = np.asarray(tow_point, dtype=float).ravel().copy()
        # Long enough for the cable and array at any tow depth, and never zero, so the path
        # always has a direction.
        length = self.cable_length_m + max(len(self.sensors) - 1, 0) * self.sensor_spacing_m
        length = max(length, 1.0)
        astern = np.asarray(astern_xy, dtype=float).ravel()
        self.path_xy = np.vstack((self.tow_point[:2] + length * astern, self.tow_point[:2]))
        self.arc_length_m = np.array([0.0, length])
        self._place()

    def follow(self, tow_point: StateVector) -> None:
        """Extend the path to the tow point's new position and move every sensor along it."""
        self.tow_point = np.asarray(tow_point, dtype=float).ravel().copy()
        step = math.hypot(*(self.tow_point[:2] - self.path_xy[-1]))
        # A move with no horizontal length adds nothing to the path, but may change depth.
        if step > 0:
            self.path_xy = np.vstack((self.path_xy, self.tow_point[:2]))
            self.arc_length_m = np.append(self.arc_length_m, self.arc_length_m[-1] + step)
        self._place()

    def cable_nodes(self) -> FloatArray:
        """Return points along the cable between the tow point and the first sensor.

        The points divide the cable into the fewest equal lengths no longer than
        ``_CABLE_NODE_SPACING_M``, tow-point end first, with shape ``(N, 3)``. Empty if there
        are no sensors.
        """
        if len(self.sensors) == 0:
            return np.empty((0, 3))
        num_lengths = math.ceil(self.cable_length_m / _CABLE_NODE_SPACING_M)
        fractions = np.arange(1, num_lengths) / num_lengths
        tow_depth = float(self.tow_point[2])
        nodes = np.empty((len(fractions), 3))
        nodes[:, :2] = self._along_path(fractions * self._cable_reach(tow_depth))
        nodes[:, 2] = tow_depth + fractions * (self.array_depth_m - tow_depth)
        return nodes


class TowedArray(SensorArray):
    """A line of sensors towed behind a platform on a cable.

    Mount it on a :class:`~bluepebble.platform.SonarPlatform` with ``add_sensor``. Its
    ``mounting_offset`` is the tow point relative to the platform's reference point (for
    example ``[-10, 0, 0]`` for a tow point 10 m aft of a bow reference point); by default the
    tow point is the reference point itself.

    The cable and sensors follow the tow point's horizontal path: each sensor is on the path a
    fixed distance behind the tow point, the cable's horizontal reach for the first and one
    sensor spacing more for each after it. Through a turn the array bends to the shape of the
    track and comes onto the new course once it has been towed through the turn. This is the
    "water pulley" solution of [TA1]_, with no drag or tension; :class:`_TowChain` gives the
    model, the passages it rests on and its assumptions. The array's shape therefore depends on
    the platform's trajectory up to the current time, not just its instantaneous state, so the
    array keeps its own per-timestep history from the moment it is mounted.

    Parameters
    ----------
    num_sensors : int
        Number of sensors in the array.
    cable_length_m : float
        Length of the main tow cable in metres (distance from the tow point to the first
        sensor).
    sensor_spacing_m : float
        Spacing between subsequent sensors in metres.
    array_depth_m : float
        Depth at which the array is towed in metres.
    reference_sensor_idx : int, optional
        Index of the reference sensor.

    Attributes
    ----------
    platform_history : list[PlatformState]
        The platform and array's composite state at each timestamp since mounting.

    References
    ----------
    .. [TA1] Gray, D. A., Anderson, B. D. O. and Bitmead, R. R. "Towed array shape
       estimation using Kalman filters - theoretical models." IEEE Journal of Oceanic
       Engineering 18(4), 543-556, 1993.

    """

    num_sensors: int = Property(doc="Number of sensors in the array")
    cable_length_m: float = Property(doc="Length of the main tow cable in metres")
    sensor_spacing_m: float = Property(doc="Spacing between sensors in metres")
    array_depth_m: float = Property(doc="Depth at which the array is towed in metres")
    reference_sensor_idx: int = Property(default=0, doc="Index of the reference sensor")

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the TowedArray.

        Parameters
        ----------
        *args : tuple
            Positional arguments passed to the superclass.
        **kwargs : dict
            Keyword arguments passed to the superclass.

        Raises
        ------
        TypeError
            If ``cable_segment_length_m`` is given.

        """
        if "cable_segment_length_m" in kwargs:
            raise TypeError(
                "TowedArray's cable_segment_length_m was removed after v0.13.0: the cable and "
                "sensors now follow the tow point's path, so the cable has no links to size. "
                "Remove the argument."
            )
        super().__init__(*args, **kwargs)
        self._chain: _TowChain | None = None
        # When the chain's points were last moved, so a capture never records stale positions.
        self._chain_timestamp: datetime | None = None
        self.platform_history: list[PlatformState] = []
        # Timestamp -> index of its first entry in platform_history, so lookups need not scan it.
        self._platform_history_index: dict[datetime, int] = {}

    def _on_mounted(self, platform: object) -> None:
        """Lay the sensors out astern of the tow point and record the first state."""
        self._initialise_sensor_array()
        self._capture_platform_state(self._controller.state.timestamp)

    def _initialise_sensor_array(self) -> None:
        """Lay the cable and sensors out astern of the tow point.

        The path runs straight back from the tow point, opposite to the platform's current
        horizontal velocity, or along -x if the platform is not moving.

        Raises
        ------
        ValueError
            If the platform is fixed or has no usable state, or if the cable is shorter than
            the depth difference between the tow point and the array.

        """
        velocity_mapping = self._velocity_mapping
        if velocity_mapping is None:
            raise ValueError("A towed array must be mounted on a moving platform.")
        try:
            platform_state = self._controller.state
            platform_vel_xy = platform_state.state_vector[velocity_mapping[:2]]
            tow_point_3d = cast(StateVector, self.position)  # not None once mounted
        except (IndexError, AttributeError, KeyError) as e:
            raise ValueError(
                f"Platform must have a state with accessible "
                f"state_vector and position/velocity mappings: {e}"
            ) from e

        vel_norm = np.linalg.norm(platform_vel_xy)
        if vel_norm > 0:
            astern_xy = -np.asarray(platform_vel_xy, dtype=float) / vel_norm
        else:
            astern_xy = np.array([-1.0, 0.0])

        depth_difference = abs(float(tow_point_3d[2, 0]) - self.array_depth_m)
        if self.num_sensors > 0 and self.cable_length_m < depth_difference:
            raise ValueError(
                f"Cable length ({self.cable_length_m}m) is too short for the depth difference "
                f"({depth_difference}m) between the tow point and the array."
            )

        self._chain = _TowChain(
            cable_length_m=self.cable_length_m,
            num_sensors=self.num_sensors,
            sensor_spacing_m=self.sensor_spacing_m,
            array_depth_m=self.array_depth_m,
        )
        self._chain.lay_astern(tow_point_3d, astern_xy)
        self._chain_timestamp = platform_state.timestamp

    @property
    def cable_nodes(self) -> FloatArray:
        """Current points along the tow cable, for drawing it.

        Returns
        -------
        FloatArray
            Array of shape ``(N, 3)``, tow-point end first: the points that divide the cable
            into the fewest equal lengths no longer than 10 m, without the tow point or the
            first sensor. Empty before mounting or for an array with no sensors.

        """
        if self._chain is None:
            return np.empty((0, 3))
        return self._chain.cable_nodes()

    def _capture_platform_state(self, timestamp: datetime) -> None:
        """Capture and store the state of the platform and array at a timestamp.

        Nothing is recorded if the platform or the sensors have not reached ``timestamp``, or
        if the array has no sensors.

        Parameters
        ----------
        timestamp : datetime
            The time at which to capture the state.

        """
        platform_state = self._platform_state_at(timestamp)
        if (
            platform_state is None
            or self._chain is None
            or self._chain_timestamp != timestamp
            or self.num_sensors == 0
        ):
            return

        heading_rad = self._heading_rad(platform_state)
        host_state_container = self._host_state(platform_state)

        positions = self._chain.sensors.T.copy()
        # Sensor 0 is nearest the tow point, so the line's forward axis runs from the last
        # sensor to the first. A single sensor has no line, so fall back to the heading.
        forward = positions[:, 0] - positions[:, -1]
        forward_norm = np.linalg.norm(forward)
        if forward_norm > 0:
            axis = forward / forward_norm
        else:
            axis = np.array([np.cos(heading_rad), np.sin(heading_rad), 0.0])

        array_state_container = ArrayState(
            num_sensors=self.num_sensors,
            state_vector=positions,
            ref_state_vector=StateVector(positions[:, self.reference_sensor_idx]),
            axis=StateVector(axis),
        )

        self._platform_history_index.setdefault(timestamp, len(self.platform_history))
        self.platform_history.append(
            PlatformState(
                timestamp=timestamp,
                host=host_state_container,
                array=array_state_container,
            )
        )

    def _on_platform_moved(self, timestamp: datetime, **kwargs: object) -> None:
        """Move the cable and sensors after the tow point and record the new combined state.

        Called by :meth:`~bluepebble.platform.SonarPlatform.move` once the platform itself
        has moved to ``timestamp``.

        Parameters
        ----------
        timestamp : datetime
            The timestamp the platform was just moved to.
        **kwargs : dict
            Whatever was passed to the platform's ``move()`` call; unused.

        """
        if self._chain is not None:
            self._chain.follow(cast(StateVector, self.position))
            self._chain_timestamp = timestamp
        self._capture_platform_state(timestamp)

    def get_platform_state_at(self, timestamp: datetime) -> PlatformState | None:
        """Get the combined platform and array state at a specific timestamp.

        Parameters
        ----------
        timestamp : datetime
            The timestamp to query.

        Returns
        -------
        PlatformState or None
            The platform state if found, otherwise None.

        """
        index = self._platform_history_index.get(timestamp)
        if index is not None and index < len(self.platform_history):
            state = self.platform_history[index]
            if state.timestamp == timestamp:
                return state
        # Not indexed, or platform_history was changed directly: fall back to a scan.
        for state in self.platform_history:
            if state.timestamp == timestamp:
                return state
        return None

    def get_host_state_at(self, timestamp: datetime) -> State | None:
        """Get the towing platform's state at a specific timestamp.

        Parameters
        ----------
        timestamp : datetime
            The timestamp to query.

        Returns
        -------
        State or None
            The platform state if found, otherwise None.

        """
        return self._platform_state_at(timestamp)

    def get_sensor_states_at(self, timestamp: datetime) -> list[GroundTruthState] | None:
        """Get the states of all towed sensors at a specific timestamp.

        Parameters
        ----------
        timestamp : datetime
            The timestamp to query.

        Returns
        -------
        list[GroundTruthState] or None
            One state per sensor in order (empty for an array with no sensors), or None if no
            state was captured at the timestamp.

        """
        if self.num_sensors == 0:
            return []
        state = self.get_platform_state_at(timestamp)
        if state is None:
            return None
        positions = state.array.state_vector
        return [
            GroundTruthState(StateVector(positions[:, i]), timestamp=timestamp)
            for i in range(positions.shape[1])
        ]

    @property
    def array(self) -> ArrayState:
        """Return the array state at the platform's latest timestamp.

        Raises
        ------
        ValueError
            If no array state has been captured at that timestamp.

        """
        state = self.get_platform_state_at(self._controller.state.timestamp)
        if state is None:
            raise ValueError("No towed array state was captured at the platform's latest time.")
        return state.array

    @property
    def host_path(self) -> FloatArray | None:
        """Get the complete path of the towing platform.

        Returns
        -------
        FloatArray | None
            Array of shape ``(N, D)`` containing platform-position history, where
            ``N`` is the number of time steps and ``D`` is spatial dimension.
            Returns ``None`` if no states exist.

        """
        controller = self._controller
        if not controller.states:
            return None
        position_mapping = controller.position_mapping
        return np.array(
            [state.state_vector[position_mapping].flatten() for state in controller.states]
        )

    @property
    def sensor_paths(self) -> list[FloatArray]:
        """Get sensor position paths as a list of arrays.

        Returns
        -------
        list[FloatArray]
            One array per sensor of shape ``(T, 3)``, its position at each of the ``T``
            captured states. Empty for an array with no sensors.

        """
        if self.num_sensors == 0:
            return []
        if not self.platform_history:
            return [np.empty((0, 3)) for _ in range(self.num_sensors)]
        # (T, 3, N) -> one (T, 3) path per sensor.
        positions = np.stack([state.array.state_vector for state in self.platform_history])
        return [positions[:, :, i] for i in range(positions.shape[2])]

    def __repr__(self) -> str:
        """Return string representation of the array.

        Returns
        -------
        str
            A string describing the configured array parameters.

        """
        return (
            f"TowedArray(num_sensors={self.num_sensors}, "
            f"cable_length_m={self.cable_length_m}, "
            f"sensor_spacing_m={self.sensor_spacing_m}, "
            f"array_depth_m={self.array_depth_m})"
        )
