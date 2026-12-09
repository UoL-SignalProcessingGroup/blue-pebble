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


class _TowChain:
    r"""A tow cable and the sensors behind it, as one chain of points.

    The cable of length :math:`L` is divided into :math:`n` links of length
    :math:`\ell = L / n`, whose :math:`n - 1` joints are the first points of the chain; the
    sensors follow, the first at the end of the cable's last link. Each time the tow point
    moves, every point in turn moves towards the new position of the point ahead of it (the
    first towards the tow point) and stops one link short, in the horizontal plane:

    .. math::

        \mathbf{p}_k' = \mathbf{p}_{k-1}' - h_k\,
        \frac{\mathbf{p}_{k-1}' - \mathbf{p}_k}{\lVert \mathbf{p}_{k-1}' - \mathbf{p}_k \rVert},
        \qquad
        h_k = \begin{cases}
            \sqrt{\ell^2 - \left(\frac{z_0 - z_a}{n}\right)^2} & k < n, \\
            s & k \ge n,
        \end{cases}

    where :math:`\mathbf{p}_{-1}'` is the tow point, :math:`z_0` its depth, :math:`z_a` the
    array's depth and :math:`s` the sensor spacing. :math:`h_k` is zero when a link is shorter
    than its drop. A point on top of the point ahead of it takes the direction to it as
    :math:`-x`. A cable of one link (:math:`n = 1`) is rigid.

    Assumptions
    -----------
    - The motion is kinematic: there is no drag, tension, inertia or buoyancy.
    - The cable runs straight in depth, so joint :math:`k` is at depth
      :math:`z_0 + (k/n)(z_a - z_0)`, and every sensor is at :math:`z_a`.
    - Neither the links nor the sensor spacing stretch.

    Only the current positions are kept.

    Parameters
    ----------
    cable_length_m : float
        Length of the cable in metres.
    num_links : int
        Number of links in the cable, at least 1.
    num_sensors : int
        Number of sensors.
    sensor_spacing_m : float
        Spacing between sensors in metres.
    array_depth_m : float
        Depth of the sensors.

    """

    def __init__(
        self,
        cable_length_m: float,
        num_links: int,
        num_sensors: int,
        sensor_spacing_m: float,
        array_depth_m: float,
    ) -> None:
        self.num_links = num_links
        self.link_length_m = cable_length_m / num_links
        self.sensor_spacing_m = sensor_spacing_m
        self.array_depth_m = array_depth_m
        self.points: FloatArray = np.zeros((num_links - 1 + num_sensors, 3))

    @property
    def joints(self) -> FloatArray:
        """The cable's joints, tow-point end first, shape ``(num_links - 1, 3)``."""
        return self.points[: self.num_links - 1]

    @property
    def sensors(self) -> FloatArray:
        """The sensors, first sensor first, shape ``(num_sensors, 3)``."""
        return self.points[self.num_links - 1 :]

    def _depths_and_reaches(self, tow_depth_m: float) -> tuple[FloatArray, FloatArray]:
        """Return each point's depth and the horizontal length of the link ahead of it."""
        n = self.num_links
        drop = (self.array_depth_m - tow_depth_m) / n
        depths = np.full(len(self.points), self.array_depth_m)
        depths[: n - 1] = tow_depth_m + np.arange(1, n) / n * (self.array_depth_m - tow_depth_m)
        reaches = np.full(len(self.points), self.sensor_spacing_m)
        reaches[:n] = math.sqrt(max(self.link_length_m**2 - drop**2, 0.0))
        return depths, reaches

    def lay_astern(self, tow_point: StateVector, astern_xy: FloatArray) -> None:
        """Lay the chain out straight from ``tow_point`` along the unit vector ``astern_xy``."""
        tow = np.asarray(tow_point, dtype=float).ravel()
        depths, reaches = self._depths_and_reaches(float(tow[2]))
        distances = np.cumsum(reaches)
        astern = np.asarray(astern_xy, dtype=float).ravel()
        self.points[:, :2] = tow[:2] + distances[:, np.newaxis] * astern
        self.points[:, 2] = depths

    def follow(self, tow_point: StateVector) -> None:
        """Move every point after the tow point's move to ``tow_point``."""
        tow = np.asarray(tow_point, dtype=float).ravel()
        depths, reaches = self._depths_and_reaches(float(tow[2]))
        # Plain floats: this loop runs once per point per step, and NumPy scalars are slower.
        xs = self.points[:, 0].tolist()
        ys = self.points[:, 1].tolist()
        leader_x, leader_y = float(tow[0]), float(tow[1])
        for k, reach in enumerate(reaches.tolist()):
            dx, dy = leader_x - xs[k], leader_y - ys[k]
            distance = math.hypot(dx, dy)
            if math.isclose(distance, 0.0, abs_tol=1e-8):
                dx, dy, distance = -1.0, 0.0, 1.0
            leader_x -= reach * dx / distance
            leader_y -= reach * dy / distance
            xs[k], ys[k] = leader_x, leader_y
        self.points[:, 0] = xs
        self.points[:, 1] = ys
        self.points[:, 2] = depths


class TowedArray(SensorArray):
    """A line of sensors towed behind a platform on a cable.

    Mount it on a :class:`~bluepebble.platform.SonarPlatform` with ``add_sensor``. Its
    ``mounting_offset`` is the tow point relative to the platform's reference point (for
    example ``[-10, 0, 0]`` for a tow point 10 m aft of a bow reference point); by default the
    tow point is the reference point itself.

    Each sensor follows the one ahead of it (the first follows the tow point) at a fixed cable
    length or sensor spacing, but is otherwise free to lag, which is what bends the array
    through a turn. The array's shape therefore depends on the platform's trajectory up to the
    current time, not just its instantaneous state, so the array keeps its own per-timestep
    history from the moment it is mounted.

    By default the tow cable is one rigid link, so the first sensor swings about the tow point
    at the end of a straight cable. With ``cable_segment_length_m`` the cable bends too: it
    becomes a chain of links no longer than that, and the first sensor follows the last of
    them (see :class:`_TowChain`). A rigid cable keeps the array off the platform's new course
    for much longer after a turn, and the difference grows with the cable's length.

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
    cable_segment_length_m : float, optional
        Longest link of a bending tow cable in metres. The cable is divided into the fewest
        equal links no longer than this. ``None`` keeps the cable rigid.

    Attributes
    ----------
    platform_history : list[PlatformState]
        The platform and array's composite state at each timestamp since mounting.

    """

    num_sensors: int = Property(doc="Number of sensors in the array")
    cable_length_m: float = Property(doc="Length of the main tow cable in metres")
    sensor_spacing_m: float = Property(doc="Spacing between sensors in metres")
    array_depth_m: float = Property(doc="Depth at which the array is towed in metres")
    reference_sensor_idx: int = Property(default=0, doc="Index of the reference sensor")
    cable_segment_length_m: float | None = Property(
        default=None,
        doc="Longest link of a bending tow cable in metres; None keeps the cable rigid",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the TowedArray.

        Parameters
        ----------
        *args : tuple
            Positional arguments passed to the superclass.
        **kwargs : dict
            Keyword arguments passed to the superclass.

        """
        super().__init__(*args, **kwargs)
        if self.cable_segment_length_m is not None and not self.cable_segment_length_m > 0:
            raise ValueError(
                f"cable_segment_length_m must be positive, not {self.cable_segment_length_m}."
            )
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

        The chain runs straight back from the tow point, opposite to the platform's current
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
            num_links=self._num_links(depth_difference),
            num_sensors=self.num_sensors,
            sensor_spacing_m=self.sensor_spacing_m,
            array_depth_m=self.array_depth_m,
        )
        self._chain.lay_astern(tow_point_3d, astern_xy)
        self._chain_timestamp = platform_state.timestamp

    def _num_links(self, depth_difference: float) -> int:
        """Return the number of links in the cable, 1 for a rigid cable.

        A cable too short to span the depth to the array is left rigid, for the sensor layout
        to reject.
        """
        if self.cable_segment_length_m is None:
            return 1
        num_links = math.ceil(self.cable_length_m / self.cable_segment_length_m)
        if num_links < 2 or self.cable_length_m < depth_difference:
            return 1
        return num_links

    @property
    def cable_nodes(self) -> FloatArray:
        """Current positions of a bending cable's nodes, tow-point end first.

        Returns
        -------
        FloatArray
            Array of shape ``(N, 3)``: the joints between the cable's links, without the tow
            point or the first sensor. Empty for a rigid cable.

        """
        if self._chain is None:
            return np.empty((0, 3))
        return self._chain.joints.copy()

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
