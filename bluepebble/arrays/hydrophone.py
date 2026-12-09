"""A single hydrophone in a sensor array."""

from typing import TYPE_CHECKING

from stonesoup.base import Base
from stonesoup.types.array import StateVector
from stonesoup.types.state import State

if TYPE_CHECKING:
    from .base import SensorArray


class Hydrophone(Base):
    """A single hydrophone in an array, positioned by that array.

    The array that holds the hydrophone sets and records its position; the hydrophone only
    reads it. Response and self-noise models will be added here later.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialise the hydrophone, not yet attached to an array.

        Parameters
        ----------
        *args : object
            Positional arguments forwarded to ``Base``.
        **kwargs : object
            Keyword arguments forwarded to ``Base``.

        """
        super().__init__(*args, **kwargs)
        self._array: SensorArray | None = None
        self._index: int | None = None

    def _attach(self, array: "SensorArray", index: int) -> None:
        """Attach the hydrophone to ``array`` as its sensor ``index``."""
        if self._array is not None:
            raise ValueError("This hydrophone already belongs to an array.")
        self._array, self._index = array, index

    @property
    def position(self) -> StateVector | None:
        """Return the current world-frame position, shape ``(3, 1)``.

        Returns
        -------
        StateVector or None
            The position, or None if the hydrophone is not attached to an array.

        Raises
        ------
        ValueError
            If the hydrophone's array is not mounted on a platform.

        """
        if self._array is None or self._index is None:
            return None
        return self._array._sensor_position(self._index)

    @property
    def states(self) -> list[State]:
        """Return the position history, one state per recorded timestamp.

        The list is rebuilt from the array's history on each call, so per-step code should
        read the array's state instead.

        Returns
        -------
        list[State]
            The states in time order, or an empty list if the hydrophone is not attached.

        Raises
        ------
        ValueError
            If the hydrophone's array is not mounted on a platform.

        """
        if self._array is None or self._index is None:
            return []
        return self._array._sensor_states(self._index)

    @property
    def state(self) -> State | None:
        """Return the latest position state.

        Returns
        -------
        State or None
            The latest state, or None if there is none.

        Raises
        ------
        ValueError
            If the hydrophone's array is not mounted on a platform.

        """
        states = self.states
        return states[-1] if states else None
