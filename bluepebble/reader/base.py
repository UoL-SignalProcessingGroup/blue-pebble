"""The contract a recorded-data decoder meets, and an in-memory implementation of it.

A :class:`SonarRecording` is multi-channel samples on an absolute time base. Decoders
produce one, and :class:`~bluepebble.simulator.RecordedPassiveSonarArraySimulator` plays
it back.
"""

from datetime import datetime
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.floating[Any]]


@runtime_checkable
class SonarRecording(Protocol):
    """A source of multi-channel acoustic samples on an absolute time base.

    :class:`~.SIORecording` implements it for SIO files, such as the SWellEx-96
    recordings, and :class:`ArraySonarRecording` for samples already in memory.
    """

    @property
    def num_channels(self) -> int:
        """Number of acoustic channels in the recording."""
        ...

    @property
    def sample_rate_hz(self) -> float:
        """Sampling rate of every channel, in Hz."""
        ...

    @property
    def start_time(self) -> datetime:
        """Absolute UTC time of the first sample."""
        ...

    @property
    def duration_s(self) -> float:
        """Length of the recording, in seconds."""
        ...

    def read_seconds(self, offset_s: float, duration_s: float) -> FloatArray:
        """Return a ``(num_channels, num_samples)`` slice starting ``offset_s`` in."""
        ...


class ArraySonarRecording:
    """An in-memory array of samples presented as a :class:`SonarRecording`.

    Lets signals that did not come from a file be played back exactly as a recording
    would be, e.g. to put a simulation through the same processing as the measured data
    it is compared against, or to build test fixtures.

    Parameters
    ----------
    signals : numpy.ndarray
        Samples, shape ``(num_channels, num_samples)``.
    sample_rate_hz : float
        Sampling rate of every channel, in Hz.
    start_time : datetime
        Absolute UTC time of the first sample.

    """

    def __init__(self, signals: FloatArray, sample_rate_hz: float, start_time: datetime) -> None:
        """Hold the samples and their time base."""
        self.signals = np.asarray(signals)
        if self.signals.ndim != 2:
            raise ValueError(
                f"signals must have shape (num_channels, num_samples), got {self.signals.shape}"
            )
        self._sample_rate_hz = float(sample_rate_hz)
        self._start_time = start_time

    @property
    def num_channels(self) -> int:
        """Number of acoustic channels in the recording."""
        return int(self.signals.shape[0])

    @property
    def sample_rate_hz(self) -> float:
        """Sampling rate of every channel, in Hz."""
        return self._sample_rate_hz

    @property
    def start_time(self) -> datetime:
        """Absolute UTC time of the first sample."""
        return self._start_time

    @property
    def duration_s(self) -> float:
        """Length of the recording, in seconds."""
        return self.signals.shape[1] / self._sample_rate_hz

    def read_seconds(self, offset_s: float, duration_s: float) -> FloatArray:
        """Return a ``(num_channels, num_samples)`` slice starting ``offset_s`` in."""
        start = max(int(round(offset_s * self._sample_rate_hz)), 0)
        count = int(round(duration_s * self._sample_rate_hz))
        return self.signals[:, start : start + count]
