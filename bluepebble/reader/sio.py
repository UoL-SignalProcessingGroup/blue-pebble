"""Reader for SIO-format array recordings, as used by the SWellEx-96 experiment.

An SIO file is fixed-length records: a header, then records cycling through the channels,
each holding the next block of one channel's samples (after ``sioread.m`` on the
SWellEx-96 site). The header has no sampling rate or start time, so the caller supplies
them; :func:`start_time_from_swellex_name` reads the start time from a SWellEx-96 file name.
"""

import re
import struct
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.floating[Any]]

#: Byte-swap constant stored at byte offset 28 of every SIO header.
SIO_BYTE_SWAP_CONSTANT = 32677

_HEADER_STRUCT = "8i"
_SWELLEX_NAME = re.compile(r"J(\d{3})(\d{2})(\d{2})")


@dataclass(frozen=True)
class SIOHeader:
    """The fixed fields of an SIO header.

    Attributes
    ----------
    id : int
        File identifier.
    num_records : int
        Number of data records (the header record is not counted).
    record_bytes : int
        Length of every record, in bytes.
    num_channels : int
        Number of channels.
    bytes_per_point : int
        Bytes per sample: 2 for ``int16``, 4 for ``int32``/``float32``.
    is_real : bool
        ``True`` for floating-point samples, ``False`` for integers.
    points_per_channel : int
        Number of valid samples per channel. The final record of each channel may be
        only partly filled.
    big_endian : bool
        Byte order of the file.
    file_name : str
        File name stored in the header.
    comment : str
        Free-text comment stored in the header.

    """

    id: int
    num_records: int
    record_bytes: int
    num_channels: int
    bytes_per_point: int
    is_real: bool
    points_per_channel: int
    big_endian: bool
    file_name: str
    comment: str

    @property
    def points_per_record(self) -> int:
        """Samples held by one record."""
        return self.record_bytes // self.bytes_per_point

    @property
    def records_per_channel(self) -> int:
        """Complete rounds of records, one record per channel each."""
        return self.num_records // self.num_channels

    @property
    def dtype(self) -> np.dtype:
        """NumPy dtype of the stored samples."""
        order = ">" if self.big_endian else "<"
        if self.is_real:
            if self.bytes_per_point != 4:
                raise ValueError(f"Unsupported real sample size {self.bytes_per_point} bytes")
            return np.dtype(order + "f4")
        if self.bytes_per_point not in (2, 4):
            raise ValueError(f"Unsupported integer sample size {self.bytes_per_point} bytes")
        return np.dtype(f"{order}i{self.bytes_per_point}")


def read_sio_header(path: str | Path) -> SIOHeader:
    """Decode the header of an SIO file.

    Parameters
    ----------
    path : str or pathlib.Path
        The SIO file.

    Returns
    -------
    SIOHeader
        The decoded header.

    Raises
    ------
    ValueError
        If neither byte order yields the byte-swap constant, i.e. the file is not SIO.

    """
    with Path(path).open("rb") as handle:
        raw = handle.read(128)
    if len(raw) < 128:
        raise ValueError(f"{path} is too short to hold an SIO header")

    big_endian = struct.unpack(">" + _HEADER_STRUCT, raw[:32])[7] == SIO_BYTE_SWAP_CONSTANT
    order = ">" if big_endian else "<"
    fields = struct.unpack(order + _HEADER_STRUCT, raw[:32])
    if fields[7] != SIO_BYTE_SWAP_CONSTANT:
        raise ValueError(f"{path} is not an SIO file: byte-swap constant not found")

    def text(block: bytes) -> str:
        return block.split(b"\0", 1)[0].decode("ascii", "replace").strip()

    return SIOHeader(
        id=fields[0],
        num_records=fields[1],
        record_bytes=fields[2],
        num_channels=fields[3],
        bytes_per_point=fields[4],
        is_real=bool(fields[5]),
        points_per_channel=fields[6],
        big_endian=big_endian,
        file_name=text(raw[32:56]),
        comment=text(raw[56:128]).strip('"'),
    )


def start_time_from_swellex_name(path: str | Path, year: int = 1996) -> datetime:
    """Return the start time encoded in a SWellEx-96 file name.

    SWellEx-96 recordings are named ``J<DDD><HH><MM>...``: day of year, hour and minute
    in GMT. ``J1312340.hla.north.sio`` therefore starts at 23:40 on day 131 (10 May 1996).

    Parameters
    ----------
    path : str or pathlib.Path
        The file, or just its name.
    year : int, optional
        Year of the recording. Default 1996.

    Returns
    -------
    datetime
        Timezone-aware UTC start time.

    Raises
    ------
    ValueError
        If the name does not follow the convention.

    """
    match = _SWELLEX_NAME.search(Path(path).name)
    if match is None:
        raise ValueError(f"{Path(path).name!r} does not start with J<DDD><HH><MM>")
    day, hour, minute = (int(group) for group in match.groups())
    return datetime(year, 1, 1, tzinfo=UTC) + timedelta(days=day - 1, hours=hour, minutes=minute)


class SIORecording:
    """A memory-mapped SIO recording presented as a :class:`~.SonarRecording`.

    Samples are decoded only for the span requested, so a 0.7 GB recording costs nothing
    to open and a snapshot at a time to process.

    Parameters
    ----------
    path : str or pathlib.Path
        The (uncompressed) SIO file.
    sample_rate_hz : float
        Sampling rate of every channel. The SIO header does not record it.
    start_time : datetime, optional
        Absolute UTC time of the first sample. Defaults to the time encoded in a
        SWellEx-96 style file name, if there is one.
    scale : float, optional
        Factor applied to the stored samples, e.g. counts to micropascals. Default 1.

    Attributes
    ----------
    path : pathlib.Path
        The file.
    header : SIOHeader
        Its decoded header.

    """

    def __init__(
        self,
        path: str | Path,
        sample_rate_hz: float,
        start_time: datetime | None = None,
        scale: float = 1.0,
    ) -> None:
        """Decode the header and map the data records."""
        self.path = Path(path)
        self.header = read_sio_header(self.path)
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        self._sample_rate_hz = float(sample_rate_hz)
        self.scale = float(scale)

        if start_time is None:
            try:
                start_time = start_time_from_swellex_name(self.path)
            except ValueError:
                start_time = None
        self._start_time = start_time

        header = self.header
        rounds = header.records_per_channel
        expected_bytes = header.record_bytes * (1 + rounds * header.num_channels)
        if self.path.stat().st_size < expected_bytes:
            raise ValueError(
                f"{self.path.name} is truncated: {self.path.stat().st_size} bytes, header "
                f"implies at least {expected_bytes}"
            )
        self._num_samples = min(header.points_per_channel, rounds * header.points_per_record)
        self._records = np.memmap(
            self.path,
            dtype=header.dtype,
            mode="r",
            offset=header.record_bytes,
            shape=(rounds, header.num_channels, header.points_per_record),
        )

    def __repr__(self) -> str:
        """Return a concise description of the recording."""
        return (
            f"{type(self).__name__}({self.path.name}, {self.num_channels} ch @ "
            f"{self._sample_rate_hz:g} Hz, {self.duration_s:.1f} s)"
        )

    @property
    def num_channels(self) -> int:
        """Number of acoustic channels in the recording."""
        return self.header.num_channels

    @property
    def sample_rate_hz(self) -> float:
        """Sampling rate of every channel, in Hz."""
        return self._sample_rate_hz

    @property
    def num_samples(self) -> int:
        """Number of valid samples per channel."""
        return self._num_samples

    @property
    def duration_s(self) -> float:
        """Length of the recording, in seconds."""
        return self._num_samples / self._sample_rate_hz

    @property
    def start_time(self) -> datetime:
        """Absolute UTC time of the first sample.

        Raises
        ------
        ValueError
            If none was supplied and the file name does not encode one.

        """
        if self._start_time is None:
            raise ValueError(f"{self.path.name} has no start time; pass start_time")
        return self._start_time

    def with_start_time(self, start_time: datetime) -> "SIORecording":
        """Set the absolute start time and return this instance."""
        self._start_time = start_time
        return self

    def read(self, start_sample: int = 0, num_samples: int | None = None) -> FloatArray:
        """Decode a span of samples on every channel.

        Parameters
        ----------
        start_sample : int, optional
            Index of the first sample.
        num_samples : int, optional
            Number of samples. Defaults to the rest of the recording.

        Returns
        -------
        numpy.ndarray
            ``(num_channels, n)`` float64 array, multiplied by ``scale``. Shorter than
            requested if the span runs past the end of the recording.

        """
        if start_sample < 0:
            raise ValueError(f"start_sample must be non-negative, got {start_sample}")
        if num_samples is not None and num_samples < 0:
            raise ValueError(f"num_samples must be non-negative, got {num_samples}")

        start = min(start_sample, self._num_samples)
        stop = (
            self._num_samples
            if num_samples is None
            else min(start + num_samples, self._num_samples)
        )
        if stop <= start:
            return np.zeros((self.num_channels, 0), dtype=np.float64)

        per_record = self.header.points_per_record
        first, last = start // per_record, -(-stop // per_record)
        block = np.asarray(self._records[first:last], dtype=np.float64)
        samples = block.transpose(1, 0, 2).reshape(self.num_channels, -1)
        offset = start - first * per_record
        out = samples[:, offset : offset + (stop - start)]
        if self.scale != 1.0:
            out *= self.scale
        return out

    def read_seconds(self, offset_s: float, duration_s: float) -> FloatArray:
        """Decode a span given in seconds from the start of the recording."""
        start = max(int(round(offset_s * self._sample_rate_hz)), 0)
        count = int(round(duration_s * self._sample_rate_hz))
        return self.read(start, count)


def write_sio(
    path: str | Path,
    samples: NDArray[Any],
    points_per_record: int = 4096,
    big_endian: bool = True,
    comment: str = "",
) -> SIOHeader:
    """Write ``(num_channels, num_samples)`` samples as an SIO file.

    Mainly for building test fixtures, and for saving simulated data in the same format
    as the recordings it is compared against. Integer arrays are stored as they are;
    floating-point arrays as ``float32``. A partly filled final record is zero-padded.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination file.
    samples : numpy.ndarray
        ``(num_channels, num_samples)`` samples.
    points_per_record : int, optional
        Samples per record. Default 4096, as in SWellEx-96. The header occupies record
        0, so a record must be at least 128 bytes.
    big_endian : bool, optional
        Byte order to write. Default ``True``.
    comment : str, optional
        Header comment.

    Returns
    -------
    SIOHeader
        The header that was written.

    """
    samples = np.asarray(samples)
    if samples.ndim != 2:
        raise ValueError(f"samples must be (num_channels, num_samples), got {samples.shape}")
    order = ">" if big_endian else "<"
    is_real = np.issubdtype(samples.dtype, np.floating)
    dtype = np.dtype(order + ("f4" if is_real else f"i{min(samples.dtype.itemsize, 4)}"))
    num_channels, num_points = samples.shape
    rounds = max(-(-num_points // points_per_record), 1)
    padded = np.zeros((num_channels, rounds * points_per_record), dtype=dtype)
    padded[:, :num_points] = samples
    records = padded.reshape(num_channels, rounds, points_per_record).transpose(1, 0, 2)
    record_bytes = points_per_record * dtype.itemsize
    if record_bytes < 128:
        raise ValueError(
            f"A record must hold the 128-byte header; {points_per_record} points of "
            f"{dtype.itemsize} bytes is only {record_bytes}"
        )

    header = SIOHeader(
        id=10,
        num_records=rounds * num_channels,
        record_bytes=record_bytes,
        num_channels=num_channels,
        bytes_per_point=dtype.itemsize,
        is_real=is_real,
        points_per_channel=num_points,
        big_endian=big_endian,
        file_name=Path(path).name[:24],
        comment=comment[:72],
    )
    raw = struct.pack(
        order + _HEADER_STRUCT,
        header.id,
        header.num_records,
        header.record_bytes,
        header.num_channels,
        header.bytes_per_point,
        int(header.is_real),
        header.points_per_channel,
        SIO_BYTE_SWAP_CONSTANT,
    )
    raw += header.file_name.encode("ascii").ljust(24, b"\0")
    raw += header.comment.encode("ascii").ljust(72, b"\0")
    with Path(path).open("wb") as handle:
        handle.write(raw.ljust(record_bytes, b"\0"))
        handle.write(np.ascontiguousarray(records).tobytes())
    return header
