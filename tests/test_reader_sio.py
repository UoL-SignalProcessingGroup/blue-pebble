"""Tests for the SIO-format reader."""

from datetime import UTC, datetime

import numpy as np
import pytest

from bluepebble.reader import SonarRecording
from bluepebble.reader.sio import (
    SIORecording,
    read_sio_header,
    start_time_from_swellex_name,
    write_sio,
)


def _samples(num_channels: int = 3, num_points: int = 150) -> np.ndarray:
    """Distinct int16 samples: channel ``c`` holds ``1000 c + t``."""
    channel = np.arange(num_channels)[:, None]
    time = np.arange(num_points)[None, :]
    return (1000 * channel + time).astype(np.int16)


@pytest.mark.parametrize("big_endian", [True, False])
def test_header_round_trip(tmp_path, big_endian: bool) -> None:
    """Both byte orders are recognised from the byte-swap constant."""
    path = tmp_path / "J1312340.test.sio"
    written = write_sio(
        path, _samples(), points_per_record=64, big_endian=big_endian, comment="hi"
    )
    header = read_sio_header(path)

    assert header == written
    assert header.big_endian is big_endian
    assert header.num_channels == 3
    assert header.points_per_record == 64
    # 150 points need 3 records per channel, the last only partly filled.
    assert header.records_per_channel == 3
    assert header.points_per_channel == 150
    assert header.comment == "hi"
    assert header.dtype == np.dtype((">" if big_endian else "<") + "i2")


def test_read_deinterleaves_channels_across_records(tmp_path) -> None:
    """Spans that cross record boundaries come back per channel, without padding."""
    samples = _samples()
    path = tmp_path / "x.sio"
    write_sio(path, samples, points_per_record=64)
    recording = SIORecording(
        path, sample_rate_hz=10.0, start_time=datetime(1996, 5, 10, tzinfo=UTC)
    )

    np.testing.assert_array_equal(recording.read(), samples)
    np.testing.assert_array_equal(recording.read(60, 70), samples[:, 60:130])
    # Running past the end returns only the valid samples, not the zero padding.
    np.testing.assert_array_equal(recording.read(140, 100), samples[:, 140:])
    assert recording.read(150, 10).shape == (3, 0)
    assert recording.num_samples == 150
    assert recording.duration_s == pytest.approx(15.0)


def test_scale_and_read_seconds(tmp_path) -> None:
    """``scale`` converts counts and ``read_seconds`` uses the supplied rate."""
    samples = _samples()
    path = tmp_path / "x.sio"
    write_sio(path, samples, points_per_record=64)
    recording = SIORecording(path, sample_rate_hz=10.0, scale=0.5)

    np.testing.assert_allclose(recording.read_seconds(0.3, 0.4), 0.5 * samples[:, 3:7])


def test_recording_satisfies_protocol(tmp_path) -> None:
    """The reader is a drop-in SonarRecording."""
    path = tmp_path / "J1341145.hla.north.sio"
    write_sio(path, _samples())
    recording = SIORecording(path, sample_rate_hz=3276.8)

    assert isinstance(recording, SonarRecording)
    assert recording.start_time == datetime(1996, 5, 13, 11, 45, tzinfo=UTC)
    assert recording.num_channels == 3


def test_float_samples_round_trip(tmp_path) -> None:
    """Real-valued files are stored and read as float32."""
    samples = np.linspace(-1.0, 1.0, 200).reshape(2, 100)
    path = tmp_path / "f.sio"
    write_sio(path, samples, points_per_record=32, big_endian=False)
    recording = SIORecording(path, sample_rate_hz=1.0)

    assert recording.header.is_real
    np.testing.assert_allclose(recording.read(), samples.astype(np.float32))


def test_start_time_from_swellex_name() -> None:
    """``J<DDD><HH><MM>`` decodes to a UTC time: day 131 of 1996 is 10 May."""
    assert start_time_from_swellex_name("J1312340.hla.south.sio") == datetime(
        1996, 5, 10, 23, 40, tzinfo=UTC
    )
    with pytest.raises(ValueError, match="does not start"):
        start_time_from_swellex_name("data.sio")


def test_missing_start_time_raises(tmp_path) -> None:
    """A file name without a time leaves the start time to the caller."""
    path = tmp_path / "plain.sio"
    write_sio(path, _samples())
    recording = SIORecording(path, sample_rate_hz=1.0)

    with pytest.raises(ValueError, match="no start time"):
        _ = recording.start_time
    assert recording.with_start_time(datetime(2000, 1, 1, tzinfo=UTC)) is recording


def test_rejects_non_sio_and_truncated_files(tmp_path) -> None:
    """Bad magic numbers and short files are reported, not misread."""
    junk = tmp_path / "junk.sio"
    junk.write_bytes(b"\0" * 256)
    with pytest.raises(ValueError, match="not an SIO file"):
        read_sio_header(junk)

    path = tmp_path / "short.sio"
    write_sio(path, _samples(), points_per_record=64)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(ValueError, match="truncated"):
        SIORecording(path, sample_rate_hz=1.0)

    with pytest.raises(ValueError, match="128-byte header"):
        write_sio(tmp_path / "tiny.sio", _samples(), points_per_record=8)
