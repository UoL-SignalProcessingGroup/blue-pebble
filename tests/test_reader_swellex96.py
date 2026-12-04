"""Tests for the SWellEx-96 parsers and event assembly.

The fixtures are short excerpts in the exact formats the SWellEx-96 site distributes,
so none of these tests needs the real data set.
"""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from bluepebble.platform import LocalTangentFrame
from bluepebble.reader.sio import write_sio
from bluepebble.reader.swellex96 import (
    BOTTOM_MODELS,
    C_109_9S_HZ,
    HLA_NORTH,
    SHIP_NOISE_DEPTH_M,
    T_49_13,
    SWellExEvent,
    read_array_positions,
    read_interferer_radar,
    read_micromariner,
    read_pcode,
    read_range_file,
    read_sproul_track,
    tonal_metadata,
)

POSITIONS = """Element\tNorth\tEast\tDepth
1\t0.\t0.\t213.000
2\t3.32620\t0.95127\t213.000
3\t6.87230\t2.23570\t213.000
"""

CTD = """ 0             20.79888      33.45318      1521.95       23.37219
 .5            20.79888      33.45318      1521.95       23.37219
 10            19.0          33.4          1517.0        23.5
 100           11.0          33.6          1492.0        25.4
"""


def test_tonal_tables_match_the_published_sets() -> None:
    """T-49-13 has 65 tones in five level steps; C-109-9S has nine."""
    assert len(T_49_13) == 65
    assert T_49_13[49.0] == 158.0
    assert T_49_13[52.0] == 132.0
    assert T_49_13[400.0] == 120.0
    assert len(C_109_9S_HZ) == 9


def test_tonal_metadata_amplitude_is_sqrt2_rms() -> None:
    """A 0 dB RMS level gives a peak-style amplitude of sqrt(2) uPa."""
    metadata = tonal_metadata([100.0, 200.0], 0.0)
    np.testing.assert_allclose(metadata["amplitudes_upa"], np.sqrt(2.0))
    assert metadata["phases_rad"].shape == (2,)


def test_bottom_models_use_db_per_wavelength() -> None:
    """0.2 dB/(m kHz) at 1572 m/s is 0.31 dB per wavelength."""
    sediment = BOTTOM_MODELS["sediment"]
    assert sediment["model"] == "acoustic"
    assert sediment["compressional_attenuation_db_per_wavelength"] == pytest.approx(
        0.3145, abs=1e-3
    )


def test_read_array_positions(tmp_path) -> None:
    """Rows become (east, north, depth) columns in channel order."""
    path = tmp_path / "positions.txt"
    path.write_text(POSITIONS)
    elements, positions = read_array_positions(path)

    np.testing.assert_array_equal(elements, [1, 2, 3])
    np.testing.assert_allclose(positions[:, 1], [0.95127, 3.32620, 213.0])


def test_read_micromariner_adds_clock_lag(tmp_path) -> None:
    """MicroMariner times are 1 min 3 s behind UTC."""
    path = tmp_path / "05-13-96.txt"
    path.write_text(
        "Automatic Log File:  B:\\05-13-96.LOG\n\n"
        "11:44   32 38.53 N  117 20.89 W (Nav Receiver Data)\n"
        "11:45   32 38.61 N  117 20.91 W (Nav Receiver Data)\n"
    )
    times, lat, lon = read_micromariner(path)

    assert times[0] == datetime(1996, 5, 13, 11, 45, 3, tzinfo=UTC)
    assert lat[1] == pytest.approx(32 + 38.61 / 60)
    assert lon[1] == pytest.approx(-(117 + 20.91 / 60))


def test_read_pcode_takes_gga_fixes(tmp_path) -> None:
    """Only GGA sentences carry the time; VTG and GXP lines are skipped."""
    path = tmp_path / "5-13-96z.log"
    path.write_text(
        "$GPVTG,307.5,T,294.3,M,003.8,N,007.0,K*4F\n"
        "$GPGGA,114012.300,3238.1223,N,11720.7949,W,3,05,1.6,004.0,M,036.4,M,,*71\n"
        "$GPGXP,114012,3238.1223,N,11720.7949,W*53\n"
    )
    times, lat, lon = read_pcode(path)

    assert times == [datetime(1996, 5, 13, 11, 40, 12, 300000, tzinfo=UTC)]
    assert lat[0] == pytest.approx(32 + 38.1223 / 60)
    assert lon[0] == pytest.approx(-(117 + 20.7949 / 60))


def test_read_range_file(tmp_path) -> None:
    """Range tables are minute-stamped, in kilometres."""
    path = tmp_path / "SproulToHLAN.S5.txt"
    path.write_text(" Jday Time  Duration Range(km)\n  131 23:15    0      6.763\n")
    times, ranges = read_range_file(path)

    assert times == [datetime(1996, 5, 10, 23, 15, tzinfo=UTC)]
    np.testing.assert_allclose(ranges, [6763.0])


def test_read_interferer_radar(tmp_path) -> None:
    """The CSV written by the download script parses to times and positions."""
    path = tmp_path / "interferer_radar.csv"
    path.write_text(
        "time_gmt,range_from_flip_m,bearing_from_flip_deg,lat_deg,lon_deg,"
        "range_from_hlan_km,bearing_from_hlan_deg\n"
        "11:45,7937,272,32.6733692,-117.4449017,8.068,285.463\n"
    )
    times, lat, lon = read_interferer_radar(path, date(1996, 5, 13))
    assert times == [datetime(1996, 5, 13, 11, 45, tzinfo=UTC)]
    assert lon[0] == pytest.approx(-117.4449017)


def _write_gps_tree(root, start: datetime, minutes: int = 40) -> None:
    """Write a MicroMariner log of a ship heading north at about 2.5 m/s."""
    gps = root / "nav" / "gps" / "Sproul"
    (gps / "MicroMariner").mkdir(parents=True)
    (gps / "PCode").mkdir(parents=True)
    lines = []
    for minute in range(-10, minutes):
        logged = start + timedelta(minutes=minute) - timedelta(seconds=63)
        lat_min = 37.0 + 0.081 * minute
        lines.append(f"{logged:%H:%M}   32 {lat_min:.2f} N  117 21.60 W (Nav Receiver Data)")
    (gps / "MicroMariner" / f"{start:%m-%d-%y}.txt").write_text("\n".join(lines) + "\n")


def test_sproul_track_falls_back_to_micromariner(tmp_path) -> None:
    """Without P-code coverage the MicroMariner log is smoothed instead."""
    start = datetime(1996, 5, 10, 23, 40, tzinfo=UTC)
    _write_gps_tree(tmp_path, start)
    frame = LocalTangentFrame(origin_lat_deg=HLA_NORTH.lat_deg, origin_lon_deg=HLA_NORTH.lon_deg)
    track = read_sproul_track(
        tmp_path / "nav" / "gps", frame, start, start + timedelta(minutes=20)
    )

    assert "MicroMariner" in track.label
    velocity_east, velocity_north = track.velocity(np.array([600.0]))
    assert velocity_north[0] == pytest.approx(0.081 * 1852.0 / 60.0, rel=0.05)
    assert abs(velocity_east[0]) < 0.2


def _write_event_tree(root) -> None:
    """Write the smallest S5 / HLA North tree SWellExEvent can assemble."""
    start = datetime(1996, 5, 10, 23, 40, tzinfo=UTC)
    folder = root / "data" / "S5" / "HLA_North"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    write_sio(
        folder / "J1312340.hla.north.sio", rng.integers(-100, 100, (3, 8192)).astype(np.int16)
    )
    (root / "arrays").mkdir()
    (root / "arrays" / "positions_hlanorth.txt").write_text(POSITIONS)
    (root / "env_data" / "ctds").mkdir(parents=True)
    (root / "env_data" / "ctds" / "i9605.prn").write_text(CTD)
    _write_gps_tree(root, start)


def _positions(array, timestamp) -> np.ndarray:
    """Return an array's sensor positions at ``timestamp``."""
    return np.asarray(array.get_platform_state_at(timestamp).array.state_vector)


def test_event_assembles_recording_array_and_truth(tmp_path) -> None:
    """Recording, calibrated scale, array geometry and source truth fit together."""
    _write_event_tree(tmp_path)
    event = SWellExEvent(tmp_path, "S5", "north")

    assert event.start_time == datetime(1996, 5, 10, 23, 40, tzinfo=UTC)
    assert event.recording.scale == pytest.approx(10 ** (78.67 / 20))
    positions = event.element_positions_m
    # Element 1 is the frame origin, 213 m below the surface.
    np.testing.assert_allclose(positions[:, 0], [0.0, 0.0, -213.0], atol=1e-9)
    np.testing.assert_allclose(positions[:, 2], [2.2357, 6.8723, -213.0], atol=1e-9)
    # The axis points from the last element towards element 1, by Blue Pebble's convention.
    axis = event.array.get_platform_state_at(event.start_time).array.axis_azimuth_rad
    assert axis == pytest.approx(np.arctan2(-6.8723, -2.2357))
    assert event.true_array is event.array
    assert event.ssp.calculate(-213.0) == pytest.approx(1492.0)
    assert event.interferer_paths() == []

    deep, shallow = event.source_paths(np.array([0.0, 1.0]), tow_lag_m=50.0)
    assert float(deep.states[0].state_vector[4]) == -54.0
    assert float(shallow.states[0].state_vector[4]) == -9.0
    assert deep.states[0].metadata["frequencies_hz"].size == 65
    assert shallow.metadata["levels_db"][0] == 125.0

    # Towed 50 m behind a northbound ship: 50 m south of the antenna.
    (antenna,) = event.sproul_track.position(np.array([0.0]))[1]
    assert float(deep.states[0].state_vector[2]) == pytest.approx(antenna - 50.0, abs=1.0)


def test_event_array_answers_at_any_time_in_the_recording(tmp_path) -> None:
    """The fixed array gives its geometry at a snapshot time without being moved there."""
    _write_event_tree(tmp_path)
    event = SWellExEvent(tmp_path, "S5", "north")
    later = event.start_time + timedelta(seconds=1.234)

    np.testing.assert_array_equal(_positions(event.array, later), event.element_positions_m)


def test_event_rejects_unknown_names_and_channel_mismatch(tmp_path) -> None:
    """Bad selectors and a position table that doesn't match the recording are errors."""
    _write_event_tree(tmp_path)
    with pytest.raises(ValueError, match="event"):
        SWellExEvent(tmp_path, "S6")
    with pytest.raises(ValueError, match="array"):
        SWellExEvent(tmp_path, "S5", "east")
    (tmp_path / "arrays" / "positions_hlanorth.txt").write_text(POSITIONS + "4\t9.\t3.\t213.\n")
    with pytest.raises(ValueError, match="channels"):
        SWellExEvent(tmp_path, "S5", "north")


def test_missing_data_points_at_the_download_script(tmp_path) -> None:
    """A missing data folder or recording says how to get it."""
    with pytest.raises(FileNotFoundError, match="download_swellex96.py"):
        SWellExEvent(tmp_path / "nowhere", "S5", "north")
    _write_event_tree(tmp_path)
    with pytest.raises(FileNotFoundError, match="Download event S59"):
        SWellExEvent(tmp_path, "S59", "north")


def test_heading_correction_rotates_the_true_array_about_element_1(tmp_path) -> None:
    """The chain keeps the published geometry; propagation sees the rotated one."""
    _write_event_tree(tmp_path)
    plain = SWellExEvent(tmp_path, "S5", "north")
    event = SWellExEvent(tmp_path, "S5", "north", heading_correction_deg=90.0)

    published = _positions(event.array, event.start_time)
    rotated = _positions(event.true_array, event.start_time)
    np.testing.assert_allclose(published, plain.element_positions_m)
    np.testing.assert_allclose(rotated[:, 0], published[:, 0], atol=1e-9)
    # Clockwise from above: a step north becomes a step east.
    step = published[:, 1] - published[:, 0]
    np.testing.assert_allclose(
        rotated[:, 1] - rotated[:, 0], [step[1], -step[0], step[2]], atol=1e-9
    )


def test_sproul_noise_path_sits_at_the_antenna_near_the_surface(tmp_path) -> None:
    """The tow ship's own noise is a source at the GPS antenna, a few metres down."""
    _write_event_tree(tmp_path)
    event = SWellExEvent(tmp_path, "S5", "north")
    (path,) = event.sproul_noise_paths(np.array([0.0, 10.0]))
    assert path.metadata["label"] == "R/V Sproul radiated noise"
    assert float(path.states[0].state_vector[4]) == -SHIP_NOISE_DEPTH_M
    (antenna,) = event.sproul_track.position(np.array([0.0]))[1]
    assert float(path.states[0].state_vector[2]) == pytest.approx(antenna, abs=1.0)
