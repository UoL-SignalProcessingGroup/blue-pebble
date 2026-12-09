"""Tests for NMEA position-sentence parsing."""

from __future__ import annotations

from datetime import date

import pytest

from bluepebble.reader.nmea import (
    parse_date,
    parse_latlon,
    parse_position_sentence,
    parse_time_of_day,
    split_sentence,
)

# Synthetic sentences for one fix at the SWellEx-96 HLA North (32 39.24 N, 117 21.72 W).
# The checksums are not checked, so they are placeholders.
GGA = "$GPGGA,114500.0,3239.24000,N,11721.72000,W,1,08,1.0,0.0,M,-35.0,M,,*00"
RMC = "$GPRMC,114500.0,A,3239.24000,N,11721.72000,W,005.0,012.5,130596,013.0,E,A*00"
GLL = "$GPGLL,3239.24000,N,11721.72000,W,114500.0,A,A*00"
LAT = 32.0 + 39.24 / 60.0
LON = -(117.0 + 21.72 / 60.0)


def _fields(sentence: str) -> list[str]:
    return split_sentence(sentence)


class TestFieldParsing:
    """Parsing of individual NMEA field formats."""

    def test_split_sentence_drops_checksum(self):
        """Splitting a sentence should strip its trailing checksum."""
        assert _fields(GGA)[-1] == ""
        assert "*" not in "".join(_fields(GGA))

    @pytest.mark.parametrize(
        ("value", "hemisphere", "expected"),
        [
            ("3239.24000", "N", LAT),
            ("11721.72000", "W", LON),
            ("3239.24000", "S", -LAT),
            ("11721.72000", "E", -LON),
        ],
    )
    def test_parse_latlon_handles_both_hemispheres(self, value, hemisphere, expected):
        """Degrees/minutes should convert with the correct sign per hemisphere."""
        assert parse_latlon(value, hemisphere) == pytest.approx(expected, abs=1e-9)

    def test_parse_latlon_returns_none_for_empty_fields(self):
        """An empty value or hemisphere yields no position."""
        assert parse_latlon("", "N") is None
        assert parse_latlon("3239.24", "") is None

    def test_parse_time_of_day(self):
        """An hhmmss.ss field becomes seconds since midnight."""
        assert parse_time_of_day("114500.5") == pytest.approx(11 * 3600 + 45 * 60 + 0.5)

    @pytest.mark.parametrize("value", ["", "1145", "abcdef"])
    def test_parse_time_of_day_rejects_malformed(self, value):
        """Short or non-numeric time fields yield None."""
        assert parse_time_of_day(value) is None

    def test_parse_date_resolves_two_digit_year(self):
        """Two-digit years resolve the way NMEA receivers do."""
        assert parse_date("130596") == date(1996, 5, 13)
        assert parse_date("190214") == date(2014, 2, 19)

    @pytest.mark.parametrize("value", ["", "13059", "999999"])
    def test_parse_date_rejects_malformed(self, value):
        """Wrong-length or impossible dates yield None."""
        assert parse_date(value) is None


class TestPositionSentences:
    """Decoding of GGA, RMC and GLL position sentences."""

    def test_all_three_types_agree_on_position(self):
        """GGA, RMC and GLL of one fix should decode identically."""
        fixes = [parse_position_sentence(_fields(s)) for s in (GGA, RMC, GLL)]
        for fix in fixes:
            assert fix is not None
            assert fix.lat_deg == pytest.approx(LAT, abs=1e-9)
            assert fix.lon_deg == pytest.approx(LON, abs=1e-9)
            assert fix.utc_time_of_day_s == pytest.approx(11 * 3600 + 45 * 60)

    def test_only_rmc_carries_motion_and_date(self):
        """Speed, course, date and variation come from RMC alone."""
        rmc = parse_position_sentence(_fields(RMC))
        assert rmc is not None
        assert rmc.sog_kn == pytest.approx(5.0)
        assert rmc.cog_deg == pytest.approx(12.5)
        assert rmc.date_utc == date(1996, 5, 13)
        assert rmc.magnetic_variation_deg == pytest.approx(13.0)

        gga = parse_position_sentence(_fields(GGA))
        assert gga is not None
        assert gga.sog_kn is None
        assert gga.cog_deg is None
        assert gga.date_utc is None

    def test_west_variation_is_negative(self):
        """West magnetic variation is reported as a negative angle."""
        west = parse_position_sentence(_fields(RMC.replace(",013.0,E,", ",013.0,W,")))
        assert west is not None
        assert west.magnetic_variation_deg == pytest.approx(-13.0)

    def test_resolution_follows_reported_decimal_places(self):
        """Reported decimals set the quantisation a source is credited with."""
        fine = parse_position_sentence(_fields(GGA))
        coarse = parse_position_sentence(
            _fields("$GPGGA,114500.0,3239.240,N,11721.720,W,1,08,1.0,0.0,M,-35.0,M,,*00")
        )
        assert fine is not None and coarse is not None
        assert fine.resolution_m == pytest.approx(1852.0 * 1e-5)
        assert coarse.resolution_m == pytest.approx(1852.0 * 1e-3)

    def test_non_position_sentences_are_ignored(self):
        """Sentences without a position decode to None."""
        vtg = "$GPVTG,012.5,T,359.5,M,005.0,N,009.3,K,A"
        assert parse_position_sentence(_fields(vtg)) is None
        assert parse_position_sentence([]) is None

    def test_truncated_sentence_returns_none(self):
        """A sentence cut short of its longitude yields None."""
        assert parse_position_sentence(_fields("$GPGGA,114500.0,3239.24000")) is None

    def test_malformed_position_returns_none(self):
        """Non-numeric coordinates yield None rather than raising."""
        assert parse_position_sentence(_fields("$GPGGA,114500.0,abcd.ef,N,xyz,W,1")) is None
