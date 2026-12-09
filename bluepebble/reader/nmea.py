"""NMEA 0183 position-sentence parsing, independent of any recorder's format.

:class:`PositionFix` reports the quantisation set by the talker's decimal places as
``resolution_m``, so sources of different quality can be ranked.
"""

from dataclasses import dataclass
from datetime import date
from typing import TypeAlias

#: One minute of latitude, in metres. Converts "decimal places of a minute" into the
#: quantisation step of a reported position.
METRES_PER_MINUTE = 1852.0

# Sentence type -> (index of the latitude field, index of the longitude field); the
# hemisphere character always follows in the next field.
_POSITION_FIELDS = {"GGA": (2, 4), "RMC": (3, 5), "GLL": (1, 3)}

NmeaSentence: TypeAlias = str


@dataclass(frozen=True)
class PositionFix:
    """One decoded GGA/RMC/GLL position sentence.

    Attributes
    ----------
    lat_deg, lon_deg : float
        Position in signed decimal degrees (north and east positive).
    sentence_type : str
        Three-letter sentence type, one of ``"GGA"``, ``"RMC"`` or ``"GLL"``.
    utc_time_of_day_s : float or None
        UTC seconds since midnight as reported in the sentence, or ``None`` when the
        sentence carried no time field.
    sog_kn, cog_deg : float or None
        Speed over ground in knots and course over ground in degrees true. Only RMC
        carries these.
    magnetic_variation_deg : float or None
        Magnetic variation in degrees, east positive. Only RMC carries this.
    date_utc : datetime.date or None
        UTC date of the fix. Only RMC carries this, and it is the only thing in the
        stream that says which day a seconds-since-midnight stamp belongs to.
    resolution_m : float
        Position quantisation implied by the decimal places the talker reported.

    """

    lat_deg: float
    lon_deg: float
    sentence_type: str
    utc_time_of_day_s: float | None = None
    sog_kn: float | None = None
    cog_deg: float | None = None
    magnetic_variation_deg: float | None = None
    date_utc: date | None = None
    resolution_m: float = METRES_PER_MINUTE


def split_sentence(sentence: NmeaSentence) -> list[str]:
    """Split an NMEA sentence into fields, discarding the checksum.

    Parameters
    ----------
    sentence : str
        A complete sentence including its leading ``$`` or ``!``.

    Returns
    -------
    list of str
        Comma-separated fields, with the leading delimiter retained on the first field
        and any ``*hh`` checksum removed from the last.

    """
    return sentence.split("*", 1)[0].split(",")


def parse_latlon(value: str, hemisphere: str) -> float | None:
    """Convert an NMEA ``ddmm.mmmm`` / ``dddmm.mmmm`` pair into signed decimal degrees.

    Parameters
    ----------
    value : str
        Degrees and minutes run together, e.g. ``"5044.21370"``.
    hemisphere : str
        One of ``"N"``, ``"S"``, ``"E"`` or ``"W"``.

    Returns
    -------
    float or None
        Signed decimal degrees, or ``None`` if either field was empty.

    Raises
    ------
    ValueError
        If ``value`` is non-empty but not a valid degrees/minutes number.

    """
    if not value or not hemisphere:
        return None
    dot = value.index(".")
    degree_digits = dot - 2
    degrees = float(value[:degree_digits])
    minutes = float(value[degree_digits:])
    decimal = degrees + minutes / 60.0
    return -decimal if hemisphere in ("S", "W") else decimal


def parse_time_of_day(value: str) -> float | None:
    """Convert an NMEA ``hhmmss.ss`` field into UTC seconds since midnight.

    Parameters
    ----------
    value : str
        Time field, e.g. ``"124409.1"``.

    Returns
    -------
    float or None
        Seconds since midnight UTC, or ``None`` if the field was empty or malformed.

    """
    if len(value) < 6:
        return None
    try:
        return int(value[0:2]) * 3600 + int(value[2:4]) * 60 + float(value[4:])
    except ValueError:
        return None


def parse_date(value: str) -> date | None:
    """Convert an NMEA ``ddmmyy`` date field into a :class:`datetime.date`.

    Two-digit years are resolved the way NMEA 0183 receivers do: 70-99 map to the
    1900s and 00-69 to the 2000s.

    Parameters
    ----------
    value : str
        Date field, e.g. ``"190214"``.

    Returns
    -------
    datetime.date or None
        The decoded date, or ``None`` if the field was empty or malformed.

    """
    if len(value) != 6 or not value.isdigit():
        return None
    day, month, year = int(value[0:2]), int(value[2:4]), int(value[4:6])
    year += 1900 if year >= 70 else 2000
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_position_sentence(fields: list[str]) -> PositionFix | None:
    """Decode a GGA, RMC or GLL sentence into a :class:`PositionFix`.

    Parameters
    ----------
    fields : list of str
        Sentence fields as returned by :func:`split_sentence`.

    Returns
    -------
    PositionFix or None
        The decoded fix, or ``None`` if the sentence is not a position sentence, is
        truncated, or carries no usable position.

    """
    if not fields:
        return None

    sentence_type = fields[0][-3:]
    indices = _POSITION_FIELDS.get(sentence_type)
    if indices is None:
        return None

    lat_index, lon_index = indices
    if len(fields) <= lon_index + 1:
        return None

    try:
        lat = parse_latlon(fields[lat_index], fields[lat_index + 1])
        lon = parse_latlon(fields[lon_index], fields[lon_index + 1])
    except (ValueError, IndexError):
        return None
    if lat is None or lon is None:
        return None

    # RMC puts the fix time in field 1 like the others, but GLL puts it after the
    # position; both are still the first field that looks like hhmmss.
    time_index = 5 if sentence_type == "GLL" else 1
    utc_s = parse_time_of_day(fields[time_index]) if len(fields) > time_index else None

    # RMC field layout: 7 = speed over ground, 8 = course over ground, 9 = date as
    # ddmmyy, 10 = magnetic variation, 11 = its E/W direction.
    sog_kn = cog_deg = variation_deg = None
    date_utc = None
    if sentence_type == "RMC" and len(fields) >= 9:
        try:
            sog_kn = float(fields[7]) if fields[7] else None
            cog_deg = float(fields[8]) if fields[8] else None
        except ValueError:
            sog_kn = cog_deg = None
        if len(fields) >= 10:
            date_utc = parse_date(fields[9])
        if len(fields) >= 12 and fields[10] and fields[11]:
            try:
                variation_deg = float(fields[10])
            except ValueError:
                variation_deg = None
            else:
                if fields[11].upper().startswith("W"):
                    variation_deg = -variation_deg

    decimals = len(fields[lat_index].partition(".")[2])
    return PositionFix(
        lat_deg=lat,
        lon_deg=lon,
        sentence_type=sentence_type,
        utc_time_of_day_s=utc_s,
        sog_kn=sog_kn,
        cog_deg=cog_deg,
        magnetic_variation_deg=variation_deg,
        date_utc=date_utc,
        resolution_m=METRES_PER_MINUTE * 10.0**-decimals,
    )
