"""Download the SWellEx-96 HLA data set for ``processing_swellex96_hla_data.py``.

Fetches from https://swellex96.ucsd.edu into ``docs/SWellEx96``: the HLA recordings
(about 1 GB each, decompressed as they stream in), array positions, GPS and range files,
the S59 interferer track, CTD casts and the site's pages. Files already present and valid
are skipped, so an interrupted run can be restarted. Set what to fetch below, then run::

    python -I docs/SWellEx96_examples/download_swellex96.py
"""

import csv
import gzip
import hashlib
import json
import shutil
import struct
import sys
import tarfile
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from bluepebble.reader import read_sio_header

# Settings
ROOT = Path(__file__).resolve().parent.parent / "SWellEx96"
EVENTS = ["S5", "S59"]
ARRAYS = ["north", "south"]

DOWNLOAD_RECORDINGS = True  # False fetches only the small files: tracks, CTDs, positions
DOWNLOAD_VLA_TLA = False  # also fetch the vertical and tilted line array recordings
DOWNLOAD_BATHYMETRY = False  # also fetch the Bachman bathymetry and sediment database

BASE_URL = "https://swellex96.ucsd.edu"
USER_AGENT = "bluepebble-swellex96-downloader/1.0"
CHUNK_BYTES = 1 << 20
#: Free space to insist on before decompressing a recording.
MIN_FREE_BYTES = 1.5e9

#: HLA recordings by event and array: file name, folder, and documented good elements.
HLA_FILES = {
    ("S5", "north"): ("J1312340.hla.north.sio.gz", "HLA_North", 27),
    ("S5", "south"): ("J1312340.hla.south.sio.gz", "HLA_South", 28),
    ("S59", "north"): ("J1341145.hla.north.sio.gz", "HLA_North", 27),
    ("S59", "south"): ("J1341145.hla.south.sio.gz", "HLA_South", 28),
}
VLA_TLA_FILES = {
    "S5": [
        ("J1312315.vla.21els.sio.gz", "VLA", 21),
        ("J1312315.tla.22els.sio.gz", "TLA", 22),
    ],
    "S59": [
        ("J1341145.vla.21els.sio.gz", "VLA", 21),
        ("J1341145.tla.22els.sio.gz", "TLA", 22),
    ],
}

PLAIN_FILES = [
    ("downloads/positions_hlanorth.txt", "arrays/positions_hlanorth.txt"),
    ("downloads/positions_hlasouth.txt", "arrays/positions_hlasouth.txt"),
    ("downloads/positions_vla.txt", "arrays/positions_vla.txt"),
    ("downloads/sioread.m", "Matlab_read_routines/sioread.m"),
]

#: Tarballs: (url path, destination folder, folder whose presence means already extracted).
TARBALLS = [
    ("downloads/ctds.tar.gz", "env_data", "env_data/ctds"),
    ("downloads/gps.tar.gz", "nav", "nav/gps"),
    ("downloads/range.tar", "data", "data/S5/range"),
]
BATHYMETRY_TARBALL = ("downloads/bachmanDB.tar.gz", "env_data", "env_data/bachmanDB")

PAGES = [
    "index.htm",
    "events.htm",
    "s5.htm",
    "s59.htm",
    "arrays.htm",
    "vla.htm",
    "tla.htm",
    "hla_north.htm",
    "hla_south.htm",
    "environment.htm",
    "bachmandb.htm",
]
IMAGES = [
    "images/map_arrays.gif",
    "images/maps_s5.gif",
    "images/map_s59.gif",
    "images/plothlanorth.gif",
    "images/plothlasouth.gif",
    "images/sw96env.gif",
    "images/sw96ssps.gif",
    "images/srcrange_EventS5.jpg",
    "images/srcrange_EventS59.jpg",
]

#: Interferer fixes for Event S59, transcribed from the table on ``s59.htm``: radar range and
#: bearing from R/P FLIP, and the derived position and range and bearing from HLA North.
INTERFERER_S59 = [
    # time GMT, range from FLIP m, bearing from FLIP deg, lat, lon, range HLAN km, bearing HLAN deg
    ("11:45", 7937, 272, "32d40'24.129\"N", "117d26'41.646\"W", 8.068, 285.463),
    ("11:50", 6927, 268, "32d40'7.314\"N", "117d26'2.89\"W", 6.961, 283.563),
    ("11:55", 5917, 261, "32d39'45.137\"N", "117d25'21.478\"W", 5.766, 279.467),
    ("12:00", 5051, 254, "32d39'30.006\"N", "117d24'43.522\"W", 4.724, 275.855),
    ("12:05", 4185, 241, "32d39'9.355\"N", "117d23'57.653\"W", 3.507, 267.470),
    ("12:10", 3463, 224, "32d38'54.365\"N", "117d23'9.504\"W", 2.332, 254.662),
    ("12:15", 3319, 202, "32d38'35.341\"N", "117d22'24.904\"W", 1.621, 222.095),
    ("12:20", 3608, 180, "32d38'18.117\"N", "117d21'37.2\"W", 1.741, 174.846),
    ("12:25", 4474, 163, "32d37'56.348\"N", "117d20'47.018\"W", 2.815, 148.654),
    ("12:30", 5340, 152, "32d37'42.172\"N", "117d20'1.027\"W", 3.894, 136.845),
    ("12:35", 6350, 146, "32d37'24.326\"N", "117d19'20.989\"W", 5.024, 132.441),
    ("12:40", 7216, 141, "32d37'13.162\"N", "117d18'43.007\"W", 6.001, 128.477),
    ("12:45", 8514, 137, "32d36'53.051\"N", "117d17'54.484\"W", 7.382, 126.126),
    ("12:50", 9380, 132, "32d36'51.413\"N", "117d17'9.832\"W", 8.377, 121.702),
]


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=120)  # noqa: S310 (fixed https host)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


class _CountingReader:
    """File-like wrapper that reports download progress of the compressed stream."""

    def __init__(self, raw, label: str, total: int | None) -> None:
        self.raw, self.label, self.total, self.done = raw, label, total, 0

    def read(self, size: int = -1) -> bytes:
        block = self.raw.read(size)
        self.done += len(block)
        of_total = f" / {self.total / 1e6:.1f}" if self.total else ""
        sys.stdout.write(f"\r  {self.label}: {self.done / 1e6:8.1f}{of_total} MB")
        sys.stdout.flush()
        return block


def _sio_is_valid(path: Path, channels: int) -> bool:
    """Whether ``path`` is a complete SIO file with the expected number of channels."""
    if not path.exists():
        return False
    try:
        header = read_sio_header(path)
    except (ValueError, struct.error):
        return False
    expected_bytes = header.record_bytes * (header.num_records + 1)
    return header.num_channels == channels and path.stat().st_size == expected_bytes


def fetch_recording(name: str, destination: Path, channels: int) -> dict:
    """Stream ``downloads/<name>`` through gzip into ``destination``."""
    url = f"{BASE_URL}/downloads/{name}"
    if _sio_is_valid(destination, channels):
        print(f"  {destination.name}: present and valid, skipped")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(destination.parent).free
        if free < MIN_FREE_BYTES:
            raise RuntimeError(f"Only {free / 1e9:.1f} GB free; {name} needs about 1.5 GB.")
        partial = destination.with_suffix(destination.suffix + ".part")
        with _open(url) as response:
            total = int(response.headers.get("Content-Length") or 0) or None
            stream = gzip.GzipFile(fileobj=_CountingReader(response, name, total))
            with stream, partial.open("wb") as out:
                shutil.copyfileobj(stream, out, CHUNK_BYTES)
        print()
        partial.replace(destination)
        if not _sio_is_valid(destination, channels):
            raise RuntimeError(f"{destination} failed its header check after download.")
    header = read_sio_header(destination)
    return {
        "url": url,
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": _sha256(destination),
        "sio_header": {
            "num_channels": header.num_channels,
            "num_records": header.num_records,
            "record_bytes": header.record_bytes,
            "points_per_channel": header.points_per_channel,
            "comment": header.comment,
        },
    }


def fetch_plain(url_path: str, destination: Path) -> dict:
    """Download a small file as it is."""
    url = f"{BASE_URL}/{url_path}"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _open(url) as response, destination.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK_BYTES)
        print(f"  {destination.relative_to(destination.parents[1])}")
    return {
        "url": url,
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": _sha256(destination),
    }


def fetch_tarball(url_path: str, destination: Path, marker: Path) -> dict:
    """Download a tarball to a temporary file and extract it into ``destination``.

    Extraction uses tarfile's ``data`` filter, which refuses absolute paths, links out of
    ``destination`` and device files. It is skipped when ``marker`` already exists.
    """
    url = f"{BASE_URL}/{url_path}"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / Path(url_path).name
        with _open(url) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK_BYTES)
        digest = _sha256(archive)
        size = archive.stat().st_size
        if marker.exists():
            print(f"  {archive.name}: already extracted, skipped")
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(destination, filter="data")
            print(f"  extracted {archive.name} to {destination}")
    return {"url": url, "path": str(destination), "bytes": size, "sha256": digest}


def _dms_to_degrees(text: str) -> float:
    """Convert ``32d40'24.129"N`` to signed decimal degrees."""
    degrees, rest = text.split("d")
    minutes, rest = rest.split("'")
    seconds = rest.rstrip('"NSEW')
    value = float(degrees) + float(minutes) / 60.0 + float(seconds or 0) / 3600.0
    return -value if text[-1] in "SW" else value


def write_interferer_csv(destination: Path) -> None:
    """Write the S59 interferer table from the event page as CSV, in decimal degrees."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time_gmt",
                "range_from_flip_m",
                "bearing_from_flip_deg",
                "lat_deg",
                "lon_deg",
                "range_from_hlan_km",
                "bearing_from_hlan_deg",
            ]
        )
        for time, flip_range, flip_bearing, lat, lon, hlan_range, hlan_bearing in INTERFERER_S59:
            writer.writerow(
                [
                    time,
                    flip_range,
                    flip_bearing,
                    f"{_dms_to_degrees(lat):.7f}",
                    f"{_dms_to_degrees(lon):.7f}",
                    hlan_range,
                    hlan_bearing,
                ]
            )


def organise_range(root: Path) -> None:
    """Move ``data/RangeEventS5`` and ``data/RangeEventS59`` to ``data/<event>/range``."""
    for event in ("S5", "S59"):
        source = root / "data" / f"RangeEvent{event}"
        target = root / "data" / event / "range"
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(source)
            else:
                source.replace(target)


def main() -> None:
    """Fetch and organise everything the settings ask for."""
    root = ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("files", {})

    print("Reference pages and figures")
    for page in PAGES + IMAGES:
        manifest["files"][page] = fetch_plain(page, root / "Docs" / page)

    print("Array positions and reader")
    for url_path, relative in PLAIN_FILES:
        manifest["files"][url_path] = fetch_plain(url_path, root / relative)

    print("Tarballs")
    tarballs = TARBALLS + ([BATHYMETRY_TARBALL] if DOWNLOAD_BATHYMETRY else [])
    for url_path, relative, marker in tarballs:
        manifest["files"][url_path] = fetch_tarball(url_path, root / relative, root / marker)
    organise_range(root)
    write_interferer_csv(root / "data" / "S59" / "interferer_radar.csv")

    if DOWNLOAD_RECORDINGS:
        print("Array recordings (decompressed as they download)")
        for event in EVENTS:
            files = [HLA_FILES[(event, array)] for array in ARRAYS]
            if DOWNLOAD_VLA_TLA:
                files += VLA_TLA_FILES[event]
            for name, folder, channels in files:
                destination = root / "data" / event / folder / name.removesuffix(".gz")
                manifest["files"][f"downloads/{name}"] = fetch_recording(
                    name, destination, channels
                )
                manifest_path.write_text(json.dumps(manifest, indent=2))

    manifest["downloaded_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Done. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
