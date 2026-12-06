"""Load sessions straight from an S3 bucket.

A session stored in S3 has the same layout as a local one, e.g.

    s3://aind-open-data/calibration_2026-12-04_01-25-38/
        behavior/Logs/rig_input.json
        behavior/Olfactometer.harp/*.bin
        ...

`harp.create_reader` and the JSON loaders need real files on disk, and a
session is only a few MB, so an S3 URI is mirrored into a local cache
directory and every existing loader keeps working on that path untouched.

Typical use::

    from utils.data_loading import load_olf_and_alog
    base_path = "s3://aind-open-data/calibration_2026-12-04_01-25-38/"
    registers = load_olf_and_alog(base_path)   # downloads once, then cached

Needs boto3, a regular project dependency (``uv sync`` installs it).
"""

import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

verbose = True

#: Keys under the session prefix that are fetched by default: everything the
#: loaders read. Keeps a session that also carries video from pulling GBs.
DEFAULT_INCLUDE = ("behavior/",)

#: Top-level metadata files are small and handy, so grab them too.
DEFAULT_INCLUDE_PATTERN = re.compile(r"^[^/]+\.json$")

#: Just the files the odor-order check reads (~1.4 MB a session instead of ~150 MB):
#: the OdorValveState register (address 72) of every olfactometer, as reported by the
#: device and as commanded by the software, the software events with the orders and
#: site odors, and the rig / task-logic configuration.
CHECK_INCLUDE = (
    re.compile(r"^behavior/Olfactometer(Extension\d+)?\.harp/(device\.yml|Olfactometer(Extension\d+)?_72\.bin)$"),
    re.compile(r"^behavior/SoftwareEvents/(OdorChannel|ArmOdor|ActiveSite|IsEndValveCalibration)\.json$"),
    # what the software sent, to tell software faults (command late) from hardware ones
    re.compile(r"^behavior/HarpCommands/Olfactometer(Extension\d+)?\.harp/(device\.yml|Olfactometer(Extension\d+)?_72\.bin)$"),
    "behavior/Logs/rig_input.json",
    "behavior/Logs/tasklogic_input.json",
)

#: Overridable with the OLFCAL_S3_CACHE environment variable.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / ".s3_cache"


def is_s3_uri(path) -> bool:
    """True if `path` looks like an S3 URI (``s3://bucket/prefix``)."""
    return isinstance(path, str) and path.strip().lower().startswith("s3://")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split ``s3://bucket/some/prefix/`` into ``("bucket", "some/prefix")``.

    The trailing slash is optional and is stripped from the returned prefix.
    """
    parsed = urlparse(uri.strip())
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Not a valid S3 URI: {uri!r} (expected s3://bucket/prefix)")
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/").rstrip("/")
    if not prefix:
        raise ValueError(
            f"S3 URI {uri!r} points at a whole bucket. Give the session prefix, "
            "e.g. s3://aind-open-data/calibration_2026-12-04_01-25-38/"
        )
    return bucket, prefix


_CLIENT = None
_CLIENT_LOCK = threading.Lock()
_RESOLVED: dict = {}

#: Simultaneous HTTP connections the shared client may hold. Sized for
#: check_sessions' parallel downloads (default 8 workers) with headroom.
MAX_POOL_CONNECTIONS = 32


def _get_client():
    """Return an S3 client, falling back to anonymous access for public buckets.

    The default credential chain is tried first, so private buckets work for
    anyone with an AWS profile. If no credentials are configured, an unsigned
    client is returned instead, which is enough for public buckets such as
    aind-open-data. One client is shared by every thread (boto3 clients are
    thread-safe; creating one is not, hence the lock).
    """
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
    except ImportError as e:
        raise ImportError(
            "Reading sessions from S3 needs boto3, a project dependency: run `uv sync` "
            "(or `pip install boto3`)."
        ) from e

    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        session = boto3.session.Session()
        if session.get_credentials() is not None:
            config = Config(max_pool_connections=MAX_POOL_CONNECTIONS)
        else:
            if verbose:
                print("No AWS credentials found - using anonymous access (public buckets only)")
            config = Config(signature_version=UNSIGNED, max_pool_connections=MAX_POOL_CONNECTIONS)
        _CLIENT = session.client("s3", config=config)
        return _CLIENT


def _wanted(relative_key: str, include) -> bool:
    """Whether a key below the session prefix should be downloaded."""
    if include is None:
        return True
    for rule in include:
        if isinstance(rule, re.Pattern):
            if rule.search(relative_key):
                return True
        elif relative_key.startswith(rule):
            return True
    return bool(DEFAULT_INCLUDE_PATTERN.match(relative_key))


def cache_path_for(uri: str, cache_dir=None) -> Path:
    """Local directory an S3 session URI is mirrored into (not created here)."""
    bucket, prefix = parse_s3_uri(uri)
    root = Path(cache_dir or os.environ.get("OLFCAL_S3_CACHE") or DEFAULT_CACHE_DIR)
    return root / bucket / prefix


def download_session(
    uri: str,
    cache_dir: str | os.PathLike | None = None,
    include: tuple | None = DEFAULT_INCLUDE,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    """Mirror an S3 session prefix into a local cache directory and return it.

    Parameters
    ----------
    uri
        ``s3://bucket/session_prefix``.
    cache_dir
        Where to mirror. Defaults to the ``OLFCAL_S3_CACHE`` environment
        variable, else ``<repo>/data/.s3_cache``.
    include
        What to download, relative to the session: string entries are key
        prefixes, compiled regexes are searched in the key. Top-level JSON
        metadata is always included. ``None`` downloads the whole session;
        :data:`CHECK_INCLUDE` downloads only what the odor-order check needs.
    force
        Re-download even if a local file of the same size is already cached,
        and ignore the per-process memo of already-synced sessions.
    quiet
        Skip the "session ready" summary line (used by parallel batch downloads).
    """
    bucket, prefix = parse_s3_uri(uri)
    local_root = cache_path_for(uri, cache_dir)

    # A session is immutable once uploaded, so one sync per process is enough:
    # later calls skip the listing entirely instead of re-checking every key.
    memo_key = (bucket, prefix, str(local_root), include)
    if not force and memo_key in _RESOLVED:
        return _RESOLVED[memo_key]

    client = _get_client()

    downloaded = bytes_pulled = skipped = 0
    found_any = False

    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for obj in page.get("Contents", []):
            found_any = True
            key = obj["Key"]
            relative = key[len(prefix) + 1:]
            if not relative or key.endswith("/"):
                continue  # directory marker
            if not _wanted(relative, include):
                continue

            destination = local_root / relative
            if (
                not force
                and destination.exists()
                and destination.stat().st_size == obj["Size"]
            ):
                skipped += 1
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(destination))
            downloaded += 1
            bytes_pulled += obj["Size"]

    if not found_any:
        raise FileNotFoundError(
            f"No objects found at {uri}. Check the bucket and session prefix."
        )
    if downloaded == 0 and skipped == 0:
        raise FileNotFoundError(
            f"Nothing matched include={include} under {uri}. "
            "Pass include=None to download the whole session."
        )

    if verbose and not quiet:
        print(
            f"S3 session ready at {local_root} "
            f"({downloaded} file(s) downloaded, {bytes_pulled / 1e6:.1f} MB; "
            f"{skipped} already cached)"
        )
    _RESOLVED[memo_key] = local_root
    return local_root


def resolve_session(path, **kwargs) -> str:
    """Return a local path for `path`, downloading it first if it is an S3 URI.

    A local path is passed through untouched, so loaders can call this on
    entry and keep accepting ordinary folders. Extra keyword arguments go to
    :func:`download_session`.
    """
    if is_s3_uri(path):
        return str(download_session(path, **kwargs))
    return path


# -----------------------------
# Finding sessions
# -----------------------------

#: AIND's public metadata database (DocDB), read-only REST endpoint. Holds the
#: metadata of every uploaded asset, including the acquisition.json fields.
METADATA_API = "https://api.allenneuraldynamics.org/v2/metadata_index/data_assets"

_SORT_FIELDS = {
    "upload": "data_description.creation_time",
    "acquisition": "acquisition.acquisition_start_time",
}


def _match(values):
    """A single value matches exactly; a list/tuple matches any of its values."""
    if isinstance(values, (list, tuple, set)):
        return {"$in": [str(v) for v in values]}
    return str(values)


def find_sessions(
    acquisition_type: str | list[str] | None = None,
    instrument_id: str | list[str] | None = None,
    subject_id: str | None = None,
    limit: int = 10,
    sort_by: str = "upload",
    raw_only: bool = True,
    extra_filter: dict | None = None,
) -> list[dict]:
    """Query AIND's metadata database for sessions, newest first.

    Filters on the same fields as a session's acquisition.json, e.g.
    ``find_sessions("AindVrForaging", "FRG.13-A")``. ``acquisition_type`` and
    ``instrument_id`` also accept lists, matching any of the values.

    Parameters
    ----------
    sort_by
        ``"upload"`` (default; ``data_description.creation_time``) or
        ``"acquisition"`` (``acquisition.acquisition_start_time``). They usually
        agree on the newest session but can disagree further down the list.
    raw_only
        Keep raw sessions only, dropping derived assets such as
        ``<session>_processed-behavior_<date>``.
    extra_filter
        Further MongoDB-style conditions, merged into the query.

    Returns
    -------
    list of dict
        ``name``, ``uri`` (s3://...), ``acquisition_type``, ``instrument_id``,
        ``subject_id``, ``acquired`` and ``uploaded`` for each match. A ``uri``
        in ``aind-private-data`` needs AWS credentials to download.
    """
    import json
    import urllib.parse
    import urllib.request

    if sort_by not in _SORT_FIELDS:
        raise ValueError(f"sort_by must be one of {list(_SORT_FIELDS)}, got {sort_by!r}")

    query = {}
    if acquisition_type:
        query["acquisition.acquisition_type"] = _match(acquisition_type)
    if instrument_id:
        query["acquisition.instrument_id"] = _match(instrument_id)
    if subject_id:
        query["acquisition.subject_id"] = str(subject_id)
    if raw_only:
        query["data_description.data_level"] = "raw"
    if extra_filter:
        query.update(extra_filter)
    if not query:
        raise ValueError("Give at least one filter, e.g. acquisition_type or instrument_id.")

    projection = {
        "_id": 0, "name": 1, "location": 1,
        "acquisition.acquisition_type": 1, "acquisition.instrument_id": 1,
        "acquisition.subject_id": 1, "acquisition.acquisition_start_time": 1,
        "data_description.creation_time": 1,
    }
    params = urllib.parse.urlencode({
        "filter": json.dumps(query),
        "projection": json.dumps(projection),
        "sort": json.dumps({_SORT_FIELDS[sort_by]: -1}),
        "limit": int(limit),
    })
    with urllib.request.urlopen(f"{METADATA_API}?{params}", timeout=60) as response:
        docs = json.load(response)

    sessions = []
    for doc in docs:
        acq = doc.get("acquisition") or {}
        sessions.append({
            "name": doc.get("name"),
            "uri": doc.get("location"),
            "acquisition_type": acq.get("acquisition_type"),
            "instrument_id": acq.get("instrument_id"),
            "subject_id": acq.get("subject_id"),
            "acquired": acq.get("acquisition_start_time"),
            "uploaded": (doc.get("data_description") or {}).get("creation_time"),
        })
    return sessions


def latest_sessions(
    acquisition_type: str | list[str] | None = None,
    instrument_ids: str | list[str] | None = None,
    n_past_sessions: int = 1,
    sort_by: str = "upload",
    **kwargs,
) -> list[dict]:
    """The ``n_past_sessions`` newest sessions matching the filters, newest first.

    ``n_past_sessions`` counts in total across every rig in ``instrument_ids``,
    so a rig that uploaded nothing recently may not appear. Both filters accept
    a single value or a list::

        latest_sessions(["AindVrForaging", "OlfactometerCalibration"],
                        ["FRG.13-A", "FRG.13-B"], n_past_sessions=10)

    Returns the same dicts as :func:`find_sessions` (``name``, ``uri``, ...).
    """
    found = find_sessions(acquisition_type, instrument_ids, limit=n_past_sessions,
                          sort_by=sort_by, **kwargs)
    if not found:
        raise LookupError(
            f"No sessions found for acquisition_type={acquisition_type!r}, "
            f"instrument_ids={instrument_ids!r}."
        )
    if verbose:
        print(f"Found {len(found)} session(s), newest by {sort_by}:")
        for s_ in found:
            print(f"  {s_['instrument_id']:<10} {s_['acquisition_type']:<24} {s_['name']}")
    return found


def latest_session(acquisition_type: str | list[str] | None = None,
                   instrument_id: str | list[str] | None = None,
                   sort_by: str = "upload", **kwargs) -> str:
    """S3 URI of the single newest session matching the filters (see :func:`latest_sessions`)."""
    found = find_sessions(acquisition_type, instrument_id, limit=1, sort_by=sort_by, **kwargs)
    if not found:
        raise LookupError(
            f"No sessions found for acquisition_type={acquisition_type!r}, "
            f"instrument_id={instrument_id!r}."
        )
    session = found[0]
    if verbose:
        print(f"Latest session: {session['name']} (acquired {session['acquired']}, "
              f"uploaded {session['uploaded']})")
    return session["uri"]
