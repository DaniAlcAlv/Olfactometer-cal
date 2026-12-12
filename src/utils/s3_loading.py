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

Uses boto3 when it is installed (a regular project dependency), which also
reaches private buckets with an AWS profile. Without boto3 (e.g. a browser
build of the viewer under Pyodide) public buckets are read over plain HTTPS
instead; set ``OLFCAL_S3_BACKEND=https`` to force that path.
"""

import os
import re
import threading
import time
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

#: What the session viewer reads: the PID trace (AnalogData, address 33), the
#: olfactometer's target flow (47), measured flow per channel in ml/min (48-52) and
#: valve registers (72, 73), the command log of those valves, the software events
#: and the JSON documents. The raw flowmeter ADC (33, ~45 MB in a VR session) is skipped.
VIEW_INCLUDE = (
    re.compile(r"^behavior/AnalogInput\.harp/(device\.yml|AnalogInput_33\.bin)$"),
    re.compile(r"^behavior/Olfactometer(Extension\d+)?\.harp/"
               r"(device\.yml|Olfactometer(Extension\d+)?_(47|48|49|50|51|52|72|73)\.bin)$"),
    re.compile(r"^behavior/HarpCommands/Olfactometer(Extension\d+)?\.harp/"
               r"(device\.yml|Olfactometer(Extension\d+)?_72\.bin)$"),
    re.compile(r"^behavior/SoftwareEvents/(OdorChannel|ArmOdor|ActiveSite|IsEndValveCalibration)\.json$"),
    re.compile(r"^behavior/Logs/[^/]+\.json$"),
)


#: What the notebook loaders in data_loading read, by loader.
LOGS_INCLUDE = (re.compile(r"^behavior/Logs/[^/]+\.json$"),)
OLF_INCLUDE = (re.compile(r"^behavior/Olfactometer(Extension\d+)?\.harp/"),)
OLF_ALOG_INCLUDE = OLF_INCLUDE + ("behavior/AnalogInput.harp/",)


def device_include(harp_name: str) -> tuple:
    """Everything of one device folder, e.g. ``device_include("Olfactometer.harp")``."""
    return (f"behavior/{harp_name.strip('/')}/",)


def events_include(register: str) -> tuple:
    """One software-event file, e.g. ``events_include("ActivePatch")``."""
    return (f"behavior/SoftwareEvents/{register}.json",)


def _default_cache_dir() -> Path:
    """``<repo>/data/.s3_cache`` in a checkout; a temp folder when that is not writable
    (installed package, browser build)."""
    repo_cache = Path(__file__).resolve().parents[2] / "data" / ".s3_cache"
    try:
        repo_cache.mkdir(parents=True, exist_ok=True)
        return repo_cache
    except OSError:
        import tempfile
        return Path(tempfile.gettempdir()) / "olfcal_s3_cache"


#: Overridable with the OLFCAL_S3_CACHE environment variable.
DEFAULT_CACHE_DIR = _default_cache_dir()

#: Everything some part of the repo reads: what trim_cache keeps.
USED_INCLUDE = VIEW_INCLUDE + CHECK_INCLUDE + LOGS_INCLUDE + OLF_ALOG_INCLUDE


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
#: check_sessions' 8 parallel sessions, each fetching a few files at once.
MAX_POOL_CONNECTIONS = 64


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


def _use_https() -> bool:
    """Plain HTTPS instead of boto3: forced by OLFCAL_S3_BACKEND=https, or when boto3
    is not installed."""
    backend = os.environ.get("OLFCAL_S3_BACKEND", "").lower()
    if backend in ("https", "http"):
        return True
    if backend == "boto3":
        return False
    try:
        import boto3  # noqa: F401
        return False
    except ImportError:
        return True


def _https_url(bucket: str, key: str = "") -> str:
    from urllib.parse import quote
    return f"https://{bucket}.s3.amazonaws.com/{quote(key)}"


def _list_objects_https(bucket: str, prefix: str):
    """Yield ``{"Key", "Size"}`` for every object under `prefix`, via S3's public REST
    API (ListObjectsV2). Only works on public buckets."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        url = _https_url(bucket) + "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())
        for item in root.findall("s3:Contents", ns):
            yield {"Key": item.findtext("s3:Key", namespaces=ns),
                   "Size": int(item.findtext("s3:Size", namespaces=ns))}
        if root.findtext("s3:IsTruncated", namespaces=ns) != "true":
            return
        token = root.findtext("s3:NextContinuationToken", namespaces=ns)


def _download_https(bucket: str, key: str, destination: Path) -> None:
    import shutil
    import urllib.request
    with urllib.request.urlopen(_https_url(bucket, key), timeout=120) as response, \
            open(destination, "wb") as f:
        shutil.copyfileobj(response, f)


def _list_objects(bucket: str, prefix: str):
    """Yield ``{"Key", "Size"}`` for every object under `prefix` (boto3 or HTTPS)."""
    if _use_https():
        yield from _list_objects_https(bucket, prefix)
        return
    client = _get_client()
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield {"Key": obj["Key"], "Size": obj["Size"]}


def _download(bucket: str, key: str, destination: Path) -> None:
    if _use_https():
        _download_https(bucket, key, destination)
    else:
        _get_client().download_file(bucket, key, str(destination))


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


#: Files the notebooks write into a session folder (utils.data_saving; read back by
#: "Summary analysis"). They are not on S3, so trimming, the size cap and clear_cache
#: never delete them.
USER_OUTPUTS = ("summary.csv", "pulses.png")

#: Cache sub-folders next to the bucket folders.
RESULTS_DIR = "_results"
DOCDB_DIR = "_docdb"


def cache_root(cache_dir=None) -> Path:
    """Cache folder: `cache_dir`, else OLFCAL_S3_CACHE, else ``<repo>/data/.s3_cache``.

    Layout: ``<root>/<bucket>/<session>/`` raw files, ``<root>/_results/`` saved analyses
    (utils.pipeline), ``<root>/_docdb/`` cached session lists.
    """
    return Path(cache_dir or os.environ.get("OLFCAL_S3_CACHE") or DEFAULT_CACHE_DIR)


def cache_path_for(uri: str, cache_dir=None) -> Path:
    """Local directory an S3 session URI is mirrored into (not created here)."""
    bucket, prefix = parse_s3_uri(uri)
    return cache_root(cache_dir) / bucket / prefix


#: Files downloaded at once within one session (one at a time in the browser).
DOWNLOAD_WORKERS = 8

#: Marker whose modification time records when a cached session was last used.
LAST_USED = ".last_used"


def _touch(folder: Path) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / LAST_USED).touch()
    except OSError:
        pass


def _threads_available() -> bool:
    import sys
    return sys.platform != "emscripten"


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
        :data:`CHECK_INCLUDE` downloads only what the odor-order check needs,
        :data:`VIEW_INCLUDE` what the session viewer needs.
    force
        Re-download even if a local file of the same size is already cached,
        and ignore the per-process memo of already-synced sessions.
    quiet
        Skip the "session ready" summary line (used by parallel batch downloads).

    Files are fetched :data:`DOWNLOAD_WORKERS` at a time. Afterwards the cache is
    trimmed to its size cap (:func:`enforce_cache_limit`), never touching this session.
    """
    bucket, prefix = parse_s3_uri(uri)
    local_root = cache_path_for(uri, cache_dir)

    # A session is immutable once uploaded, so one sync per process is enough:
    # later calls skip the listing entirely instead of re-checking every key
    # (unless the cap evicted the session in the meantime).
    memo_key = (bucket, prefix, str(local_root), include)
    if not force and memo_key in _RESOLVED and local_root.is_dir():
        _touch(local_root)
        return _RESOLVED[memo_key]

    todo, skipped, found_any = [], 0, False
    for obj in _list_objects(bucket, prefix + "/"):
        found_any = True
        key = obj["Key"]
        relative = key[len(prefix) + 1:]
        if not relative or key.endswith("/"):
            continue  # directory marker
        if not _wanted(relative, include):
            continue
        destination = local_root / relative
        if not force and destination.exists() and destination.stat().st_size == obj["Size"]:
            skipped += 1
            continue
        todo.append((key, destination, obj["Size"]))

    if not found_any:
        raise FileNotFoundError(
            f"No objects found at {uri}. Check the bucket and session prefix."
        )
    if not todo and skipped == 0:
        raise FileNotFoundError(
            f"Nothing matched include={include} under {uri}. "
            "Pass include=None to download the whole session."
        )

    def fetch(item):
        key, destination, _ = item
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        _download(bucket, key, partial)
        os.replace(partial, destination)      # never leave a truncated file behind

    if len(todo) > 1 and _threads_available():
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(DOWNLOAD_WORKERS, len(todo))) as pool:
            list(pool.map(fetch, todo))
    else:
        for item in todo:
            fetch(item)

    bytes_pulled = sum(size for *_, size in todo)
    if verbose and not quiet:
        print(
            f"S3 session ready at {local_root} "
            f"({len(todo)} file(s) downloaded, {bytes_pulled / 1e6:.1f} MB; "
            f"{skipped} already cached)"
        )
    _touch(local_root)
    _RESOLVED[memo_key] = local_root
    if todo:
        enforce_cache_limit(cache_dir, keep=(local_root,))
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


def list_devices(uri: str) -> list[str]:
    """Harp device folders (``*.harp``) in a session's behavior/, from the bucket listing."""
    bucket, prefix = parse_s3_uri(uri)
    devices = set()
    for obj in _list_objects(bucket, prefix + "/behavior/"):
        parts = obj["Key"][len(prefix) + 1:].split("/")
        if len(parts) > 2 and parts[1].endswith(".harp"):
            devices.add(parts[1])
    return sorted(devices)


# -----------------------------
# Cache size
# -----------------------------

#: Cache size cap in MB; override with OLFCAL_S3_CACHE_MAX_MB (0 = no cap).
DEFAULT_CACHE_MAX_MB = 200

_EVICT_LOCK = threading.Lock()


def _cache_max_bytes() -> float:
    value = os.environ.get("OLFCAL_S3_CACHE_MAX_MB")
    mb = float(value) if value not in (None, "") else DEFAULT_CACHE_MAX_MB
    return mb * 1e6 if mb > 0 else float("inf")


def _folder_size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _last_used(folder: Path) -> float:
    marker = folder / LAST_USED
    try:
        return marker.stat().st_mtime if marker.exists() else folder.stat().st_mtime
    except OSError:
        return 0.0


def _cache_entries(root: Path) -> list[dict]:
    """Every cached item: raw session folders and saved analyses, with size and last use."""
    entries = []
    if not root.is_dir():
        return entries
    for bucket in root.iterdir():
        if not bucket.is_dir() or bucket.name.startswith("_"):
            continue
        for session in bucket.iterdir():
            if session.is_dir():
                entries.append({"kind": "raw", "path": session, "name": session.name,
                                "bytes": _folder_size(session), "last_used": _last_used(session)})
    results = root / RESULTS_DIR
    if results.is_dir():
        for f in results.rglob("*.pkl.gz"):
            entries.append({"kind": "result", "path": f, "name": f.parent.name,
                            "bytes": f.stat().st_size, "last_used": f.stat().st_mtime})
    return entries


def cache_info(cache_dir=None):
    """Summary of the cache as a DataFrame (one row per raw session / saved analysis),
    newest use first. ``df["MB"].sum()`` is the total."""
    import pandas as pd
    from datetime import datetime
    rows = [{"kind": e["kind"], "session": e["name"], "MB": round(e["bytes"] / 1e6, 2),
             "last_used": datetime.fromtimestamp(e["last_used"]).strftime("%Y-%m-%d %H:%M")}
            for e in _cache_entries(cache_root(cache_dir))]
    df = pd.DataFrame(rows, columns=["kind", "session", "MB", "last_used"])
    return df.sort_values("last_used", ascending=False).reset_index(drop=True)


def _remove(path: Path) -> int:
    """Delete a cache entry, except the notebook outputs in it (USER_OUTPUTS at a session
    root). Returns the bytes freed."""
    import shutil
    freed = 0
    if path.is_dir():
        kept = [path / name for name in USER_OUTPUTS if (path / name).is_file()]
        if not kept:
            freed = _folder_size(path)
            shutil.rmtree(path, ignore_errors=True)
        else:
            for f in [f for f in path.rglob("*") if f.is_file() and f not in kept]:
                freed += f.stat().st_size
                f.unlink(missing_ok=True)
            for d in sorted((d for d in path.rglob("*") if d.is_dir()), reverse=True):
                if not any(d.iterdir()):
                    d.rmdir()
    elif path.is_file():
        freed = path.stat().st_size
        path.unlink(missing_ok=True)
    for key in [k for k, v in _RESOLVED.items() if Path(v) == path]:
        del _RESOLVED[key]
    return freed


def enforce_cache_limit(cache_dir=None, max_bytes=None, keep=()) -> list[str]:
    """Delete least-recently-used cache entries until the cache fits its cap.

    Raw session folders go first (they can be downloaded again), saved analyses last
    (they let the viewer reopen a session without its raw files). Folders in `keep`
    are never deleted. Returns what was removed.
    """
    limit = _cache_max_bytes() if max_bytes is None else max_bytes
    if limit == float("inf"):
        return []
    keep = {Path(k).resolve() for k in keep}
    with _EVICT_LOCK:
        entries = _cache_entries(cache_root(cache_dir))
        total = sum(e["bytes"] for e in entries)
        removed = []
        order = sorted(entries, key=lambda e: (e["kind"] != "raw", e["last_used"]))
        for e in order:
            if total <= limit:
                break
            if e["path"].resolve() in keep:
                continue
            freed = _remove(e["path"])
            if not freed:
                continue                                 # only notebook outputs left
            total -= freed
            removed.append(f"{e['kind']}: {e['name']} ({freed / 1e6:.1f} MB)")
    if removed and verbose:
        print(f"Cache over {limit / 1e6:.0f} MB: removed {len(removed)} least-recently-used item(s)")
    return removed


def clear_cache(cache_dir=None, raw: bool = True, results: bool = True, docdb: bool = True) -> None:
    """Empty the cache (or only its raw files / saved analyses / session lists).
    Notebook outputs in session folders (USER_OUTPUTS) are kept."""
    root = cache_root(cache_dir)
    for e in _cache_entries(root):
        if (e["kind"] == "raw" and raw) or (e["kind"] == "result" and results):
            _remove(e["path"])
    if docdb:
        _remove(root / DOCDB_DIR)


def trim_cache(cache_dir=None, keep_include=None, dry_run: bool = True):
    """Delete cached raw files that nothing in this repo reads (treadmill, renderer, the
    raw flowmeter ADC...). Kept: files matched by `keep_include` (default: everything
    the viewer, the odor check and the notebook loaders read).

    With ``dry_run=True`` (default) nothing is deleted: returns a DataFrame of what
    would be, by folder, with sizes.
    """
    import pandas as pd
    rules = keep_include if keep_include is not None else USED_INCLUDE
    root = cache_root(cache_dir)
    rows = []
    for e in _cache_entries(root):
        if e["kind"] != "raw":
            continue
        for f in e["path"].rglob("*"):
            if not f.is_file() or f.name == LAST_USED:
                continue
            relative = f.relative_to(e["path"]).as_posix()
            if _wanted(relative, rules) or relative in USER_OUTPUTS:
                continue
            rows.append({"session": e["name"], "file": relative, "bytes": f.stat().st_size, "path": f})
    df = pd.DataFrame(rows, columns=["session", "file", "bytes", "path"])
    if not dry_run:
        for f in df["path"]:
            Path(f).unlink(missing_ok=True)
        for e in _cache_entries(root):   # drop folders left empty
            for d in sorted((d for d in e["path"].rglob("*") if d.is_dir()), reverse=True):
                if not any(d.iterdir()):
                    d.rmdir()
        _RESOLVED.clear()
    return df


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
    max_age_s: float = 0,
    cache_dir=None,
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
    max_age_s
        Reuse the answer to the same query saved on disk if it is younger than this
        (the database takes several seconds to answer whatever the limit). 0 (default)
        always asks the database. The answer is saved in ``<cache>/_docdb/``.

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
    saved = None
    if max_age_s > 0:
        import hashlib
        saved = cache_root(cache_dir) / DOCDB_DIR / (hashlib.sha1(params.encode()).hexdigest()[:16] + ".json")
        try:
            if time.time() - saved.stat().st_mtime < max_age_s:
                return json.loads(saved.read_text())
        except (OSError, ValueError):
            pass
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
    if saved is not None:
        try:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(sessions))
        except OSError:
            pass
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
