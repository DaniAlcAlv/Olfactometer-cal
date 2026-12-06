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

Requires the optional ``s3`` extra::

    pip install -e ".[s3]"      # or: pip install boto3
"""

import os
import re
from pathlib import Path
from urllib.parse import urlparse

verbose = True

#: Keys under the session prefix that are fetched by default: everything the
#: loaders read. Keeps a session that also carries video from pulling GBs.
DEFAULT_INCLUDE = ("behavior/",)

#: Top-level metadata files are small and handy, so grab them too.
DEFAULT_INCLUDE_PATTERN = re.compile(r"^[^/]+\.json$")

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
_RESOLVED: dict = {}


def _get_client():
    """Return an S3 client, falling back to anonymous access for public buckets.

    The default credential chain is tried first, so private buckets work for
    anyone with an AWS profile. If no credentials are configured, an unsigned
    client is returned instead, which is enough for public buckets such as
    aind-open-data.
    """
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
    except ImportError as e:
        raise ImportError(
            "Reading sessions from S3 needs boto3. Install it with "
            '`pip install -e ".[s3]"` or `pip install boto3`.'
        ) from e

    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    session = boto3.session.Session()
    if session.get_credentials() is not None:
        _CLIENT = session.client("s3")
    else:
        if verbose:
            print("No AWS credentials found - using anonymous access (public buckets only)")
        _CLIENT = session.client("s3", config=Config(signature_version=UNSIGNED))
    return _CLIENT


def _wanted(relative_key: str, include) -> bool:
    """Whether a key below the session prefix should be downloaded."""
    if include is None:
        return True
    if any(relative_key.startswith(p) for p in include):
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
    include: tuple[str, ...] | None = DEFAULT_INCLUDE,
    force: bool = False,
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
        Key prefixes, relative to the session, to download. Top-level JSON
        metadata is always included. Pass ``None`` for the whole session.
    force
        Re-download even if a local file of the same size is already cached,
        and ignore the per-process memo of already-synced sessions.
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

    if verbose:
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
