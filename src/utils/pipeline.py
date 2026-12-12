"""One call that runs the whole analysis of a session, for notebooks and the viewer.

    from utils.pipeline import analyze_session
    result = analyze_session("s3://aind-open-data/calibration_2026-12-04_01-25-38")
    result.metrics          # one row per detected PID pulse
    result.checks           # QC checks (PASS / WARN / FAIL / SKIP)
    result.order_summary    # odor_check verdict for the session

Steps, all from this repo's modules:

1. resolve the session (local folder, or ``s3://`` download of ``VIEW_INCLUDE``);
2. load the PID trace and the olfactometer registers (``data_loading``);
3. detect, slice and group PID pulses (``analysis``), when the session has a PID;
4. compare software orders with valve activity (``odor_check``);
5. read the task parameters and the session / rig / task-logic documents.

``load_or_analyze`` is the same call with a disk cache of the results (S3 sessions only),
which the viewer uses: reopening a session reads a small saved file instead of
re-analysing it.

A step that cannot run on a session (e.g. no PID in VR foraging sessions) is recorded
in ``result.errors`` and the rest still runs. Everything the loaders print goes to
``result.log`` instead of the screen.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import pickle
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, data_loading, s3_loading
from . import odor_check
from .analysis import Pulse, PulseGroup, detect_pulses, group_pulses, preprocess_signal, slice_pulses
from .data_loading import load_channel_info, load_rig_info, read_harp_register
from .s3_loading import VIEW_INCLUDE, resolve_session

#: Per-group aggregates computed by PulseGroup, as in "General analysis.ipynb".
GROUP_METRICS = ['squareness', 'plateau.q84', 'plateau.q16', 'pre_pulse.q16',
                 'pre_pulse.mean', 'post_pulse.q16', 'post_pulse.mean', 'pre_pulse.corrected_slope',
                 'plateau.corrected_slope', 'post_pulse.corrected_slope',
                 'dt_active_endvalve', 'dt_active_channel']

#: Olfactometer registers the viewer needs (all present in VIEW_INCLUDE). ChannelNActualFlow
#: is the measured flow in ml/min; the raw Flowmeter ADC register is not used.
FLOW_REGISTERS = [f"Channel{i}ActualFlow" for i in range(5)]
OLF_REGISTERS = ["ChannelsTargetFlow", "OdorValveState", "EndValveState"] + FLOW_REGISTERS

#: AnalogInput channel wired to the PID.
PID_CHANNEL = "Channel0"

#: Documents shown in the viewer's Metadata tab: label -> path inside the session.
DOCUMENTS = {
    "Session": "behavior/Logs/session_input.json",
    "Rig": "behavior/Logs/rig_input.json",
    "Task logic": "behavior/Logs/tasklogic_input.json",
    "Acquisition": "acquisition.json",
    "Data description": "data_description.json",
    "Instrument": "instrument.json",
}

#: Time zone the rigs run in: session times are stored in UTC and shown in local time.
RIG_TIMEZONE = "America/Los_Angeles"

#: QC thresholds.
MIN_VALID_PULSE_FRACTION = 0.9


@dataclass
class SessionResult:
    """Everything known about one session after :func:`analyze_session`."""
    name: str
    source: str                       # what was asked for: local path or s3:// URI
    local_path: str                   # where the files are on disk
    is_calibration: bool | None = None
    rig_info: dict = field(default_factory=dict)
    channel_cfg: dict = field(default_factory=dict)
    task_parameters: dict = field(default_factory=dict)
    documents: dict = field(default_factory=dict)      # label -> parsed JSON or None
    pid: pd.Series | None = None                        # PID trace, harp time index (s)
    registers: dict = field(default_factory=dict)       # olfactometer registers; *_m{i} for extensions
    pulses: list[Pulse] = field(default_factory=list)   # valid pulses
    n_rejected: int = 0                                 # pulses detected but not valid
    groups: dict[str, PulseGroup] = field(default_factory=dict)
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    orders: pd.DataFrame | None = None
    order_results: pd.DataFrame | None = None
    order_openings: pd.DataFrame | None = None
    order_summary: dict = field(default_factory=dict)
    valve_names: dict[int, dict[int, str]] = field(default_factory=dict)  # olfactometer -> {channel: odorant}
    carriers: dict[int, tuple[int, ...]] = field(default_factory=dict)     # olfactometer -> carrier channels
    checks: list[dict] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    log: str = ""

    @property
    def t0(self) -> float:
        """Session start (harp seconds): first PID sample, else the earliest olfactometer sample."""
        if self.pid is not None and len(self.pid):
            return float(self.pid.index[0])
        starts = [float(df.index[0]) for df in self.registers.values() if len(df)]
        return min(starts) if starts else 0.0

    def actual_flow(self, channel: int, olfactometer: int = 0) -> pd.Series | None:
        """Measured flow (ml/min) of one channel, or None if not recorded."""
        suffix = f"_m{olfactometer}" if olfactometer else ""
        df = self.registers.get(f"Channel{channel}ActualFlow{suffix}")
        return None if df is None or df.empty else df.iloc[:, 0]

    @property
    def start_time(self) -> str:
        """Acquisition start (ISO, UTC) from acquisition.json, else from the session name."""
        acq = self.documents.get("Acquisition") or {}
        if acq.get("acquisition_start_time"):
            return str(acq["acquisition_start_time"])
        match = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})", self.name)
        return f"{match[1]}T{match[2]}:{match[3]}:{match[4]}" if match else ""

    @property
    def local_start(self) -> pd.Timestamp | None:
        """Acquisition start in the rigs' time zone (:data:`RIG_TIMEZONE`)."""
        if not self.start_time:
            return None
        t = pd.Timestamp(self.start_time)
        return (t if t.tzinfo else t.tz_localize("UTC")).tz_convert(RIG_TIMEZONE)

    @property
    def tag(self) -> str:
        """Short label: rig without its dash + local acquisition date, e.g. 'FRG.13A-2026-12-04'.
        Not unique: see :func:`compare_labels`."""
        acq = self.documents.get("Acquisition") or {}
        rig = self.rig_info.get("rig_name") or acq.get("instrument_id") or "rig?"
        start = self.local_start
        return f"{rig.replace('-', '')}-{start.strftime('%Y-%m-%d') if start is not None else 'date?'}"

    def odorant(self, channel: str) -> str:
        """Odorant configured on 'ChannelN' of the main olfactometer."""
        return (self.channel_cfg.get(channel) or {}).get("odorant") or channel


# -----------------------------
# Steps
# -----------------------------

def _load_pid(base: str) -> pd.Series | None:
    if not (Path(base) / "behavior" / "AnalogInput.harp").is_dir():
        return None
    return read_harp_register(base, "AnalogInput.harp", "AnalogData")[PID_CHANNEL]


def _load_olfactometers(base: str) -> dict:
    """OLF_REGISTERS of the main olfactometer, plus those of each extension as name_m{i}
    (the naming of data_loading.load_olf_registers)."""
    def read(device: str) -> dict:
        """The wanted registers this device recorded (an older session may lack some)."""
        folder = Path(base) / "behavior" / device
        prefix = device.removesuffix(".harp")
        spec = data_loading._reader(str(folder), False).registers
        present = [n for n in OLF_REGISTERS
                   if n in spec and (folder / f"{prefix}_{spec[n].register.address}.bin").exists()]
        return read_harp_register(base, device, present, always_dict=True) if present else {}

    registers = read("Olfactometer.harp")
    for i in range(1, 10):
        device = f"OlfactometerExtension{i}.harp"
        if (Path(base) / "behavior" / device).is_dir():
            for name, df in read(device).items():
                registers[f"{name}_m{i}"] = df
    return registers


def _pulse_rows(groups: dict[str, PulseGroup], result: SessionResult) -> pd.DataFrame:
    rows = []
    for key, group in groups.items():
        for p in group:
            rows.append({
                "channel": group.channel,
                "odorant": result.odorant(group.channel),
                "valve": "end valve" if group.pulses_created_by_envalve else "odor valve",
                "repeat": p.idx,
                "pulse_start_s": p.pulse_start - result.t0,
                "duration_s": p.pulse_duration,
                "pid_baseline": p.pre_pulse.mean,
                "pid_plateau": p.plateau.median,
                "pid_delta": p.plateau.median - p.pre_pulse.mean,
                "pid_peak": p.peak_value,
                "plateau_q16": p.plateau.q16,
                "plateau_q84": p.plateau.q84,
                "post_pulse_mean": p.post_pulse.mean,
                "squareness": p.squareness,
                "pre_pulse_slope": p.pre_pulse.corrected_slope,
                "plateau_slope": p.plateau.corrected_slope,
                "post_pulse_slope": p.post_pulse.corrected_slope,
                "rise_delay_s": p.dt_active_endvalve if group.pulses_created_by_envalve else p.dt_active_channel,
                "dt_active_endvalve": p.dt_active_endvalve,
                "dt_active_channel": p.dt_active_channel,
                "group": key,
            })
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows).sort_values(["channel", "valve", "repeat"])
            .reset_index(drop=True))


def _analyze_pulses(result: SessionResult) -> None:
    t, smooth = preprocess_signal(result.pid)
    derivative = np.gradient(smooth, t, edge_order=2)
    pulses_df = detect_pulses(derivative, t)
    valid, invalid = slice_pulses(pd.DataFrame(result.pid), result.registers, pulses_df,
                                  return_invalid=True)
    result.pulses, result.n_rejected = valid, len(invalid)
    result.groups = group_pulses(valid, GROUP_METRICS, result.channel_cfg, result.rig_info)
    result.metrics = _pulse_rows(result.groups, result)


def _check_orders(result: SessionResult) -> None:
    base = result.local_path
    result.orders = odor_check.load_orders(base)
    result.order_results, result.order_openings = odor_check.check_orders(base)
    sites = odor_check.check_sites(base)
    result.order_summary = odor_check.check_session(result.source, results=result.order_results, sites=sites)


def _read_labels(result: SessionResult) -> None:
    """Odorant names and carrier channels, kept in the result so a saved result needs no raw files."""
    olfactometers = {0} | {int(k.rsplit("_m", 1)[1]) for k in result.registers if k.startswith("OdorValveState_m")}
    result.valve_names = {i: odor_check.load_channel_names(result.local_path, i) for i in sorted(olfactometers)}
    result.carriers = odor_check.load_carrier_channels(result.local_path)


def _read_documents(result: SessionResult) -> None:
    for label, relative in DOCUMENTS.items():
        path = Path(result.local_path) / relative
        try:
            result.documents[label] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        except (OSError, ValueError):
            result.documents[label] = None
    task = result.documents.get("Task logic") or {}
    result.task_parameters = dict(task.get("task_parameters") or {})


def _qc_checks(result: SessionResult) -> list[dict]:
    checks = []

    def add(check, status, detail=""):
        checks.append({"check": check, "status": status, "detail": detail})

    if result.pid is None:
        add("PID recorded", "SKIP", "No AnalogInput.harp: no PID metrics for this session.")
    else:
        add("PID recorded", "PASS", f"{len(result.pid):,} samples")
        n_valid = len(result.pulses)
        n_total = n_valid + result.n_rejected
        if n_total == 0:
            add("Pulses detected", "FAIL", "No pulse found in the PID trace.")
        else:
            fraction = n_valid / n_total
            status = "PASS" if fraction >= MIN_VALID_PULSE_FRACTION else "WARN"
            add("Valid pulses", status,
                f"{n_valid}/{n_total} kept; rejected ones have no plateau above baseline, "
                "no end valve open, or no channel open at their centre.")

    repeats = result.task_parameters.get("n_repeats_per_stimulus")
    if result.is_calibration and repeats and not result.metrics.empty:
        counts = result.metrics.groupby(["channel", "valve"]).size()
        off = counts[counts != repeats]
        if off.empty:
            add("Repeats per stimulus", "PASS", f"{len(counts)} stimuli x {repeats} repeats")
        else:
            wrong = ", ".join(f"{c} {v}: {n}" for (c, v), n in off.items())
            add("Repeats per stimulus", "WARN", f"expected {repeats}; got {wrong}")

    summary = result.order_summary
    if summary:
        status = {"PASS": "PASS", "FAIL": "FAIL"}.get(summary.get("status"), "WARN")
        if summary.get("status") == "FAIL":
            detail = f"{summary.get('fault') or ''} - {summary.get('first_failure') or ''}".strip(" -")
        elif summary.get("status") == "ERROR":
            detail = summary.get("error") or ""
        else:
            detail = f"{summary.get('orders_ok')}/{summary.get('orders_judged')} orders matched"
        add("Odor orders vs valves", status, detail)
    elif "orders" in result.errors:
        add("Odor orders vs valves", "SKIP", result.errors["orders"].splitlines()[-1])

    for step, err in result.errors.items():
        if step != "orders":
            add(f"Step '{step}'", "FAIL", err.strip().splitlines()[-1])
    return checks


# -----------------------------
# Entry point
# -----------------------------

@contextlib.contextmanager
def _quiet(buffer):
    """Silence the loaders: no prints on screen, no diagnostic matplotlib figures."""
    flags = [(m, m.verbose) for m in (analysis, data_loading, s3_loading)]
    for module, _ in flags:
        module.verbose = False
    try:
        with contextlib.redirect_stdout(buffer):
            yield
    finally:
        for module, value in flags:
            module.verbose = value


def analyze_session(source, include=VIEW_INCLUDE, quiet: bool = True, zero_time: bool = False,
                    pid_offset: float = 0.0) -> SessionResult:
    """Run the full analysis of one session (local folder or ``s3://`` URI).

    Never raises on analysis problems: failed steps land in ``result.errors`` and as FAIL
    rows of ``result.checks``. Only an unreachable session (bad path, nothing on S3)
    raises.

    quiet
        Capture everything the loaders print into ``result.log`` and skip their diagnostic
        matplotlib figures (viewer). ``False`` keeps the notebook behaviour.
    zero_time
        Shift every timestamp so the session starts at 0 s (earliest olfactometer sample)
        before the pulses are detected.
    pid_offset
        Seconds added to the PID timestamps (positive shifts right), to test alignment.
    """
    buffer = io.StringIO()
    with (_quiet(buffer) if quiet else contextlib.nullcontext()):
        local = resolve_session(str(source), include=include)
        if not (Path(local) / "behavior").is_dir():
            raise FileNotFoundError(f"No behavior/ folder in {local}")
        result = SessionResult(name=Path(str(source).rstrip("/\\")).name,
                               source=str(source), local_path=str(local))

        def step(name, fn):
            try:
                fn()
            except Exception:
                result.errors[name] = traceback.format_exc()

        def config():
            result.channel_cfg, result.is_calibration = load_channel_info(local)
            result.rig_info = load_rig_info(local)

        def registers():
            result.pid = _load_pid(local)
            result.registers = _load_olfactometers(local)
            if pid_offset and result.pid is not None:
                result.pid = analysis.normalize_timestamp(result.pid, 0.0, pid_offset)
            if zero_time:
                anchor = min(float(df.index[0]) for df in result.registers.values() if len(df))
                result.registers = {k: analysis.normalize_timestamp(v, anchor)
                                    for k, v in result.registers.items()}
                if result.pid is not None:
                    result.pid = analysis.normalize_timestamp(result.pid, anchor)

        step("documents", lambda: _read_documents(result))
        step("config", config)
        step("registers", registers)
        if result.pid is not None and "registers" not in result.errors:
            step("pulses", lambda: _analyze_pulses(result))
        step("labels", lambda: _read_labels(result))
        step("orders", lambda: _check_orders(result))
        result.checks = _qc_checks(result)
    result.log = buffer.getvalue()
    return result


# -----------------------------
# Saved results
# -----------------------------

#: Bump when the saved layout changes; the source hash below covers code changes.
RESULTS_FORMAT = 1

#: Harp timestamps are whole ticks of 1/31250 s, so the PID index can be saved as integers.
HARP_TICKS_PER_S = 31250

_PULSE_FRAMES = ("slice_df", "plateau_region", "pre_pulse_region", "post_pulse_region", "register_dict")


def analysis_version() -> str:
    """Short hash of the analysis code; a saved result from other code is ignored."""
    h = hashlib.sha1(f"format {RESULTS_FORMAT}".encode())
    for module in (analysis, data_loading, odor_check, s3_loading):
        h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:12]


def result_path(source, cache_dir=None) -> Path | None:
    """Where the saved result of an ``s3://`` session lives, or None for local folders."""
    if not s3_loading.is_s3_uri(str(source)):
        return None
    bucket, prefix = s3_loading.parse_s3_uri(str(source))
    session = prefix.strip("/").split("/")[-1]
    return (s3_loading.cache_root(cache_dir) / s3_loading.RESULTS_DIR / bucket / session
            / f"result_{analysis_version()}.pkl.gz")


def _pack_series(series: pd.Series | None):
    if series is None or not len(series):
        return series
    t = series.index.to_numpy(dtype=float)
    ticks = np.round(t * HARP_TICKS_PER_S).astype(np.int64)
    step = np.diff(ticks)
    if not (ticks / HARP_TICKS_PER_S == t).all() or len(step) and np.abs(step).max() >= 2**31:
        return series                                    # not harp ticks: keep as is
    return {"ticks0": int(ticks[0]), "dticks": step.astype(np.int32),
            "values": series.to_numpy(), "name": series.name}


def _unpack_series(packed) -> pd.Series | None:
    if not isinstance(packed, dict):
        return packed
    ticks = np.concatenate([[packed["ticks0"]], packed["ticks0"] + np.cumsum(packed["dticks"], dtype=np.int64)])
    return pd.Series(packed["values"], index=ticks / HARP_TICKS_PER_S, name=packed["name"])


def _pack_frame(frame: pd.DataFrame):
    """A register DataFrame with its harp time index packed as tick steps."""
    if not len(frame) or not np.issubdtype(frame.index.dtype, np.floating):
        return frame
    index = _pack_series(pd.Series(np.zeros(len(frame), dtype=np.int8), index=frame.index))
    if not isinstance(index, dict):
        return frame
    return {"index": index, "index_name": frame.index.name, "frame": frame.reset_index(drop=True)}


def _unpack_frame(packed) -> pd.DataFrame:
    if not isinstance(packed, dict):
        return packed
    frame = packed["frame"]
    frame.index = pd.Index(_unpack_series(packed["index"]).index, name=packed["index_name"])
    return frame


def _pack(result: SessionResult) -> bytes:
    """The result without anything it can rebuild: pulse frames are slices of the PID, and
    ``groups`` is only used by :func:`run_complete_analysis`."""
    state = dict(vars(result))
    state["pid"] = _pack_series(result.pid)
    state["registers"] = {k: _pack_frame(v) for k, v in result.registers.items()}
    state["groups"] = {}
    state["pulses"] = [{k: v for k, v in vars(p).items() if k not in _PULSE_FRAMES} for p in result.pulses]
    return gzip.compress(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL), compresslevel=6)


def _unpack(data: bytes) -> SessionResult:
    state = pickle.loads(gzip.decompress(data))
    state["pid"] = _unpack_series(state["pid"])
    state["registers"] = {k: _unpack_frame(v) for k, v in state["registers"].items()}
    pulses = state.pop("pulses")
    result = SessionResult(**state)
    pid_frame = result.pid.to_frame() if result.pid is not None else None
    for attrs in pulses:
        p = object.__new__(Pulse)
        p.__dict__.update(attrs)
        p.register_dict = result.registers
        if pid_frame is not None:
            # the same slices as Pulse._slice_data, sharing the PID's memory
            p.slice_df = analysis.between(pid_frame, p.data_start, p.data_end)
            p.plateau_region = analysis.between(p.slice_df, p.pulse_start, p.pulse_end)
            p.pre_pulse_region = analysis.between(p.slice_df, end=p.pulse_start)
            p.post_pulse_region = analysis.between(p.slice_df, start=p.pulse_end)
        result.pulses.append(p)
    return result


def load_or_analyze(source, include=VIEW_INCLUDE, cache_dir=None, refresh: bool = False) -> SessionResult:
    """:func:`analyze_session`, saving the result for ``s3://`` sessions so the next call
    reads it back (about 0.1 s) instead of re-analysing.

    The saved result is used only if it was made by the same analysis code
    (:func:`analysis_version`). Results with failed steps are not saved, so a failed
    download is retried next time. Saved results count towards the S3 cache cap but are
    evicted after the raw files. ``refresh=True`` re-analyses and overwrites.
    """
    path = result_path(source, cache_dir)
    if path is not None and path.is_file() and not refresh:
        try:
            result = _unpack(path.read_bytes())
            os.utime(path)                               # last use, for the cache cap
            return result
        except Exception:
            pass                                         # unreadable: analyse again
    result = analyze_session(source, include=include)
    if path is not None and not result.errors:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            for old in path.parent.glob("result_*.pkl.gz"):
                old.unlink(missing_ok=True)              # results of older code
            tmp = path.with_suffix(".part")
            tmp.write_bytes(_pack(result))
            os.replace(tmp, path)
            s3_loading.enforce_cache_limit(cache_dir)
        except OSError:
            pass                                         # read-only disk: still return the result
    return result


def warm_up() -> None:
    """Pay the one-off costs of a first session (S3 client ~3 s, scipy.signal ~1 s) in a
    background thread, e.g. while the viewer waits for the user to pick a session."""
    if not s3_loading._threads_available():
        return
    import threading

    def work():
        try:
            import scipy.ndimage  # noqa: F401  (pulse detection)
            import scipy.signal  # noqa: F401
            if not s3_loading._use_https():
                s3_loading._get_client()
        except Exception:
            pass

    threading.Thread(target=work, daemon=True).start()


def prefetch(sources, include=VIEW_INCLUDE, cache_dir=None, max_workers: int = 4) -> dict[str, str]:
    """Download, several sessions at a time, the raw files of the ``s3://`` sessions that
    have no saved result yet, so the :func:`load_or_analyze` calls that follow only
    analyse. Does nothing where threads are unavailable (browser). Returns
    ``{source: error}`` for downloads that failed; those fail again, with the message,
    when analysed.
    """
    todo = [s for s in dict.fromkeys(map(str, sources))
            if s3_loading.is_s3_uri(s) and not (result_path(s, cache_dir) or Path()).is_file()]
    if len(todo) < 2 or not s3_loading._threads_available():
        return {}
    from concurrent.futures import ThreadPoolExecutor
    errors = {}

    def fetch(source):
        try:
            s3_loading.download_session(source, cache_dir=cache_dir, include=include, quiet=True)
        except Exception as e:
            errors[source] = f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=min(max_workers, len(todo))) as pool:
        list(pool.map(fetch, todo))
    return errors


def compare_labels(results) -> dict[str, SessionResult]:
    """Unique short labels for a comparison: ``{label: result}`` in the order given.

    The label is :attr:`SessionResult.tag` (rig + local date). Sessions sharing a tag
    (same rig, same day) all get their local start time appended, e.g.
    ``FRG.13B-2026-12-03-1641`` and ``FRG.13B-2026-12-03-1718``; seconds are added in
    the unlikely case that is still not unique.
    """
    results = list(results)
    by_tag: dict[str, list[SessionResult]] = {}
    for r in results:
        by_tag.setdefault(r.tag, []).append(r)
    label_of = {}
    for tag, same in by_tag.items():
        for r in same:
            if len(same) == 1 or r.local_start is None:
                label_of[id(r)] = tag
                continue
            minutes = {x.local_start.strftime("%H%M") for x in same if x is not r and x.local_start is not None}
            fmt = "%H%M%S" if r.local_start.strftime("%H%M") in minutes else "%H%M"
            label_of[id(r)] = f"{tag}-{r.local_start.strftime(fmt)}"
    labels = {}
    for r in results:   # last resort for identical labels (e.g. the same session added twice)
        label, k = label_of[id(r)], 2
        while label in labels:
            label, k = f"{label_of[id(r)]}-{k}", k + 1
        labels[label] = r
    return labels


def run_complete_analysis(base_path: str, offset: float = 0.0, set_t_to_zero: bool = False
                          ) -> tuple[dict, dict[str, PulseGroup]]:
    """Wrapper with the signature "General analysis.ipynb" has always used:
    ``(registers, groups_of_pulses)``, the PID trace under ``registers["Analog"]``.
    Prints and diagnostic plots are shown, as before. Problems that used to raise are
    printed instead (see ``analyze_session`` for the full result)."""
    result = analyze_session(base_path, quiet=False, zero_time=set_t_to_zero, pid_offset=offset)
    for step, err in result.errors.items():
        print(f"Step '{step}' failed: {err.strip().splitlines()[-1]}")
    registers = dict(result.registers)
    if result.pid is not None:
        registers["Analog"] = result.pid
    return registers, result.groups
