"""Check that the olfactometer opened the odor valve the software ordered.

Works on calibration sessions (orders in ``SoftwareEvents/OdorChannel.json``) and on
VR foraging sessions (orders in ``SoftwareEvents/ArmOdor.json``), from a local folder or
an ``s3://`` URI. Each order starts a *block* running until the next order; within it:

    OK                     only the ordered channel(s) conducted
    EXPECTED NEVER OPENED  an ordered valve did not conduct at all in its block
    WRONG CHANNEL OPEN     another valve conducted for more than max_latency_s after the order
    LATE                   optional (strict_first_open), off by default
    TOO SHORT TO JUDGE     block shorter than max_latency_s (e.g. order just before the
                           recording stopped): neither passes nor fails

Single session, with tables and plots: ``Check odor orders vs valves.ipynb``.
Many sessions, one PASS/FAIL row each: :func:`check_sessions`, used by
``Batch check odor orders.ipynb``.

Only the ``OdorValveState`` register is read, so a session downloaded with
``s3_loading.CHECK_INCLUDE`` (~1.4 MB) is enough.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loading import load_sw_register, read_harp_register
from .s3_loading import resolve_session, download_session, is_s3_uri, CHECK_INCLUDE

#: A non-ordered valve may still conduct this long after an order. Normal switchover is
#: a few ms (median 4 ms, max 19 ms over 176 switches in a VR foraging session).
MAX_LATENCY_S = 0.050
#: Valves held open on purpose (carrier / blank), excluded from the check. ``None`` (default)
#: reads them per olfactometer from the rig file's ``channel_type == "Carrier"``; a tuple
#: forces the same channels on every olfactometer. Fallback when the rig file lacks types:
#: channel 3 of the main olfactometer.
CARRIER_CHANNELS = None
_FALLBACK_CARRIERS = {0: (3,)}
#: If set, also fail blocks whose ordered valve takes longer than this to conduct. Off by
#: default: in calibration odor-valve (pulsing) mode the rig waits seconds by design.
STRICT_FIRST_OPEN = None

TOO_SHORT = "TOO SHORT TO JUDGE"

#: Fault classes for failing blocks, from comparing the software's command log
#: (behavior/HarpCommands) with what the olfactometer reported.
FAULT_SOFTWARE = "software: command sent late"
FAULT_HARDWARE = "hardware: command not executed"
FAULT_UNKNOWN = "unknown: no command log"


# -----------------------------
# Loading
# -----------------------------

def _events_dir(base_path) -> Path:
    return Path(resolve_session(base_path)) / "behavior" / "SoftwareEvents"


def load_channel_names(base_path, olfactometer: int = 0) -> dict[int, str]:
    """{channel: odorant} of one olfactometer (0 = main, i = i-th extension) from the rig file,
    falling back to the old calibration task-logic format for the main one. Returns {} if
    nothing is found; it is only used for labels."""
    logs = Path(resolve_session(base_path)) / "behavior" / "Logs"
    candidates = []
    try:
        rig = json.loads((logs / "rig_input.json").read_text())
        configs = [rig.get("harp_olfactometer")] + list(rig.get("harp_olfactometer_extension") or [])
        if olfactometer < len(configs):
            cal = (configs[olfactometer] or {}).get("calibration") or {}
            candidates += [cal.get("channel_config"), (cal.get("input") or {}).get("channel_config")]
    except FileNotFoundError:
        pass
    if olfactometer == 0:
        try:
            task = json.loads((logs / "tasklogic_input.json").read_text())
            candidates.append((task.get("task_parameters") or {}).get("channel_config"))
        except FileNotFoundError:
            pass
    for cfg in candidates:
        if cfg:
            return {int(k): (v or {}).get("odorant") for k, v in cfg.items()}
    return {}


def load_orders(base_path) -> pd.DataFrame:
    """One row per software order: when, which olfactometer, and the channels expected open.

    Uses OdorChannel.json (calibration) if present, else ArmOdor.json (VR foraging).
    """
    events = _events_dir(base_path)

    if (events / "OdorChannel.json").exists():
        sw = load_sw_register(base_path, "OdorChannel")
        meta = pd.json_normalize(sw["Item2"])
        orders = pd.DataFrame({
            "t_command": sw["timestamp"].astype(float),
            "olfactometer": sw["Item1"].astype(int),   # 0 = main, >=1 = OlfactometerExtension{i}
            "expected": [(int(c),) for c in meta["channel_index"]],
            "source": "OdorChannel",
        })
    elif (events / "ArmOdor.json").exists():
        sw = load_sw_register(base_path, "ArmOdor")
        vectors = sw["ArmOdor"]
        if vectors.apply(len).max() > 4:
            raise NotImplementedError(
                "ArmOdor vectors longer than 4 imply a multiplexed olfactometer. The mapping of "
                "vector index -> (olfactometer, valve) is not implemented yet.")
        orders = pd.DataFrame({
            "t_command": sw["timestamp"].astype(float),
            "olfactometer": 0,
            # every channel with a non-zero concentration; () = disarm, nothing should flow
            "expected": [tuple(i for i, c in enumerate(v) if c > 0) for v in vectors],
            "source": "ArmOdor",
        })
    else:
        raise FileNotFoundError(f"Neither OdorChannel.json nor ArmOdor.json in {events}")

    names = {olf: load_channel_names(base_path, olf) for olf in orders["olfactometer"].unique()}
    orders["odorant"] = [
        " + ".join(str(names[olf].get(c) or f"ch{c}") for c in chs) or "(none)"
        for olf, chs in zip(orders["olfactometer"], orders["expected"])]

    # Calibration sessions log the phase; VR foraging sessions do not.
    if (events / "IsEndValveCalibration.json").exists():
        ev = load_sw_register(base_path, "IsEndValveCalibration")
        phase = pd.DataFrame({"t_command": ev["timestamp"].astype(float),
                              "endvalve_mode": ev["IsEndValveCalibration"].astype(bool)})
        orders = pd.merge_asof(orders.sort_values("t_command"), phase.sort_values("t_command"),
                               on="t_command", tolerance=0.5, direction="nearest")
    else:
        orders["endvalve_mode"] = pd.NA

    return orders.sort_values("t_command").reset_index(drop=True)


def odor_valve_state(base_path, olfactometer: int = 0) -> pd.DataFrame:
    """The OdorValveState register (Valve0..Valve3 booleans, Time index) of one olfactometer."""
    device = "Olfactometer.harp" if olfactometer == 0 else f"OlfactometerExtension{olfactometer}.harp"
    return read_harp_register(resolve_session(base_path), device, "OdorValveState").sort_index()


def odor_valve_commands(base_path, olfactometer: int = 0) -> pd.DataFrame | None:
    """The OdorValveState writes the software *sent* (behavior/HarpCommands), or None if the
    session has no command log. Compare with :func:`odor_valve_state` (what the device did)."""
    device = "Olfactometer.harp" if olfactometer == 0 else f"OlfactometerExtension{olfactometer}.harp"
    local = Path(resolve_session(base_path))
    if not (local / "behavior" / "HarpCommands" / device / "device.yml").exists():
        return None
    return read_harp_register(str(local), str(Path("HarpCommands") / device), "OdorValveState").sort_index()


def load_carrier_channels(base_path) -> dict[int, tuple[int, ...]]:
    """{olfactometer: carrier channels} from the rig file (``channel_type == "Carrier"``).
    0 is the main olfactometer, i the i-th extension. Olfactometers whose config is missing
    fall back to channel 3 for the main one and none for extensions."""
    carriers = dict(_FALLBACK_CARRIERS)
    try:
        rig = json.loads((Path(resolve_session(base_path)) / "behavior" / "Logs" / "rig_input.json").read_text())
    except FileNotFoundError:
        return carriers

    def from_cfg(olf):
        cal = (olf or {}).get("calibration") or {}
        cfg = cal.get("channel_config") or (cal.get("input") or {}).get("channel_config") or {}
        types = {int(k): (v or {}).get("channel_type") for k, v in cfg.items()}
        if not types or any(t is None for t in types.values()):
            return None
        return tuple(sorted(c for c, t in types.items() if str(t).lower() == "carrier"))

    configs = [rig.get("harp_olfactometer")] + list(rig.get("harp_olfactometer_extension") or [])
    for i, olf in enumerate(configs):
        found = from_cfg(olf)
        if found is not None:
            carriers[i] = found
    return carriers


def _carriers_for(carrier_channels, base_path) -> dict:
    """Normalise the carrier_channels argument to {olfactometer: channels}."""
    if carrier_channels is None:
        return load_carrier_channels(base_path)
    return {"*": tuple(carrier_channels)}


def _channel(column: str) -> int:
    return int("".join(c for c in column if c.isdigit()))


def valve_openings(state: pd.DataFrame) -> pd.DataFrame:
    """Turn an OdorValveState change-log into one row per opening: channel, t_open, t_close.
    Repeated rows with an unchanged state (common in VR foraging) are not new openings."""
    rows = []
    for col in state.columns:                      # Valve0, Valve1, ...
        channel = _channel(col)
        series = state[col].astype(bool)
        previously_open, t_open = False, None
        for t, is_open in series.items():
            if is_open and not previously_open:
                t_open = float(t)
            elif previously_open and not is_open and t_open is not None:
                rows.append({"channel": channel, "t_open": t_open, "t_close": float(t)})
                t_open = None
            previously_open = is_open
        if previously_open and t_open is not None:  # still open at the end of the recording
            rows.append({"channel": channel, "t_open": t_open, "t_close": float(series.index[-1])})

    columns = ["channel", "t_open", "t_close"]
    return pd.DataFrame(rows, columns=columns).sort_values("t_open").reset_index(drop=True)


# -----------------------------
# Checks
# -----------------------------

def _overlap(df: pd.DataFrame, lo: float, hi: float) -> pd.Series:
    """Seconds each opening in df spends inside [lo, hi)."""
    return (df["t_close"].clip(upper=hi) - df["t_open"].clip(lower=lo)).clip(lower=0)


def check_orders(base_path, max_latency_s=MAX_LATENCY_S, carrier_channels=CARRIER_CHANNELS,
                 strict_first_open=STRICT_FIRST_OPEN) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every software order against what the olfactometer valves did.

    Returns (results, openings): one row per order/block, and the non-carrier valve
    openings used (for plotting). ``block`` is the order's index in the whole protocol.

    For failing blocks, ``fault`` says where the problem is, from the software's command log:
    ``FAULT_SOFTWARE`` if no OdorValveState command was sent within ``max_latency_s`` of
    the order (the valve was never told in time), ``FAULT_HARDWARE`` if it was sent in time
    but the valves did not follow, ``FAULT_UNKNOWN`` if the session has no command log.
    ``send_lag_s`` is the time from the order to the first OdorValveState command after it.
    """
    orders = load_orders(base_path)
    carriers = _carriers_for(carrier_channels, base_path)
    results, every_opening = [], []

    for olf, olf_orders in orders.groupby("olfactometer"):
        olf_carriers = carriers.get("*", carriers.get(olf, ()))
        openings = valve_openings(odor_valve_state(base_path, olf))
        openings = openings[~openings["channel"].isin(olf_carriers)].copy()
        sent = odor_valve_commands(base_path, olf)
        openings["olfactometer"] = olf
        every_opening.append(openings)

        last_t = max(openings["t_close"].max() if len(openings) else 0, olf_orders["t_command"].max())
        bounds = list(olf_orders["t_command"]) + [last_t + 1e-9]

        for i, order in enumerate(olf_orders.itertuples()):
            lo, hi = bounds[i], bounds[i + 1]
            expected = set(order.expected)

            live = openings[(openings["t_close"] > lo) & (openings["t_open"] < hi)].copy()
            live["inside_s"] = _overlap(live, lo, hi)
            # An ordered valve "conducted" if open inside the block for longer than the
            # threshold. No fresh opening needed: in VR foraging the valve stays open across
            # consecutive arms of the same odor.
            conducting = live[live["inside_s"] > max_latency_s]

            observed = sorted(int(c) for c in conducting["channel"].unique())
            others = live[~live["channel"].isin(expected)]
            conflict = float(others["inside_s"].sum())
            conflicting = sorted(int(c) for c in others.loc[others["inside_s"] > 0, "channel"].unique())

            ordered = conducting[conducting["channel"].isin(expected)]
            missing = sorted(expected - set(ordered["channel"]))
            first_open = float(max(ordered["t_open"].min() - lo, 0.0)) if len(ordered) else np.nan

            if sent is not None:
                after = sent.index[sent.index > lo]
                send_lag = float(after[0] - lo) if len(after) else np.nan
            else:
                send_lag = np.nan

            if hi - lo < max_latency_s:
                verdict = TOO_SHORT
            elif missing:
                verdict = "EXPECTED NEVER OPENED"
            elif conflict > max_latency_s:
                verdict = "WRONG CHANNEL OPEN"
            elif strict_first_open is not None and first_open > strict_first_open:
                verdict = "LATE"
            else:
                verdict = "OK"

            fault = None
            if verdict not in ("OK", TOO_SHORT):
                if sent is None:
                    fault = FAULT_UNKNOWN
                elif not send_lag <= max_latency_s:        # also catches "no command at all"
                    fault = FAULT_SOFTWARE
                else:
                    fault = FAULT_HARDWARE

            results.append({
                "block": order.Index, "olfactometer": olf, "t_command": lo, "t_end": hi,
                "expected": sorted(expected), "odorant": order.odorant,
                "endvalve_mode": order.endvalve_mode,
                "observed": observed, "missing": missing,
                "conflict_s": conflict, "conflicting": conflicting,
                "first_open_s": first_open,
                "send_lag_s": send_lag,
                "verdict": verdict, "fault": fault,
            })

    results = pd.DataFrame(results).sort_values(["olfactometer", "block"]).reset_index(drop=True)
    results["match"] = results["verdict"] == "OK"
    results["judged"] = results["verdict"] != TOO_SHORT
    return results, pd.concat(every_opening, ignore_index=True)


def check_sites(base_path, max_latency_s=MAX_LATENCY_S, carrier_channels=CARRIER_CHANNELS):
    """VR foraging only: compare each RewardSite's declared odor with the preceding arm order
    and with the valve actually conducting at site entry (+ max_latency_s, since an arm can
    land at the same instant as the entry). Returns None for sessions without site odors."""
    events = _events_dir(base_path)
    if not (events / "ActiveSite.json").exists() or not (events / "ArmOdor.json").exists():
        return None

    site = load_sw_register(base_path, "ActiveSite")
    if "odor_specification" not in site:
        return None
    site = site[site["odor_specification"].notna()].copy()
    if site.empty:
        return None
    site["t_site"] = site["timestamp"].astype(float)
    site["site_odor"] = site["odor_specification"].apply(
        lambda v: tuple(i for i, c in enumerate(v) if c > 0))

    arm = load_orders(base_path)[["t_command", "expected"]].rename(
        columns={"t_command": "t_arm", "expected": "arm_odor"})
    arm["arm_index"] = np.arange(len(arm))

    paired = pd.merge_asof(site.sort_values("t_site"), arm.sort_values("t_arm"),
                           left_on="t_site", right_on="t_arm", direction="backward")

    state = odor_valve_state(base_path, 0)
    carriers = _carriers_for(carrier_channels, base_path)
    main_carriers = carriers.get("*", carriers.get(0, ()))
    valve_cols = [c for c in state.columns if _channel(c) not in main_carriers]
    rows = state.index.searchsorted(paired["t_site"].to_numpy() + max_latency_s, side="right") - 1
    paired["valve_at_entry"] = [
        tuple(_channel(c) for c in valve_cols if state.iloc[r][c]) if r >= 0 else ()
        for r in rows]

    paired["arm_lead_s"] = paired["t_site"] - paired["t_arm"]
    paired["arm_matches_site"] = paired["arm_odor"] == paired["site_odor"]
    paired["valve_matches_site"] = paired["valve_at_entry"] == paired["site_odor"]
    return paired[["t_site", "id", "site_odor", "t_arm", "arm_index", "arm_odor", "arm_lead_s",
                   "valve_at_entry", "arm_matches_site", "valve_matches_site"]].reset_index(drop=True)


# -----------------------------
# Many sessions
# -----------------------------

def check_session(base_path, max_latency_s=MAX_LATENCY_S, carrier_channels=CARRIER_CHANNELS,
                  strict_first_open=STRICT_FIRST_OPEN, results=None, sites=None) -> dict:
    """One summary row for a session: PASS, FAIL or ERROR, plus the numbers behind it.

    S3 sessions are fetched with CHECK_INCLUDE (~1.4 MB). Never raises: a session that
    cannot be checked comes back as status ERROR with the reason.

    ``results`` (from :func:`check_orders`) and ``sites`` (from :func:`check_sites`) can be
    passed when already computed, to summarise them without checking again.
    """
    name = Path(str(base_path).rstrip("/")).name
    row = {"session": name, "status": "ERROR", "orders_ok": None, "orders_judged": None,
           "not_judged": None, "sites_ok": None, "sites": None, "max_conflict_ms": None,
           "fault": None, "first_failure": None, "error": None, "uri": str(base_path)}
    try:
        if results is None:
            local = resolve_session(base_path, include=CHECK_INCLUDE)
            results, _ = check_orders(local, max_latency_s, carrier_channels, strict_first_open)
            sites = check_sites(local, max_latency_s, carrier_channels)

        judged = results[results["judged"]]
        failed = judged[~judged["match"]]
        row.update({
            "orders_ok": int(judged["match"].sum()),
            "orders_judged": len(judged),
            "not_judged": int((~results["judged"]).sum()),
            "max_conflict_ms": round(float(judged["conflict_s"].max()) * 1000, 1) if len(judged) else None,
        })
        if sites is not None:
            row.update({"sites_ok": int(sites["valve_matches_site"].sum()), "sites": len(sites)})
        if len(failed):
            faults = failed["fault"].dropna().unique()
            row["fault"] = "; ".join(sorted(faults)) if len(faults) else None
            f = failed.iloc[0]
            row["first_failure"] = (f"block #{f['block']} @ t={f['t_command']:.3f}: ordered "
                                    f"{f['expected']} ({f['odorant']}) -> {f['verdict']}, "
                                    f"non-ordered {f['conflicting']} for {f['conflict_s']:.3f} s; "
                                    f"valve command sent {f['send_lag_s']:.3f} s after the order")
        sites_bad = sites is not None and row["sites_ok"] < row["sites"]
        row["status"] = "FAIL" if (len(failed) or sites_bad) else "PASS"
    except Exception as e:  # report and carry on with the batch
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def _prefetch(uri) -> None:
    """Download a session's check files; errors are left for check_session to report."""
    if is_s3_uri(str(uri)):
        try:
            download_session(str(uri), include=CHECK_INCLUDE, quiet=True)
        except Exception:
            pass


def check_sessions(sessions, max_workers: int = 8, **kwargs) -> pd.DataFrame:
    """Run :func:`check_session` over many sessions; one row each, in the order given.

    ``sessions`` is a list of URIs / local paths, or the dicts returned by
    ``s3_loading.latest_sessions`` / ``find_sessions`` (their rig, type and dates are kept).

    Sessions are downloaded ``max_workers`` at a time in background threads, and each one is
    checked as soon as its files arrive, so downloading and checking overlap. A first run of
    100 sessions takes ~1-2 min instead of ~10. ``max_workers=1`` (and the browser, which has
    no threads) runs them one at a time.
    """
    metas = [s if isinstance(s, dict) else {"uri": s} for s in sessions]
    rows = [None] * len(metas)
    width = len(str(len(metas)))

    def finish(done, i):
        meta = metas[i]
        row = check_session(meta["uri"], **kwargs)
        row.update({k: meta.get(k) for k in ("instrument_id", "acquisition_type", "acquired")
                    if k in meta})
        rows[i] = row
        print(f"[{done:>{width}}/{len(metas)}] {row['status']:<5} {row['session']}", flush=True)

    if int(max_workers) <= 1 or sys.platform == "emscripten":   # no threads in the browser
        for done, i in enumerate(range(len(metas)), 1):
            finish(done, i)
    else:
        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            pending = {pool.submit(_prefetch, m["uri"]): i for i, m in enumerate(metas)}
            for done, future in enumerate(as_completed(pending), 1):
                finish(done, pending[future])

    table = pd.DataFrame(rows)
    for col in ("orders_ok", "orders_judged", "not_judged", "sites_ok", "sites"):
        table[col] = table[col].astype("Int64")   # integers that may be missing (ERROR rows)
    first = [c for c in ("status", "instrument_id", "acquisition_type", "session", "acquired",
                         "orders_ok", "orders_judged", "not_judged", "sites_ok", "sites",
                         "max_conflict_ms", "fault", "first_failure", "error", "uri") if c in table]
    return table[first]


def summary_line(table: pd.DataFrame) -> str:
    """e.g. '38/40 sessions fine - 1 FAIL, 1 ERROR'."""
    counts = table["status"].value_counts()
    n_pass = int(counts.get("PASS", 0))
    extra = ", ".join(f"{int(counts[s])} {s}" for s in ("FAIL", "ERROR") if counts.get(s))
    return f"{n_pass}/{len(table)} sessions fine" + (f" - {extra}" if extra else "")


# -----------------------------
# Plotting
# -----------------------------

def plot_timeline(results, openings, window=None, title=None, max_labels=40):
    """Ordered channels (markers) against the valves that actually conducted (bars).
    window: (start, end) in seconds since the first order."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t0 = results["t_command"].min()
    channels = sorted({c for e in results["expected"] for c in e} | {int(c) for c in openings["channel"]})
    cmap = plt.get_cmap("tab10")
    colors = {c: cmap(i % 10) for i, c in enumerate(channels)}
    lo, hi = window if window else (-np.inf, np.inf)

    fig, ax = plt.subplots(figsize=(14, 4.2))
    for row in results[~results["match"] & results["judged"]].itertuples():
        ax.axvspan(row.t_command - t0, row.t_end - t0, color="red", alpha=0.12, zorder=0)

    vis = openings[(openings["t_close"] - t0 >= lo) & (openings["t_open"] - t0 <= hi)]
    for o in vis.itertuples():
        ax.barh(o.channel, o.t_close - o.t_open, left=o.t_open - t0, height=0.55,
                color=colors[o.channel], zorder=3)

    shown = results[(results["t_command"] - t0 >= lo) & (results["t_command"] - t0 <= hi)]
    crowded = len(shown) > max_labels   # whole-session view: thin overlays so the bars stay visible
    for row in shown.itertuples():
        x = row.t_command - t0
        if not crowded:
            ax.axvline(x, color="0.35", lw=0.8, ls="--", zorder=2)
        for c in row.expected:
            ax.plot([x], [c + (0.38 if crowded else 0)], marker="v" if crowded else ">",
                    ms=3 if crowded else 9, color="black", zorder=5)
        if not crowded:
            ax.annotate(f"#{row.block}", (x, max(channels) + 0.75), ha="left", va="top",
                        fontsize=8, color="red" if (row.judged and not row.match) else "0.3")

    ax.set_yticks(channels)
    ax.set_yticklabels([f"Valve {c}" for c in channels])
    ax.set_ylim(min(channels) - 0.9, max(channels) + 1.3)
    if window:
        ax.set_xlim(*window)
    ax.set_xlabel(f"Time since first order (s)    [t0 = {t0:.3f}]")
    ax.set_title(title or "Ordered odor channel vs actual olfactometer valve state")
    ax.legend(handles=[plt.Line2D([], [], marker="v" if crowded else ">", ls="", color="black",
                                  label="software order"),
                       Patch(color="red", alpha=0.12, label="order not followed")],
              loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig
