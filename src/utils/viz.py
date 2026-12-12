"""Interactive (plotly) figures for the session viewer.

Every function takes :class:`utils.pipeline.SessionResult` objects and returns a
``plotly.graph_objects.Figure`` (or None when the session has nothing to show), so the
same figures work in the marimo viewer, in Jupyter, or saved with ``fig.write_html``.

The matplotlib figures in ``plots.py`` / ``odor_check.plot_timeline`` stay for notebooks.

Colour follows the entity: each valve keeps one hue everywhere (main olfactometer
valves 0-3, then extension valves). Session colours in comparisons follow the selection
order. Hues are the validated categorical order from the dataviz reference palette.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


#: Categorical slots, fixed order (never cycled past 8; a 9th entity folds to OTHER).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
#: Sessions 9-16 in a comparison: a variant of slots 1-8, same order (session 9 is the
#: blue's variant...). Darker except the purple, which is lighter: chosen to keep each
#: colour as far as possible (OKLab, also under simulated protanopia / deuteranopia)
#: from the other 15, at least 15 from its own base and readable on white.
PALETTE_VARIANTS = ["#113865", "#8e421c", "#00604d", "#9b6a00", "#98516e", "#003e0a", "#a997ee", "#6a2020"]
OTHER = "#9c9c9c"
#: Status colours, reserved for QC states (always shown with a text label too).
STATUS = {"PASS": "#0aac23", "WARN": "#fbb315", "FAIL": "#dc3c3d", "SKIP": "#9c9c9c", "ERROR": "#dc3c3d"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

#: Above this many points a trace is decimated (min/max per bucket keeps the peaks).
MAX_POINTS = 20_000
#: Points shared by all the traces of one overlay figure (Channels, Compare). Keeps a
#: 10-session comparison at ~1 MB per figure; marimo refuses outputs over 10 MB.
FIGURE_POINTS = 100_000
#: Per-trace limits within that budget: never fewer than this (shape and edges stay
#: readable at plot width), never more than this (no gain on screen).
TRACE_POINTS_MIN, TRACE_POINTS_MAX = 600, 3_000
#: Above this many valve openings, PID background bands are skipped (the valve lane stays).
MAX_BANDS = 400


# -----------------------------
# Helpers
# -----------------------------

def valve_color(olfactometer: int, channel: int) -> str:
    """Colour of a valve, the same in every figure."""
    slot = int(olfactometer) * 4 + int(channel)
    return PALETTE[slot] if slot < len(PALETTE) else OTHER


def session_colors(names) -> dict[str, str]:
    """Colour per session name, in the order given: the palette for sessions 1-8, its
    variants for 9-16 (PALETTE_VARIANTS), grey past the 16th."""
    colors = PALETTE + PALETTE_VARIANTS
    return {n: (colors[i] if i < len(colors) else OTHER) for i, n in enumerate(names)}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _shades(hex_color: str, n: int, spread: tuple[float, float] = (-0.55, 0.45)) -> list[str]:
    """`n` shades of one hue, light to dark (tint with white, then shade with black), so
    repeats of a channel keep the channel's colour but stay distinguishable. `spread`:
    how far towards white (negative) and black (positive) the lightest and darkest go."""
    h = hex_color.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)
    out = []
    for t in (np.linspace(*spread, n) if n > 1 else [0.0]):
        mixed = rgb + (255 - rgb) * -t if t < 0 else rgb * (1 - t)
        out.append("#" + "".join(f"{int(round(v)):02x}" for v in mixed))
    return out


def _style(fig: go.Figure, height: int, hovermode: str = "x unified", **layout) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=12, color=INK),
        margin=dict(l=64, r=24, t=40, b=48), hovermode=hovermode,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2),
                    traceorder="normal"),
        hoverlabel=dict(font=dict(family=FONT)), **layout)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2),
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor=AXIS,
                     spikedash="solid")
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2))
    return fig


def _decimate(series: pd.Series, max_points: int = MAX_POINTS) -> pd.Series:
    """Min/max per bucket so long traces stay light without losing peaks."""
    n = len(series)
    if n <= max_points:
        return series
    bucket = int(np.ceil(n / (max_points / 2)))
    values = series.to_numpy(dtype=float)
    n_buckets = int(np.ceil(n / bucket))
    padded = np.full(n_buckets * bucket, np.nan)
    padded[:n] = values
    chunks = padded.reshape(n_buckets, bucket)
    filled = ~np.isnan(chunks).all(axis=1)              # all-NaN buckets have no min/max
    offsets = np.arange(n_buckets)[filled] * bucket
    lo = offsets + np.nanargmin(chunks[filled], axis=1)
    hi = offsets + np.nanargmax(chunks[filled], axis=1)
    keep = np.unique(np.concatenate([lo, hi]))          # sorted, so time stays in order
    return series.iloc[keep]


def _trace_budget(n_traces: int) -> int:
    """Points per trace when `n_traces` share one figure (FIGURE_POINTS)."""
    return int(np.clip(FIGURE_POINTS // max(n_traces, 1), TRACE_POINTS_MIN, TRACE_POINTS_MAX))


def _f32(values) -> np.ndarray:
    """float32 for plotting: plotly sends it as 4 bytes a value instead of 8."""
    return np.asarray(values, dtype=np.float32)


def _break_gaps(series: pd.Series, max_gap: float = 0.5) -> pd.Series:
    """Insert NaN where samples are more than `max_gap` s apart, so a line is not drawn
    across a period with no data (ChannelNActualFlow is only sent while a channel flows)."""
    if len(series) < 2:
        return series
    t = series.index.to_numpy(dtype=float)
    gaps = np.flatnonzero(np.diff(t) > max_gap)
    if not len(gaps):
        return series
    fill = pd.Series(np.nan, index=t[gaps] + 1e-6, name=series.name)
    return pd.concat([series, fill]).sort_index()


def _intervals(state: pd.DataFrame, column: str) -> list[tuple[float, float]]:
    """Open intervals (harp seconds) of one boolean column of a valve-state log."""
    series = state[column].astype(bool)
    out, t_open = [], None
    for t, is_open in series.items():
        if is_open and t_open is None:
            t_open = float(t)
        elif not is_open and t_open is not None:
            out.append((t_open, float(t)))
            t_open = None
    if t_open is not None:
        out.append((t_open, float(series.index[-1])))
    return out


def _olfactometers(result) -> list[tuple[int, str]]:
    """(olfactometer index, register suffix) for the main olfactometer and extensions."""
    out = [(0, "")]
    for key in result.registers:
        if key.startswith("OdorValveState_m"):
            i = int(key.rsplit("_m", 1)[1])
            out.append((i, f"_m{i}"))
    return out


def _valve_names(result, olf: int) -> dict[int, str]:
    return result.valve_names.get(olf, {})


def _carriers(result) -> dict:
    return result.carriers or {0: (3,)}


def _flow_label(result, channel: int, olf: int = 0) -> str:
    """'ethyl butyrate', 'carrier (channel 3)', 'channel 4' ..."""
    if channel in _carriers(result).get(olf, ()):
        return f"carrier (channel {channel})"
    return _valve_names(result, olf).get(channel) or f"channel {channel}"


def _valve_lanes(result) -> list[dict]:
    """Every non-carrier odor valve with its openings: olf, channel, label, colour, intervals."""
    lanes = []
    carriers = _carriers(result)
    for olf, suffix in _olfactometers(result):
        state = result.registers.get(f"OdorValveState{suffix}")
        if state is None:
            continue
        names = _valve_names(result, olf)
        for column in state.columns:
            channel = int(column.replace("Valve", ""))
            if channel in carriers.get(olf, ()):
                continue
            name = names.get(channel) or f"valve {channel}"
            label = f"{name} (olf {olf} · valve {channel})" if len(_olfactometers(result)) > 1 \
                else f"{name} (valve {channel})"
            lanes.append({"olf": olf, "channel": channel, "label": label,
                          "color": valve_color(olf, channel), "intervals": _intervals(state, column)})
    return lanes


# -----------------------------
# Single session
# -----------------------------

def overview(result, pid_range=None) -> go.Figure:
    """Whole session: PID (with valve bands), flow per channel, and a valve/order lane.

    Bands on the PID: lighter = odor valve open, darker = end valve open while that
    odor valve was open. Rows share the time axis (seconds from session start).
    """
    t0 = result.t0
    has_pid = result.pid is not None and len(result.pid) > 0
    flows = {c: result.actual_flow(c) for c in range(5)}
    flows = {c: f for c, f in flows.items() if f is not None}
    lanes = _valve_lanes(result)

    rows = (["PID"] if has_pid else []) + (["Flow (ml/min)"] if flows else []) + ["Valves"]
    heights = {"PID": 0.42, "Flow (ml/min)": 0.30, "Valves": 0.28}
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[heights[r] for r in rows])
    row_of = {name: i + 1 for i, name in enumerate(rows)}

    if has_pid:
        pid = _decimate(result.pid)
        fig.add_trace(go.Scattergl(x=pid.index - t0, y=pid.values, name="PID", mode="lines",
                                   line=dict(color=INK, width=1.2), hovertemplate="%{y:.0f}"),
                      row=row_of["PID"], col=1)
        end = result.registers.get("EndValveState")
        end_intervals = _intervals(end, "EndValve0") if end is not None and "EndValve0" in end else []
        if sum(len(l["intervals"]) for l in lanes) <= MAX_BANDS:
            for lane in lanes:
                for lo, hi in lane["intervals"]:
                    fig.add_vrect(x0=lo - t0, x1=hi - t0, fillcolor=_rgba(lane["color"], 0.12),
                                  line_width=0, layer="below", row=row_of["PID"], col=1)
                    for elo, ehi in end_intervals:
                        a, b = max(lo, elo), min(hi, ehi)
                        if b > a:
                            fig.add_vrect(x0=a - t0, x1=b - t0, fillcolor=_rgba(lane["color"], 0.28),
                                          line_width=0, layer="below", row=row_of["PID"], col=1)
        fig.update_yaxes(title_text="PID", row=row_of["PID"], col=1,
                         **({"range": list(pid_range)} if pid_range else {}))

    if flows:
        row = row_of["Flow (ml/min)"]
        target = result.registers.get("ChannelsTargetFlow")
        t_end = max(float(f.index[-1]) for f in flows.values())
        for channel, series in flows.items():
            label = _flow_label(result, channel)
            color = valve_color(0, channel) if channel < 4 else OTHER
            series = _break_gaps(_decimate(series))
            fig.add_trace(go.Scattergl(x=series.index - t0, y=series.values, mode="lines",
                                       name=label, legendgroup=f"flow{channel}",
                                       line=dict(color=color, width=1.4),
                                       hovertemplate="%{y:.1f}"), row=row, col=1)
            column = f"Channel{channel}"
            if target is not None and column in target and len(target):
                tx = np.append(target.index.to_numpy(), t_end) - t0
                ty = np.append(target[column].to_numpy(), target[column].iloc[-1])
                fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", line_shape="hv",
                                         name=f"{label} target", legendgroup=f"flow{channel}",
                                         showlegend=False, line=dict(color=color, width=1, dash="dot"),
                                         hovertemplate="target %{y:.0f}"), row=row, col=1)
        fig.update_yaxes(title_text="Flow (ml/min)", row=row, col=1)

    _add_lanes(fig, result, lanes, row_of["Valves"], t0)
    fig.update_xaxes(title_text="Time from session start (s)", row=len(rows), col=1)
    return _style(fig, height=260 + 180 * len(rows))


def _add_lanes(fig, result, lanes, row, t0, window=None):
    """Valve openings as horizontal bars, one lane per valve; orders as markers; blocks
    whose order was not followed shaded in the critical status colour."""
    lane_index = {(l["olf"], l["channel"]): i for i, l in enumerate(lanes)}
    lo_w, hi_w = window if window else (-np.inf, np.inf)

    res = result.order_results
    if res is not None and len(res):
        bad = res[~res["match"] & res["judged"]]
        for r in bad.itertuples():
            if r.t_end - t0 >= lo_w and r.t_command - t0 <= hi_w:
                fig.add_vrect(x0=r.t_command - t0, x1=r.t_end - t0, fillcolor=_rgba(STATUS["FAIL"], 0.15),
                              line_width=0, layer="below", row=row, col=1)

    for i, lane in enumerate(lanes):
        bars = [(lo, hi) for lo, hi in lane["intervals"] if hi - t0 >= lo_w and lo - t0 <= hi_w]
        if not bars:
            continue
        fig.add_trace(go.Bar(
            base=[lo - t0 for lo, _ in bars], x=[hi - lo for lo, hi in bars], y=[i] * len(bars),
            orientation="h", width=0.6, marker=dict(color=lane["color"], line_width=0),
            name=lane["label"], showlegend=False,
            customdata=[[lo - t0, hi - t0] for lo, hi in bars],
            hovertemplate=f"{lane['label']}<br>open %{{customdata[0]:.3f}}–%{{customdata[1]:.3f}} s"
                          "<extra></extra>"), row=row, col=1)

    if res is not None and len(res):
        xs, ys, text, colors = [], [], [], []
        for r in res.itertuples():
            x = r.t_command - t0
            if not lo_w <= x <= hi_w:
                continue
            for c in r.expected:
                key = (r.olfactometer, c)
                if key in lane_index:
                    failed = r.judged and not r.match
                    xs.append(x)
                    ys.append(lane_index[key] + 0.42)
                    text.append(f"order #{r.block}: {r.odorant}<br>{r.verdict}"
                                + (f"<br>{r.fault}" if failed and r.fault else ""))
                    colors.append(STATUS["FAIL"] if failed else INK)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="software order",
                                 marker=dict(symbol="triangle-down", size=9, color=colors,
                                             line=dict(color="#ffffff", width=1)),
                                 text=text, hovertemplate="%{text}<extra></extra>"), row=row, col=1)

    fig.update_yaxes(tickmode="array", tickvals=list(range(len(lanes))),
                     ticktext=[l["label"] for l in lanes], range=[-0.6, len(lanes) - 0.1],
                     showgrid=False, row=row, col=1)
    fig.update_layout(barmode="overlay")


def order_timeline(result, window=None, title=None) -> go.Figure | None:
    """Ordered valve (markers) vs the valves that actually conducted (bars).
    ``window`` = (start, end) in seconds from session start, to zoom on a failure."""
    if result.order_results is None:
        return None
    lanes = _valve_lanes(result)
    fig = make_subplots(rows=1, cols=1)
    _add_lanes(fig, result, lanes, 1, result.t0, window)
    if window:
        fig.update_xaxes(range=list(window))
    fig.update_xaxes(title_text="Time from session start (s)")
    fig.update_layout(title=dict(text=title or "", font=dict(size=13, color=INK_2)))
    return _style(fig, height=140 + 34 * max(len(lanes), 2), hovermode="closest")


def channel_plot(result, channel: str, pid_range=None, subtract_baseline=False) -> go.Figure | None:
    """One channel's repeats, aligned on pulse start: end valve | odor valve columns,
    PID on top and that channel's flow below. Dashed line: median pulse end.
    Repeats keep the channel's colour, from light (first repeat) to dark (last), the same
    shade in every panel; the legend and hover name each repeat."""
    pulses = [p for p in result.pulses if p.active_channel == channel]
    if not pulses:
        return None
    channel_index = int(channel.replace("Channel", ""))
    flow = result.actual_flow(channel_index)
    in_legend = set()
    n_repeats = max(p.idx for p in pulses) + 1
    shade_of = dict(enumerate(_shades(valve_color(0, channel_index), n_repeats)))
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes="rows",
                        row_heights=[0.65, 0.35], vertical_spacing=0.06, horizontal_spacing=0.04,
                        subplot_titles=("End valve", "Odor valve", "", ""))
    budget = _trace_budget(len(pulses))
    for col, by_end in ((1, True), (2, False)):
        group = sorted((p for p in pulses if p.created_by_envalve == by_end), key=lambda p: p.idx)
        for k, p in enumerate(group):
            y = _decimate(p.slice_df.iloc[:, 0], budget)
            if subtract_baseline:
                y = y - p.pre_pulse.mean
            x = _f32(y.index.to_numpy() - p.pulse_start)
            label = f"repeat {p.idx}"
            color = shade_of[p.idx]
            fig.add_trace(go.Scattergl(x=x, y=_f32(y), mode="lines", name=label,
                                       legendgroup=label, showlegend=label not in in_legend,
                                       legendrank=p.idx, line=dict(color=color, width=1.4),
                                       hovertemplate=f"{label}: %{{y:.0f}}<extra></extra>"),
                          row=1, col=col)
            in_legend.add(label)
            if flow is not None:
                f = _break_gaps(flow[(flow.index >= p.data_start) & (flow.index <= p.data_end)])
                fig.add_trace(go.Scattergl(x=f.index.to_numpy() - p.pulse_start, y=f.to_numpy(),
                                           mode="lines", name=label, legendgroup=label,
                                           showlegend=False, line=dict(color=color, width=1.2),
                                           hovertemplate=f"{label}: %{{y:.1f}} ml/min<extra></extra>"),
                              row=2, col=col)
        if group:
            end = float(np.median([p.pulse_duration for p in group]))
            for row in (1, 2):
                fig.add_vline(x=0, line=dict(color=AXIS, width=1), row=row, col=col)
                fig.add_vline(x=end, line=dict(color=AXIS, width=1, dash="dash"), row=row, col=col)
        else:
            fig.add_annotation(text="No repeats found", showarrow=False, x=0.5, y=0.5,
                               xref=f"x{col} domain" if col > 1 else "x domain",
                               yref="y domain", font=dict(color=INK_2))
    fig.update_yaxes(title_text="PID" + (" − baseline" if subtract_baseline else ""), row=1, col=1,
                     **({"range": list(pid_range)} if pid_range and not subtract_baseline else {}))
    fig.update_yaxes(title_text="Flow (ml/min)", row=2, col=1)
    fig.update_xaxes(title_text="Time from pulse start (s)", row=2)
    _style(fig, height=580, hovermode="closest")
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.08))   # legend above the column titles
    return fig


# -----------------------------
# Several sessions
# -----------------------------

def compare_overview(results: dict, pid_range=None) -> go.Figure | None:
    """PID of every session, each timed from its own start. ``results``: name -> SessionResult."""
    with_pid = {n: r for n, r in results.items() if r.pid is not None}
    if not with_pid:
        return None
    colors = session_colors(results)
    fig = go.Figure()
    budget = min(MAX_POINTS // 2, FIGURE_POINTS // len(with_pid))
    for name, r in with_pid.items():
        pid = _decimate(r.pid, budget)
        fig.add_trace(go.Scattergl(x=_f32(pid.index - r.t0), y=_f32(pid), mode="lines", name=name,
                                   line=dict(color=colors[name], width=1.2),
                                   hovertemplate="%{y:.0f}"))
    fig.update_xaxes(title_text="Time from session start (s)")
    fig.update_yaxes(title_text="PID", **({"range": list(pid_range)} if pid_range else {}))
    return _style(fig, height=420)


def compare_channel(results: dict, channel: str, valve: str = "odor valve",
                    subtract_baseline=True) -> go.Figure | None:
    """One channel's repeats from several sessions, aligned on pulse start. Each session has
    its own colour; its repeats go from light (first) to dark (last) in that colour, as in
    :func:`channel_plot`. ``valve``: 'odor valve' or 'end valve'."""
    colors = session_colors(results)
    by_end = valve == "end valve"
    fig = go.Figure()
    groups = {name: [p for p in r.pulses if p.active_channel == channel and p.created_by_envalve == by_end]
              for name, r in results.items()}
    budget = _trace_budget(sum(map(len, groups.values())))
    # past 8 sessions, session k+8 is a variant of session k's colour: narrower repeat
    # shading keeps the two sessions' repeats from running into each other
    spread = (-0.55, 0.45) if len(results) <= len(PALETTE) else (-0.25, 0.2)
    for name, r in results.items():
        group = groups[name]
        if not group:
            continue
        shades = dict(enumerate(_shades(colors[name], max(p.idx for p in group) + 1, spread)))
        # legend entry in the session's own colour; the repeat traces below hang off it
        fig.add_trace(go.Scattergl(x=[None], y=[None], mode="lines", name=name, legendgroup=name,
                                   line=dict(color=colors[name], width=2), hoverinfo="skip"))
        for p in sorted(group, key=lambda p: p.idx):
            y = _decimate(p.slice_df.iloc[:, 0], budget)
            if subtract_baseline:
                y = y - p.pre_pulse.mean
            fig.add_trace(go.Scattergl(x=_f32(y.index.to_numpy() - p.pulse_start), y=_f32(y),
                                       mode="lines", name=f"{name} · repeat {p.idx}", legendgroup=name,
                                       showlegend=False, line=dict(color=shades[p.idx], width=1.2),
                                       hovertemplate=f"{name} · repeat {p.idx}: %{{y:.0f}}<extra></extra>"))
    if not fig.data:
        return None
    fig.update_xaxes(title_text="Time from pulse start (s)")
    fig.update_yaxes(title_text="PID" + (" − baseline" if subtract_baseline else ""))
    return _style(fig, height=420, hovermode="closest")


def metric_trend(results: dict, metric: str) -> go.Figure | None:
    """Mean ± SD of a per-pulse metric across sessions (in the order given), one line per
    channel, end valve and odor valve side by side."""
    frames = [r.metrics.assign(session=n) for n, r in results.items() if not r.metrics.empty]
    if not frames or metric not in frames[0]:
        return None
    data = pd.concat(frames)
    order = [n for n in results if n in set(data["session"])]
    stats = (data.groupby(["valve", "channel", "session"])[metric]
             .agg(["mean", "std", "count"]).reset_index())
    odorants = data.groupby("channel")["odorant"].agg(lambda s: " / ".join(dict.fromkeys(s)))

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("End valve", "Odor valve"))
    for col, valve in ((1, "end valve"), (2, "odor valve")):
        for channel, s in stats[stats["valve"] == valve].groupby("channel"):
            s = s.set_index("session").reindex(order)
            color = valve_color(0, int(channel.replace("Channel", "")))
            label = f"{channel} · {odorants[channel]}"
            fig.add_trace(go.Scatter(
                x=order, y=s["mean"], mode="lines+markers", name=label, legendgroup=label,
                showlegend=col == 1, line=dict(color=color, width=2),
                marker=dict(size=8, color=color, line=dict(color="#ffffff", width=2)),
                error_y=dict(type="data", array=s["std"].fillna(0), color=color, thickness=1),
                customdata=s["count"], hovertemplate="%{y:.3g} (n=%{customdata})"),
                row=1, col=col)
    fig.update_yaxes(title_text=metric, row=1, col=1)
    fig.update_xaxes(tickangle=-30)
    _style(fig, height=460)
    fig.update_layout(margin=dict(t=90), legend=dict(y=1.12))   # legend above the column titles
    return fig
