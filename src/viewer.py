import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Olfactometer session viewer")


@app.cell
def _():
    # Session viewer for olfactometer calibrations and VR foraging sessions.
    #   uv run marimo run src/viewer.py      (app)
    #   uv run marimo edit src/viewer.py     (edit as a notebook)
    # All analysis comes from utils/ (pipeline, odor_check, viz), the same code as the notebooks.
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    _src = str(mo.notebook_dir() or Path(".").resolve())
    if _src not in sys.path:
        sys.path.insert(0, _src)

    from utils import viz
    from utils.pipeline import DOCUMENTS, compare_labels, load_or_analyze, prefetch, warm_up
    from utils.s3_loading import find_sessions

    warm_up()   # S3 client and scipy load in the background while a session is picked

    return DOCUMENTS, compare_labels, find_sessions, load_or_analyze, mo, pd, prefetch, viz


@app.cell
def _(mo):
    mo.md("""
    # 👃 Olfactometer session viewer
    Pick sessions from DocDB, paste an `s3://` URI or a local folder. Several sessions
    can be selected: the single-session tabs show the one chosen below, **Compare** shows them all.
    """)
    return


@app.cell
def _(mo):
    # ---------------- DocDB query controls ----------------
    acq_type = mo.ui.dropdown(
        {"Calibrations": ["OlfactometerCalibration"], "VR foraging": ["AindVrForaging"],
         "Both": ["OlfactometerCalibration", "AindVrForaging"]},
        value="Calibrations", label="Type")
    rigs = mo.ui.text(placeholder="FRG.13-A, FRG.13 (empty: all rigs; part of a name matches)",
                      label="Rigs", full_width=True)
    limit = mo.ui.number(start=10, stop=2000, step=10, value=100, label="Newest")
    refresh = mo.ui.run_button(label="Refresh list")
    return acq_type, limit, refresh, rigs


@app.cell
def _(find_sessions, mo, pd, refresh):
    # Every calibration and the newest VR sessions, fetched once: DocDB takes ~7 s whatever
    # the filters, so filtering happens below, in the app. The answer is reused for
    # 10 minutes (also across app restarts); "Refresh list" asks DocDB again.
    SESSION_LIST_MAX_AGE_S = 600
    QUERIES = {"OlfactometerCalibration": 1000, "AindVrForaging": 2000}
    _max_age = 0 if refresh.value else SESSION_LIST_MAX_AGE_S
    sessions_error = None

    def _fetch(item):
        return find_sessions(item[0], limit=item[1], max_age_s=_max_age)

    try:
        with mo.status.spinner(title="Querying DocDB..."):
            try:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(len(QUERIES)) as _pool:
                    _found = [row for rows in _pool.map(_fetch, QUERIES.items()) for row in rows]
            except RuntimeError:                       # no threads (browser)
                _found = [row for item in QUERIES.items() for row in _fetch(item)]
    except Exception as _e:
        _found, sessions_error = [], f"{type(_e).__name__}: {_e}"
    all_sessions = pd.DataFrame(_found, columns=["name", "acquisition_type", "instrument_id",
                                                 "subject_id", "acquired", "uploaded", "uri"])
    all_sessions["acquired"] = all_sessions["acquired"].astype(str).str[:19].str.replace("T", " ")
    all_sessions = all_sessions.sort_values("uploaded", ascending=False, ignore_index=True)
    return all_sessions, sessions_error


@app.cell
def _(acq_type, all_sessions, limit, rigs):
    _rig_parts = [r.strip().lower() for r in rigs.value.split(",") if r.strip()]
    _keep = all_sessions["acquisition_type"].isin(acq_type.value)
    if _rig_parts:
        _rig = all_sessions["instrument_id"].fillna("").str.lower()
        _keep &= _rig.apply(lambda r: any(part in r for part in _rig_parts))
    sessions_df = all_sessions[_keep].head(int(limit.value)).reset_index(drop=True)
    return (sessions_df,)


@app.cell
def _(mo, sessions_df):
    session_table = mo.ui.table(
        sessions_df.drop(columns=["uploaded"]).rename(
            columns={"acquisition_type": "type", "instrument_id": "rig", "subject_id": "subject"}),
        selection="multi", page_size=10, label="DocDB sessions (newest first); tick one or more")
    return (session_table,)


@app.cell
def _(mo):
    manual, set_manual = mo.state([])
    return manual, set_manual


@app.cell
def _(mo):
    path_box = mo.ui.text(placeholder="s3://aind-open-data/calibration_...  or  C:\\Data\\session_folder",
                          full_width=True, label="Add a session by s3 URI or local path")
    add_button = mo.ui.run_button(label="Add")
    clear_button = mo.ui.run_button(label="Clear added sessions")
    return add_button, clear_button, path_box


@app.cell
def _(add_button, path_box, set_manual):
    if add_button.value and path_box.value.strip():
        _p = path_box.value.strip().strip('"')
        set_manual(lambda current: current if _p in current else current + [_p])
    return


@app.cell
def _(clear_button, set_manual):
    if clear_button.value:
        set_manual([])
    return


@app.cell
def _(manual, session_table):
    # Every selected session: table rows first, then the added paths
    selected = list(dict.fromkeys(list(session_table.value["uri"]) + list(manual())))
    return (selected,)


@app.cell
def _():
    # name -> SessionResult, kept for the whole app run so re-selecting is instant
    cache = {}
    return (cache,)


@app.cell
def _(cache, load_or_analyze, mo, prefetch, selected):
    results, load_errors = {}, {}
    _new = [s for s in selected if s not in cache]
    if len(_new) > 1:
        with mo.status.spinner(title=f"Downloading {len(_new)} sessions..."):
            prefetch(_new)                             # in parallel; errors resurface below
    for _source in selected:
        if _source not in cache:
            try:
                with mo.status.spinner(title=f"Loading and analysing {_source}..."):
                    # saved results are reused (S3 sessions); local folders are analysed
                    cache[_source] = load_or_analyze(_source)
            except Exception as _e:
                load_errors[_source] = f"{type(_e).__name__}: {_e}"
                continue
        results[cache[_source].name] = cache[_source]
    return load_errors, results


@app.cell
def _(mo, results):
    focus = mo.ui.dropdown(list(results), value=next(iter(results), None),
                           label="Session shown in the single-session tabs") if results else None
    return (focus,)


@app.cell
def _(focus, load_errors, mo, results):
    _items = []
    if focus is not None and len(results) > 1:
        _items.append(focus)
    elif results:
        _r = next(iter(results.values()))
        _items.append(mo.md(f"**{_r.name}** · {_r.rig_info.get('rig_name', '?')} · "
                            f"{'calibration' if _r.is_calibration else 'VR foraging' if _r.is_calibration is False else ''}"))
    else:
        _items.append(mo.md("*No session loaded yet: pick one in the Sessions tab.*"))
    for _src, _err in load_errors.items():
        _items.append(mo.callout(mo.md(f"Could not load `{_src}`: {_err}"), kind="danger"))
    mo.vstack(_items)
    return


@app.cell
def _(focus, results):
    result = results.get(focus.value) if focus is not None else None
    return (result,)


@app.cell
def _(mo):
    tabs = mo.ui.tabs({name: "" for name in
                       ["Sessions", "Summary", "Overview", "Channels", "Order check", "Compare", "Metadata"]},
                      value="Sessions")
    tabs
    return (tabs,)


@app.cell
def _(acq_type, add_button, clear_button, limit, manual, mo, path_box, refresh, rigs,
      session_table, sessions_error, tabs):
    mo.stop(tabs.value != "Sessions")
    mo.vstack([
        mo.hstack([acq_type, rigs, limit, refresh], justify="start", align="end"),
        mo.callout(mo.md(f"Could not query DocDB: {sessions_error}"), kind="warn") if sessions_error
        else session_table,
        mo.hstack([path_box, add_button, clear_button], justify="start", align="end"),
        mo.md("Added: " + ", ".join(f"`{p}`" for p in manual())) if manual() else mo.md(""),
    ], gap=1)
    return


@app.cell
def _(viz):
    def status_badge(status):
        """Coloured pill that also spells the status, so colour never carries it alone."""
        color = viz.STATUS.get(status, viz.OTHER)
        return (f'<span style="display:inline-block;min-width:3.6em;text-align:center;font-weight:600;'
                f'font-size:11px;padding:1px 8px;border-radius:999px;color:{color};'
                f'border:1px solid {color};background:{color}1f">{status}</span>')

    def scalar_items(d):
        return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float, str, bool)) and v is not None}

    return scalar_items, status_badge


@app.cell
def _(mo):
    average_repeats = mo.ui.switch(value=False, label="Average across repeats")
    return (average_repeats,)


@app.cell
def _(average_repeats, mo, pd, result, scalar_items, status_badge, tabs):
    mo.stop(tabs.value != "Summary")
    mo.stop(result is None, mo.callout("No session loaded. Pick one in the Sessions tab.", kind="info"))

    _params = scalar_items(result.task_parameters)
    _tiles = [mo.stat(value=str(result.rig_info.get("rig_name", "?")), label="Rig",
                      caption=result.rig_info.get("computer_name", "")),
              mo.stat(value="Calibration" if result.is_calibration else "VR foraging", label="Session type")]
    _tiles += [mo.stat(value=str(v), label=k.replace("_", " ")) for k, v in _params.items()
               if k not in ("rng_seed", "aind_behavior_services_pkg_version")][:6]

    _odorants = pd.DataFrame([{"channel": c, **cfg} for c, cfg in result.channel_cfg.items()
                              if cfg.get("odorant")])
    _checks = "".join(
        f'<tr><td style="padding:4px 8px">{status_badge(c["status"])}</td>'
        f'<td style="padding:4px 8px;font-weight:600">{c["check"]}</td>'
        f'<td style="padding:4px 8px;color:#666">{c["detail"]}</td></tr>' for c in result.checks)

    _metrics = result.metrics
    if average_repeats.value and not _metrics.empty:
        _metrics = (_metrics.drop(columns=["repeat", "group", "pulse_start_s"])
                    .groupby(["channel", "odorant", "valve"]).mean(numeric_only=True).reset_index())
    _extra = []
    if result.errors:
        _extra.append(mo.accordion({f"Errors ({len(result.errors)})": mo.vstack(
            [mo.md(f"**{k}**\n```\n{v}\n```") for k, v in result.errors.items()])}))
    if result.log.strip():
        _extra.append(mo.accordion({"Loader output": mo.plain_text(result.log[-20000:])}))

    mo.vstack([
        mo.hstack(_tiles, justify="start", wrap=True),
        mo.hstack([
            mo.vstack([mo.md("### Odorants"), mo.ui.table(_odorants, selection=None, show_download=False)
                       if not _odorants.empty else mo.md("*none configured*")]),
            mo.vstack([mo.md("### QC checks"), mo.Html(f"<table>{_checks}</table>")]),
        ], widths=[1, 2], align="start", gap=2),
        mo.md("### Pulse metrics"),
        average_repeats if not result.metrics.empty else mo.md(""),
        mo.ui.table(_metrics.round(4), selection=None, page_size=15) if not _metrics.empty
        else mo.md("*No PID pulses: this session has no PID recording.*"),
        *_extra,
    ], gap=1)
    return


@app.cell
def _(mo, result, tabs, viz):
    mo.stop(tabs.value != "Overview")
    mo.stop(result is None, mo.callout("No session loaded. Pick one in the Sessions tab.", kind="info"))
    mo.vstack([
        mo.md("PID bands: lighter = odor valve open, darker = end valve also open. Flow: solid = "
              "measured, dotted = target. Valves: bars = open, ▼ = software order (red if not "
              "followed, block shaded). Drag to zoom, double-click to reset."),
        viz.overview(result),
    ])
    return


@app.cell
def _(mo, result):
    _channels = sorted(result.metrics["channel"].unique()) if result is not None and not result.metrics.empty else []
    channel_pick = mo.ui.dropdown(
        {f"{c} · {result.odorant(c)}": c for c in _channels},
        value=f"{_channels[0]} · {result.odorant(_channels[0])}" if _channels else None,
        label="Channel") if _channels else None
    subtract_baseline = mo.ui.switch(value=False, label="Subtract baseline")
    return channel_pick, subtract_baseline


@app.cell
def _(channel_pick, mo, result, subtract_baseline, tabs, viz):
    mo.stop(tabs.value != "Channels")
    mo.stop(result is None, mo.callout("No session loaded. Pick one in the Sessions tab.", kind="info"))
    mo.stop(channel_pick is None, mo.callout("No PID pulses in this session.", kind="info"))
    mo.vstack([
        mo.hstack([channel_pick, subtract_baseline], justify="start"),
        mo.md("Every repeat aligned on its pulse start (solid line); dashed = median pulse end. "
              "Repeats go from light (first) to dark (last); click one in the legend to hide it."),
        viz.channel_plot(result, channel_pick.value, subtract_baseline=subtract_baseline.value),
    ])
    return


@app.cell
def _(mo):
    show_all_orders = mo.ui.switch(value=False, label="Show every order (not only problems)")
    return (show_all_orders,)


@app.cell
def _(mo, result, show_all_orders, status_badge, tabs, viz):
    mo.stop(tabs.value != "Order check")
    mo.stop(result is None, mo.callout("No session loaded. Pick one in the Sessions tab.", kind="info"))
    mo.stop(result.order_results is None,
            mo.callout(mo.md(f"Order check could not run:\n```\n{result.errors.get('orders', '')}\n```"),
                       kind="warn"))

    _s = result.order_summary
    _res = result.order_results
    _bad = _res[~_res["match"] & _res["judged"]]
    _head = mo.Html(
        f"{status_badge(_s.get('status', '?'))} &nbsp; <b>{_s.get('orders_ok')}/{_s.get('orders_judged')}</b> "
        f"orders followed · {_s.get('not_judged') or 0} too short to judge"
        + (f" · sites {_s.get('sites_ok')}/{_s.get('sites')}" if _s.get("sites") else "")
        + (f"<br><b>Fault:</b> {_s['fault']}" if _s.get("fault") else ""))
    _shown = _res if show_all_orders.value else _bad
    _table = _shown.assign(t_command=_shown["t_command"] - result.t0, t_end=_shown["t_end"] - result.t0)
    _cols = ["block", "olfactometer", "t_command", "odorant", "expected", "observed", "conflicting",
             "conflict_s", "send_lag_s", "endvalve_mode", "verdict", "fault"]
    _zooms = []
    for _row in _bad.head(5).itertuples():
        _lo, _hi = _row.t_command - result.t0, _row.t_end - result.t0
        _pad = max(2.0, 0.15 * (_hi - _lo))
        _zooms.append(viz.order_timeline(result, window=(_lo - _pad, _hi + _pad),
                                         title=f"Block #{_row.block}: {_row.odorant} → {_row.verdict}"))
    mo.vstack([
        _head,
        mo.md("Each software order opens a *block* that lasts until the next order; inside it only the "
              "ordered valve may conduct for more than 50 ms. `send_lag_s` is when the software actually "
              "sent the valve command (from HarpCommands)."),
        show_all_orders,
        mo.ui.table(_table[[c for c in _cols if c in _table]].round(3), selection=None, page_size=10)
        if len(_table) else mo.md("*Every judged order was followed.*"),
        viz.order_timeline(result, title="Whole session"),
        *_zooms,
    ], gap=1)
    return


@app.cell
def _(mo, results):
    _metric_names = ["pid_delta", "pid_plateau", "pid_baseline", "squareness", "rise_delay_s",
                     "duration_s", "plateau_slope"]
    compare_metric = mo.ui.dropdown(_metric_names, value="pid_delta", label="Metric")
    _channels = sorted({c for r in results.values() if not r.metrics.empty for c in r.metrics["channel"]})
    compare_channel_pick = mo.ui.dropdown(_channels, value=_channels[0] if _channels else None,
                                          label="Channel") if _channels else None
    compare_valve = mo.ui.dropdown(["odor valve", "end valve"], value="odor valve", label="Valve")
    return compare_channel_pick, compare_metric, compare_valve


@app.cell
def _(compare_channel_pick, compare_labels, compare_metric, compare_valve, mo, pd, results, status_badge,
      tabs, viz):
    mo.stop(tabs.value != "Compare")
    mo.stop(len(results) < 2, mo.callout("Select two or more sessions in the Sessions tab to compare them.",
                                         kind="info"))
    # Short unique tags (rig + date, -2/-3 for repeats of the same day) label every plot and table
    _tagged = compare_labels(results.values())
    _colors = viz.session_colors(_tagged)
    _rows = []
    for _n, _r in _tagged.items():
        _qc = {c["check"]: c["status"] for c in _r.checks}
        _rows.append({"": f'<span style="color:{_colors[_n]}">●</span>', "tag": _n,
                      "session": _r.name, "rig": _r.rig_info.get("rig_name"),
                      "type": "calibration" if _r.is_calibration else "VR foraging",
                      "pulses": len(_r.pulses),
                      **{k: status_badge(v) for k, v in _qc.items()}})
    _qc_table = pd.DataFrame(_rows).fillna("")
    _data = pd.concat([_r.metrics.assign(tag=_n) for _n, _r in _tagged.items() if not _r.metrics.empty]
                      ) if any(not _r.metrics.empty for _r in _tagged.values()) else pd.DataFrame()
    _items = [mo.md("### Sessions and QC"), mo.Html(_qc_table.to_html(escape=False, index=False, border=0))]
    if not _data.empty:
        _pivot = (_data.groupby(["tag", "channel", "odorant", "valve"])[compare_metric.value]
                  .mean().unstack(["channel", "valve"]).round(3))
        _pivot.columns = [f"{c} · {v}" for c, v in _pivot.columns]
        _pivot = _pivot.reset_index()
        _items += [mo.md("### Metric across sessions"), compare_metric,
                   mo.ui.table(_pivot, selection=None),
                   viz.metric_trend(_tagged, compare_metric.value),
                   mo.md("### PID traces"), viz.compare_overview(_tagged)]
        if compare_channel_pick is not None:
            _items += [mo.md("### One channel, every session"),
                       mo.hstack([compare_channel_pick, compare_valve], justify="start"),
                       mo.md("One colour per session; its repeats go from light (first) to dark (last). "
                             "Click a session in the legend to hide it."),
                       viz.compare_channel(_tagged, compare_channel_pick.value, compare_valve.value)
                       or mo.md("*No repeats for that channel and valve.*")]
    else:
        _items.append(mo.md("*None of the selected sessions has PID pulses.*"))
    mo.vstack([i for i in _items if i is not None], gap=1)
    return


@app.cell
def _(DOCUMENTS, mo):
    document_pick = mo.ui.dropdown(list(DOCUMENTS), value=next(iter(DOCUMENTS)), label="Document")
    return (document_pick,)


@app.cell
def _(DOCUMENTS, document_pick, mo, result, tabs):
    mo.stop(tabs.value != "Metadata")
    mo.stop(result is None, mo.callout("No session loaded. Pick one in the Sessions tab.", kind="info"))
    _doc = result.documents.get(document_pick.value)
    mo.vstack([
        document_pick,
        mo.md(f"`{DOCUMENTS[document_pick.value]}` · source `{result.source}`"),
        mo.json(_doc) if _doc is not None
        else mo.callout(f"No {DOCUMENTS[document_pick.value]} in this session.", kind="warn"),
    ])
    return


if __name__ == "__main__":
    app.run()
