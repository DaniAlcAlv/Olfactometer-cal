## Odor Pulse Detection & Analysis — Summary

This notebook processes analog odor-delivery data recorded from a HARP olfactometer. The pipeline includes:

### 1. Pulse Detection
The analog signal is resampled, smoothed, and differentiated. Peaks in the derivative mark **pulse starts** (local maxima) and **pulse ends** (local minima).  

![Signal example](img/signal.png) 
![Signal derivative](img/deriv.png)  

### 2. Pulse Extraction & Metrics
For each detected pulse, the code refines the true start/end using quantiles and separates the signal into **pre-pulse**, **plateau**, and **post-pulse** regions. It computes:
- baseline and plateau statistics  
- linear regression slopes  
- Pulse “squareness” -> Area under the curve (AUC) based
- Delay from the trigger origin (odor channel vs. end-valve)

![Sq_graph](img/squareness/graph.PNG)
![Sq_formula](img/squareness/formula.PNG)

### 3. Grouping & Export
Pulses are grouped by **channel** and **end-valve origin** (boolean that is true if the pulse has been triggered by the endvalve or False if it has been trggered by a change in the odor channel). Aggregated metrics (mean, std_dev, percentile errors) are computed for each group. Results can be exported to CSV.

![Group example](img/groups.png) 

---

### Loading a session from S3

Every loader in `utils.data_loading` accepts either a local folder or an
`s3://bucket/session` URI as its `base_path`:

```python
from utils.data_loading import load_olf_and_alog

base_path = "s3://aind-open-data/calibration_2026-12-04_01-25-38/"
registers = load_olf_and_alog(base_path)
```

The session is downloaded once into `data/.s3_cache/<bucket>/<session>/`
(gitignored) and reused afterwards, so later calls hit local files. Points to
note:

- **Install:** boto3 is a regular dependency, so `uv sync` is enough.
- **Credentials:** your usual AWS profile is used when one is configured, so
  private buckets work too. With no credentials, access falls back to
  anonymous, which is enough for public buckets such as `aind-open-data`.
- **Without boto3:** public buckets are read over plain HTTPS instead (this is
  what a browser build of the viewer would use). Force it with
  `OLFCAL_S3_BACKEND=https`.
- **Cache location:** override with the `OLFCAL_S3_CACHE` environment variable,
  or per call with `download_session(uri, cache_dir=...)`.
- **What is fetched:** each loader downloads only the files it reads (e.g.
  `load_sw_register` one event file, `load_olf_registers` the olfactometer
  folders), 8 files at a time. `download_session(uri)` gets `behavior/` plus the
  top-level metadata JSON; `download_session(uri, include=None)` gets everything.

#### Cache size

The cache is capped at **200 MB**. When a download pushes it over, the sessions
used longest ago are deleted first: raw files before saved analyses (below),
which are small and let the viewer reopen a session without its raw files.
Anything deleted is downloaded again when it is needed. The notebook outputs
written into a session folder (`summary.csv`, `pulses.png`) are never deleted.

```python
from utils import s3_loading
s3_loading.cache_info()                    # one row per session / saved analysis, with MB
s3_loading.clear_cache()                   # empty it (raw=, results=, docdb= to choose)
s3_loading.trim_cache()                    # list cached files no code here reads...
s3_loading.trim_cache(dry_run=False)       # ...and delete them
```

Change the cap with `OLFCAL_S3_CACHE_MAX_MB` (`0` = no cap).

### Session viewer

`src/viewer.py` is an interactive app (marimo + plotly) on the same code as the
notebooks: `utils.pipeline.analyze_session` runs the full analysis of one session
(PID pulses and metrics, odor-order check, QC checks, metadata) and `utils.viz`
draws the figures.

```bash
uv sync --group viewer                 # marimo and plotly
uv run marimo run src/viewer.py        # open the app in the browser
uv run marimo edit src/viewer.py       # or edit it as a notebook
```

Tabs:
- **Sessions:** pick sessions from DocDB (type, rigs, how many), or add an `s3://`
  URI or a local folder.
- **Summary:** rig, task parameters, odorants, QC checks, per-pulse metrics.
- **Overview:** the whole session, with PID and valve bands, measured and target
  flow, and valve openings with the software orders.
- **Channels:** repeats of one channel lined up on pulse start, end valve and odor valve side by side.
- **Order check:** the `odor_check` verdict, problem blocks and a zoom on each one.
- **Compare:** several sessions, with a QC table, a metric per channel across sessions,
  and overlaid traces.
- **Metadata:** the session, rig, task-logic and acquisition JSON files.

A viewer session downloads only what it reads (`s3_loading.VIEW_INCLUDE`): about 3 MB
for a calibration and about 6 MB for a VR session, which has no PID.

Load times:
- **Session list:** DocDB takes about 7 s to answer, so the viewer fetches every
  calibration and the newest 2000 VR sessions in one go, keeps the list for
  10 minutes (also across restarts), and filters it in the app. **Refresh list**
  asks again. Older VR sessions can be added by URI.
- **Saved analyses:** the viewer uses `utils.pipeline.load_or_analyze`, which saves
  each S3 session's analysis (about 0.2–0.3 MB) in `data/.s3_cache/_results/`.
  Reopening a session reads it back in under 0.1 s. A saved analysis is used only
  if the analysis code is unchanged since it was made; otherwise the session is
  analysed again.
- **New sessions:** about 1–2 s each (download plus analysis). The S3 client and
  scipy load in the background when the app starts, and sessions picked for
  Compare download in parallel.
