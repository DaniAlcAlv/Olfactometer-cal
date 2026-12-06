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

- **Install the extra:** `pip install -e ".[s3]"` (or `uv pip install boto3`).
- **Credentials:** your usual AWS profile is used when one is configured, so
  private buckets work too. With no credentials, access falls back to
  anonymous, which is enough for public buckets such as `aind-open-data`.
- **Cache location:** override with the `OLFCAL_S3_CACHE` environment variable,
  or per call with `download_session(uri, cache_dir=...)`.
- **What is fetched:** `behavior/` plus the top-level metadata JSON, so a
  session carrying video does not pull gigabytes. Use
  `utils.s3_loading.download_session(uri, include=None)` for the whole thing.
