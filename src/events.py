"""obkit phase events (obkit-events.jsonl) -> one row per phase.

obkit writes a start and an end record per phase and leaves pairing to the
reader: pair them by (pid, event), innermost first. Events carry timing only;
a phase that raised has `error: true` on its end record.

The pipelines time each clustering call of a resolution search as a
`<phase>_run` phase nested in `<phase>` (e.g. `leiden_run` in `leiden`);
fold_runs() turns those into `num_runs` and `per_run_seconds` on `<phase>`."""

import json
import statistics
from datetime import datetime


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def phases(path):
    open_ = {}
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["pid"], rec["event"])
            if rec["phase"] == "start":
                open_.setdefault(key, []).append(rec)
                continue
            starts = open_.get(key)
            if not starts:
                continue  # an end without a start: skip
            start = starts.pop()
            row = {
                "phase": rec["event"],
                "start": start["ts"],
                "end": rec["ts"],
                "seconds": (_ts(rec["ts"]) - _ts(start["ts"])).total_seconds(),
                "host": rec.get("host"),
                "error": bool((rec.get("attrs") or {}).get("error", False)),
            }
            rows.append(row)
    # phases that never ended (the run failed inside them)
    for (pid, event), starts in open_.items():
        for start in starts:
            rows.append({"phase": event, "start": start["ts"], "end": None,
                         "seconds": None, "host": start.get("host"), "error": True})
    return rows


def fold_runs(rows, suffix="_run"):
    """Drop the `<phase>_run` rows and give each `<phase>` row their count
    (`num_runs`) and the mean (`per_run_seconds`), sample sd (`per_run_sd`,
    None below two runs) and median (`per_run_median`) of their durations;
    None where no run ended."""
    runs = {}
    for r in rows:
        if r["phase"].endswith(suffix):
            runs.setdefault(r["phase"].removesuffix(suffix), []).append(r["seconds"])
    out = []
    for r in rows:
        if r["phase"].endswith(suffix):
            continue
        secs = runs.get(r["phase"])
        ended = [x for x in secs or [] if x is not None]
        r["num_runs"] = len(secs) if secs else None
        r["per_run_seconds"] = statistics.mean(ended) if ended else None
        r["per_run_sd"] = statistics.stdev(ended) if len(ended) > 1 else None
        r["per_run_median"] = statistics.median(ended) if ended else None
        out.append(r)
    return out
