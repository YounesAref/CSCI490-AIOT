"""Replay Garmin CSV rows as a sensor stream through local edge inference."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error

from edge import AdaptiveTrendForecaster, OnlineEdgeEngine, recommendation_counts
from garmin import iter_measurements, load_garmin_csv
from preprocess import ROOT, workout_features


def estimate_model_array_bytes(model):
    """Estimate Random Forest memory from its numeric tree arrays."""
    array_names = (
        "children_left", "children_right", "feature", "threshold", "impurity",
        "n_node_samples", "weighted_n_node_samples", "value", "missing_go_to_left",
    )
    return sum(
        getattr(estimator.tree_, name).nbytes
        for estimator in getattr(model, "estimators_", [])
        for name in array_names
        if hasattr(estimator.tree_, name)
    )


def simulate(record, model, speedup=0, hr_ceiling=None, on_forecast=None):
    """Replay one record; speedup=0 uses event time without wall-clock delays."""
    engine = OnlineEdgeEngine(model, hr_ceiling=hr_ceiling)
    events = []
    truth_rows, _ = workout_features(record)
    truth = {(row["segment_id"], row["target_time"]): row["target_hr"] for row in truth_rows}

    def collect(new_events):
        for event in new_events:
            event["actual_hr"] = truth.get((event["segment_id"], event["target_time"]))
            events.append(event)
            if on_forecast is not None:
                on_forecast(event)

    previous_time = None
    for sample in iter_measurements(record):
        if speedup > 0 and previous_time is not None:
            time.sleep(max(0, sample["timestamp"] - previous_time) / speedup)
        collect(engine.push(sample))
        previous_time = sample["timestamp"]
    collect(engine.finish())
    return events


def print_forecast(event):
    """Print a compact comparison row for a prerecorded-run demonstration."""
    timestamp = datetime.fromtimestamp(event["target_time"], tz=timezone.utc).isoformat().replace("+00:00", "Z")
    actual = "pending" if event["actual_hr"] is None else f"{event['actual_hr']:.1f}"
    print(
        f"{timestamp}  predicted={event['predicted_hr']:.1f} BPM  "
        f"actual={actual} BPM  action={event['action']}",
        flush=True,
    )


def summarize(record, events, source_path):
    latencies = np.array([event["inference_latency_ms"] for event in events], dtype=float)
    evaluated = [event for event in events if event["actual_hr"] is not None]
    return {
        "source": str(source_path),
        "workout_id": record["id"],
        "samples": len(record["timestamp"]),
        "logical_duration_seconds": record["timestamp"][-1] - record["timestamp"][0],
        "forecasts": len(events),
        "evaluated_forecasts": len(evaluated),
        "mae_bpm": mean_absolute_error(
            [event["actual_hr"] for event in evaluated],
            [event["predicted_hr"] for event in evaluated],
        ) if evaluated else None,
        "latency_ms_mean": float(latencies.mean()) if len(latencies) else None,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if len(latencies) else None,
        "recommendations": recommendation_counts(events),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="One or more Garmin CSV exports")
    parser.add_argument("--model", type=Path, default=ROOT / "models/random_forest.joblib")
    parser.add_argument(
        "--forecaster",
        choices=("adaptive", "random-forest"),
        default="adaptive",
        help="Forecast algorithm; adaptive is the Garmin-validated default",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/edge_predictions.jsonl")
    parser.add_argument("--summary", type=Path, default=ROOT / "results/edge_summary.json")
    parser.add_argument("--speedup", type=float, default=0, help="Replay speed; 0 runs without sleeping")
    parser.add_argument("--hr-ceiling", type=float, help="Optional runner-configured BPM ceiling")
    parser.add_argument("--live", action="store_true", help="Print each forecast and recorded future heart rate")
    args = parser.parse_args()
    if args.speedup < 0:
        parser.error("speedup cannot be negative")
    if args.hr_ceiling is not None and not 30 <= args.hr_ceiling <= 240:
        parser.error("hr-ceiling must be between 30 and 240 BPM")

    if args.forecaster == "random-forest":
        # Joblib files can execute code while loading; only load this locally generated model.
        model = joblib.load(args.model)["model"]
        model_path = str(args.model)
        model_size = args.model.stat().st_size
    else:
        model = AdaptiveTrendForecaster()
        model_path = None
        model_size = 0
    all_events = []
    summaries = []
    for path in args.csv:
        record = load_garmin_csv(path)
        if args.live:
            print(f"\nReplaying {record['id']}")
            print("Target timestamp              Predicted             Actual               Guidance")
        events = simulate(
            record,
            model,
            speedup=args.speedup,
            hr_ceiling=args.hr_ceiling,
            on_forecast=print_forecast if args.live else None,
        )
        for event in events:
            event["workout_id"] = record["id"]
            event["source"] = str(path)
        all_events.extend(events)
        summaries.append(summarize(record, events, path))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(event) + "\n" for event in all_events))
    report = {
        "forecaster": args.forecaster,
        "model_path": model_path,
        "model_size_bytes": model_size,
        "estimated_model_tree_memory_bytes": estimate_model_array_bytes(model),
        "speedup": args.speedup,
        "hr_ceiling": args.hr_ceiling,
        "runs": summaries,
    }
    args.summary.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
