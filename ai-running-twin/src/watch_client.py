"""Replay Garmin measurements as network requests from a watch to a phone."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np
from sklearn.metrics import mean_absolute_error

from garmin import iter_measurements, load_garmin_csv
from preprocess import ROOT, workout_features


def request_json(method, url, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter_ns()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"phone returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach phone service at {url}: {exc.reason}") from exc
    return result, (time.perf_counter_ns() - started) / 1_000_000


def target_truth(record):
    rows, _ = workout_features(record)
    return {(row["segment_id"], row["target_time"]): row["target_hr"] for row in rows}


def print_phone_response(event, round_trip_ms):
    timestamp = datetime.fromtimestamp(event["target_time"], tz=timezone.utc).isoformat().replace("+00:00", "Z")
    actual = "pending" if event["actual_hr"] is None else f"{event['actual_hr']:.1f}"
    print(
        f"{timestamp}  predicted={event['predicted_hr']:.1f} BPM  "
        f"actual={actual} BPM  action={event['action']}  network={round_trip_ms:.1f} ms",
        flush=True,
    )


def replay(path, server_url, speedup=60, forecaster="adaptive", hr_ceiling=None, timeout=5):
    record = load_garmin_csv(path)
    truth = target_truth(record)
    session_payload = {
        "session_id": record["id"],
        "forecaster": forecaster,
        "hr_ceiling": hr_ceiling,
    }
    session, create_ms = request_json("POST", f"{server_url}/sessions", session_payload, timeout)
    session_id = session["session_id"]
    print(f"Watch connected to phone in {create_ms:.1f} ms. Session: {session_id}")
    print("Target timestamp              Prediction and recorded result")

    events = []
    network_latencies = []
    previous_time = None
    for sample in iter_measurements(record):
        if speedup > 0 and previous_time is not None:
            time.sleep(max(0, sample["timestamp"] - previous_time) / speedup)
        response, network_ms = request_json(
            "POST",
            f"{server_url}/sessions/{session_id}/measurements",
            sample,
            timeout,
        )
        network_latencies.append(network_ms)
        for event in response["forecasts"]:
            event["actual_hr"] = truth.get((event["segment_id"], event["target_time"]))
            event["network_round_trip_ms"] = network_ms
            events.append(event)
            print_phone_response(event, network_ms)
        previous_time = sample["timestamp"]

    response, finish_ms = request_json(
        "POST", f"{server_url}/sessions/{session_id}/finish", {}, timeout
    )
    network_latencies.append(finish_ms)
    for event in response["forecasts"]:
        event["actual_hr"] = truth.get((event["segment_id"], event["target_time"]))
        event["network_round_trip_ms"] = finish_ms
        events.append(event)
        print_phone_response(event, finish_ms)

    evaluated = [event for event in events if event["actual_hr"] is not None]
    return events, {
        "server_url": server_url,
        "session_id": session_id,
        "forecaster": forecaster,
        "samples_sent": len(record["timestamp"]),
        "forecasts": len(events),
        "evaluated_forecasts": len(evaluated),
        "mae_bpm": mean_absolute_error(
            [event["actual_hr"] for event in evaluated],
            [event["predicted_hr"] for event in evaluated],
        ) if evaluated else None,
        "network_round_trip_ms_mean": float(np.mean(network_latencies)),
        "network_round_trip_ms_p95": float(np.percentile(network_latencies, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--speedup", type=float, default=60)
    parser.add_argument("--forecaster", choices=("adaptive", "random-forest"), default="adaptive")
    parser.add_argument("--hr-ceiling", type=float)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results/network_predictions.jsonl")
    parser.add_argument("--summary", type=Path, default=ROOT / "results/network_summary.json")
    args = parser.parse_args()
    if args.speedup < 0:
        parser.error("speedup cannot be negative")

    events, summary = replay(
        args.csv,
        args.server.rstrip("/"),
        speedup=args.speedup,
        forecaster=args.forecaster,
        hr_ceiling=args.hr_ceiling,
        timeout=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(event) + "\n" for event in events))
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nNetwork run summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
