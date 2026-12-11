"""Local HTTP service that simulates a phone running the heart-rate forecaster."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import threading
from urllib.parse import unquote, urlparse
import uuid

import joblib

from edge import AdaptiveTrendForecaster, OnlineEdgeEngine
from garmin import load_garmin_csv
from preprocess import ROOT, workout_features


SESSION_PATH = re.compile(r"^/sessions/([^/]+)/(measurements|finish)$")
MAX_REQUEST_BYTES = 64 * 1024
WEB_ROOT = ROOT / "web"
GARMIN_ROOT = ROOT / "data/garmin"
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/styles.css": "styles.css",
    "/app.js": "app.js",
}


def available_runs():
    return [path.name for path in sorted(GARMIN_ROOT.glob("*.csv"))]


def load_run_payload(filename):
    decoded = unquote(filename)
    if Path(decoded).name != decoded or decoded not in available_runs():
        raise FileNotFoundError("run not found")
    record = load_garmin_csv(GARMIN_ROOT / decoded)
    rows, _ = workout_features(record)
    truth = {
        f"{row['segment_id']}:{row['target_time']:.3f}": row["target_hr"]
        for row in rows
    }
    measurements = []
    for index in range(len(record["timestamp"])):
        measurement = {
            "timestamp": record["timestamp"][index],
            "heart_rate": record["heart_rate"][index],
            "speed": record["speed"][index],
            "altitude": record["altitude"][index],
            "elapsed_seconds": record["elapsed_seconds"][index],
            "distance_m": record.get("distance_m", [0] * len(record["timestamp"]))[index],
            "cadence": record.get("cadence", [0] * len(record["timestamp"]))[index],
        }
        measurements.append(measurement)
    return {
        "workout_id": record["id"],
        "filename": decoded,
        "measurements": measurements,
        "truth": truth,
        "duration_seconds": record["elapsed_seconds"][-1],
        "distance_m": record.get("distance_m", [0])[-1],
    }


class PhoneState:
    """Own active run sessions and the models used by the simulated phone."""

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.sessions = {}
        self.lock = threading.Lock()
        self._random_forest = None

    def _make_model(self, forecaster):
        if forecaster == "adaptive":
            return AdaptiveTrendForecaster()
        if forecaster == "random-forest":
            if self._random_forest is None:
                # Joblib can execute code while loading. Only use the trusted local artifact.
                self._random_forest = joblib.load(self.model_path)["model"]
            return self._random_forest
        raise ValueError("forecaster must be 'adaptive' or 'random-forest'")

    def create_session(self, payload):
        session_id = str(payload.get("session_id") or uuid.uuid4())
        forecaster = str(payload.get("forecaster", "adaptive"))
        ceiling = payload.get("hr_ceiling")
        if ceiling is not None:
            ceiling = float(ceiling)
            if not 30 <= ceiling <= 240:
                raise ValueError("hr_ceiling must be between 30 and 240 BPM")
        with self.lock:
            if session_id in self.sessions:
                raise ValueError("session_id already exists")
            self.sessions[session_id] = {
                "engine": OnlineEdgeEngine(self._make_model(forecaster), hr_ceiling=ceiling),
                "forecaster": forecaster,
                "measurements": 0,
            }
        return {"session_id": session_id, "forecaster": forecaster, "hr_ceiling": ceiling}

    def add_measurement(self, session_id, payload):
        with self.lock:
            session = self.sessions.get(session_id)
            if session is None:
                raise KeyError("session not found")
            forecasts = session["engine"].push(payload)
            session["measurements"] += 1
            count = session["measurements"]
        return {"session_id": session_id, "measurements_received": count, "forecasts": forecasts}

    def finish_session(self, session_id):
        with self.lock:
            session = self.sessions.pop(session_id, None)
            if session is None:
                raise KeyError("session not found")
            forecasts = session["engine"].finish()
        return {
            "session_id": session_id,
            "measurements_received": session["measurements"],
            "forecasts": forecasts,
            "status": "finished",
        }


class PhoneRequestHandler(BaseHTTPRequestHandler):
    """Small JSON API for session creation, measurements, and final flushing."""

    server_version = "AIRunningTwinPhone/1.0"

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send(200, {"status": "ok", "service": "AI Running Twin phone"})
        elif path == "/api/runs":
            self._send(200, {"runs": available_runs()})
        elif path.startswith("/api/runs/"):
            try:
                self._send(200, load_run_payload(path.removeprefix("/api/runs/")))
            except FileNotFoundError as exc:
                self._send(404, {"error": str(exc)})
        elif path in STATIC_FILES:
            self._send_file(WEB_ROOT / STATIC_FILES[path])
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            payload = self._read_json()
            if self.path == "/sessions":
                self._send(201, self.server.phone_state.create_session(payload))
                return
            match = SESSION_PATH.match(self.path)
            if match is None:
                self._send(404, {"error": "not found"})
                return
            session_id, action = match.groups()
            if action == "measurements":
                self._send(200, self.server.phone_state.add_measurement(session_id, payload))
            else:
                self._send(200, self.server.phone_state.finish_session(session_id))
        except KeyError as exc:
            self._send(404, {"error": str(exc)})
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:
            self._send(500, {"error": f"phone service failed: {exc}"})

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("request body is too large")
        if length == 0:
            return {}
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _send(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path):
        if not path.is_file():
            self._send(404, {"error": "GUI asset not found"})
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Keep the presentation readable; startup and client output show activity.
        return


def build_server(host="127.0.0.1", port=8765, model_path=ROOT / "models/random_forest.joblib"):
    server = ThreadingHTTPServer((host, port), PhoneRequestHandler)
    server.phone_state = PhoneState(model_path)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, default=ROOT / "models/random_forest.joblib")
    args = parser.parse_args()
    server = build_server(args.host, args.port, args.model)
    print(f"Phone model service listening on http://{args.host}:{server.server_port}", flush=True)
    print(f"Smartwatch GUI: http://{args.host}:{server.server_port}/", flush=True)
    print("Waiting for watch measurements. Press Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping phone model service.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
