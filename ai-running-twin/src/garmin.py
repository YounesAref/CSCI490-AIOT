"""Validate Garmin CSV exports and adapt them to the FitRec-style pipeline schema."""
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "timestamp_utc",
    "elapsed_seconds",
    "heart_rate_bpm",
    "speed_m_per_s",
    "altitude_m",
    "latitude_degrees",
    "longitude_degrees",
}


def load_garmin_csv(path, workout_id=None, user_id="garmin-user"):
    """Return one Garmin CSV as the record format consumed by preprocessing."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Garmin CSV is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Garmin CSV contains no measurements")

    timestamps = pd.to_datetime(frame.timestamp_utc, utc=True, errors="coerce")
    numeric_columns = sorted(REQUIRED_COLUMNS - {"timestamp_utc"})
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if timestamps.isna().any() or numeric.isna().any().any():
        raise ValueError("Garmin CSV contains an invalid timestamp or required numeric value")
    if not timestamps.is_monotonic_increasing or timestamps.duplicated().any():
        raise ValueError("Garmin timestamps must be unique and increasing")
    if not numeric.elapsed_seconds.is_monotonic_increasing:
        raise ValueError("Garmin elapsed_seconds must be increasing")
    if (numeric.speed_m_per_s < 0).any():
        raise ValueError("Garmin speed cannot be negative")

    unix_seconds = timestamps.astype("int64").to_numpy(dtype=float) / 1_000_000_000
    elapsed_from_time = unix_seconds - unix_seconds[0]
    if not np.allclose(elapsed_from_time, numeric.elapsed_seconds, rtol=0, atol=1.1):
        raise ValueError("Garmin timestamps and elapsed_seconds disagree")

    record = {
        "id": workout_id or path.stem,
        "userId": user_id,
        "sport": "run",
        "timestamp": unix_seconds.tolist(),
        "heart_rate": numeric.heart_rate_bpm.tolist(),
        # FitRec preprocessing and the trained model use km/h.
        "speed": (numeric.speed_m_per_s * 3.6).tolist(),
        "altitude": numeric.altitude_m.tolist(),
        "latitude": numeric.latitude_degrees.tolist(),
        "longitude": numeric.longitude_degrees.tolist(),
        "source": "Garmin CSV",
    }
    # Optional display-only fields used by the smartwatch GUI. They are never model inputs.
    record["elapsed_seconds"] = numeric.elapsed_seconds.tolist()
    if "distance_m" in frame:
        record["distance_m"] = pd.to_numeric(frame.distance_m, errors="coerce").fillna(0).tolist()
    if "cadence_fit" in frame:
        cadence = pd.to_numeric(frame.cadence_fit, errors="coerce").fillna(0)
        if "fractional_cadence_fit" in frame:
            cadence += pd.to_numeric(frame.fractional_cadence_fit, errors="coerce").fillna(0)
        record["cadence"] = cadence.tolist()
    return record


def iter_measurements(record):
    """Yield timestamped measurements in the order an edge device would receive them."""
    fields = ("timestamp", "heart_rate", "speed", "altitude")
    for values in zip(*(record[field] for field in fields)):
        yield dict(zip(fields, values))
