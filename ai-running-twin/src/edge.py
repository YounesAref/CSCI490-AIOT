"""Incremental, causal heart-rate inference for a simulated edge device."""
from collections import Counter, deque
import math
from time import perf_counter_ns

import numpy as np
import pandas as pd

from preprocess import FEATURES


class AdaptiveTrendForecaster:
    """Edge-friendly forecast that damps noisy trends and preserves stable HR."""

    def __init__(self, trend_threshold=0.15, trend_gain=0.5):
        self.trend_threshold = trend_threshold
        self.trend_gain = trend_gain

    def predict(self, frame):
        latest = frame["hr_latest"].to_numpy(dtype=float)
        trend = frame["hr_trend"].to_numpy(dtype=float)
        adjustment = np.where(
            np.abs(trend) >= self.trend_threshold,
            self.trend_gain * trend * 30,
            0.0,
        )
        return np.clip(latest + adjustment, 30, 240)


def pacing_recommendation(predicted_hr, latest_hr, hr_trend, hr_ceiling=None):
    """Convert a forecast into transparent, non-clinical pacing feedback."""
    change = predicted_hr - latest_hr
    if hr_ceiling is not None and predicted_hr >= hr_ceiling:
        return {
            "action": "ease",
            "message": "Ease the pace and reassess at the next forecast.",
            "reason": f"Forecast is at or above the configured {hr_ceiling:.0f} BPM ceiling.",
        }
    if change >= 8 or hr_trend >= 0.15:
        return {
            "action": "ease",
            "message": "Ease the pace slightly and reassess at the next forecast.",
            "reason": "Heart rate is rising quickly over the short forecast window.",
        }
    if change <= -6 and hr_trend <= -0.10:
        return {
            "action": "optional-increase",
            "message": "If the effort feels comfortable, a small pace increase is optional.",
            "reason": "Heart rate is trending down in the short forecast window.",
        }
    return {
        "action": "hold",
        "message": "Hold the current effort and reassess at the next forecast.",
        "reason": "The short-term heart-rate forecast is stable.",
    }


class OnlineEdgeEngine:
    """Aggregate incoming samples into causal bins and run local model inference."""

    def __init__(self, model, hr_ceiling=None, bin_seconds=10, max_gap=30):
        self.model = model
        self.hr_ceiling = hr_ceiling
        self.bin_seconds = bin_seconds
        self.max_gap = max_gap
        self.origin = None
        self.last_timestamp = None
        self.segment_id = 0
        self.segment_first_bin = None
        self.current_bin = None
        self.current_samples = []
        self.bins = deque(maxlen=4)
        self.last_values = None
        self.previous_was_filled = False
        self.samples_received = 0

    def push(self, sample):
        """Consume one sample and return zero or more newly available forecasts."""
        sample = {name: float(sample[name]) for name in ("timestamp", "heart_rate", "speed", "altitude")}
        if not np.isfinite(list(sample.values())).all():
            raise ValueError("Streaming measurements must be finite")
        if self.origin is None:
            self.origin = sample["timestamp"]
        if self.last_timestamp is not None and sample["timestamp"] <= self.last_timestamp:
            raise ValueError("Streaming timestamps must be strictly increasing")

        events = []
        if self.last_timestamp is not None and sample["timestamp"] - self.last_timestamp > self.max_gap:
            events.extend(self._finalize_current())
            self._reset_segment()

        bin_index = int(math.ceil((sample["timestamp"] - self.origin) / self.bin_seconds))
        if self.current_bin is None:
            self.current_bin = bin_index
            self.segment_first_bin = bin_index
        elif bin_index > self.current_bin:
            events.extend(self._finalize_current())
            for empty_index in range(self.current_bin + 1, bin_index):
                events.extend(self._commit_bin(empty_index, None))
            self.current_bin = bin_index
        elif bin_index < self.current_bin:
            raise ValueError("Streaming samples moved to an earlier aggregation bin")

        self.current_samples.append(sample)
        self.last_timestamp = sample["timestamp"]
        self.samples_received += 1
        return events

    def finish(self):
        """Flush the final partial stream bin."""
        return self._finalize_current()

    def _reset_segment(self):
        self.segment_id += 1
        self.current_bin = None
        self.current_samples = []
        self.bins.clear()
        self.last_values = None
        self.previous_was_filled = False

    def _finalize_current(self):
        if self.current_bin is None or not self.current_samples:
            return []
        values = {
            name: float(np.mean([sample[name] for sample in self.current_samples]))
            for name in ("heart_rate", "speed", "altitude")
        }
        self.current_samples = []
        return self._commit_bin(self.current_bin, values)

    def _commit_bin(self, bin_index, values):
        if values is None:
            if self.last_values is None or self.previous_was_filled:
                self.bins.append({"index": bin_index, "values": None})
                self.previous_was_filled = True
            else:
                values = dict(self.last_values)
                self.bins.append({"index": bin_index, "values": values})
                self.previous_was_filled = True
        else:
            self.bins.append({"index": bin_index, "values": values})
            self.last_values = dict(values)
            self.previous_was_filled = False

        if self.segment_first_bin is None or bin_index < self.segment_first_bin + 3:
            return []
        recent = list(self.bins)[-3:]
        if len(recent) < 3 or [item["index"] for item in recent] != list(range(bin_index - 2, bin_index + 1)):
            return []
        if any(item["values"] is None for item in recent):
            return []

        observed = [item["values"] for item in recent]
        heart_rates = [item["heart_rate"] for item in observed]
        endpoint = self.origin + bin_index * self.bin_seconds
        features = {
            "hr_latest": heart_rates[-1],
            "hr_mean": float(np.mean(heart_rates)),
            "hr_trend": float((heart_rates[-1] - heart_rates[0]) / 20),
            "speed_mean": float(np.mean([item["speed"] for item in observed])),
            "elevation_change": observed[-1]["altitude"] - observed[0]["altitude"],
            "elapsed_seconds": endpoint - self.origin,
        }
        feature_frame = pd.DataFrame([[features[name] for name in FEATURES]], columns=FEATURES)
        started = perf_counter_ns()
        prediction = float(self.model.predict(feature_frame)[0])
        latency_ms = (perf_counter_ns() - started) / 1_000_000
        guidance = pacing_recommendation(
            prediction, features["hr_latest"], features["hr_trend"], self.hr_ceiling
        )
        return [{
            "segment_id": self.segment_id,
            "observation_start": endpoint - 30,
            "observation_end": endpoint,
            "target_time": endpoint + 30,
            **features,
            "predicted_hr": prediction,
            "inference_latency_ms": latency_ms,
            **guidance,
        }]


def recommendation_counts(events):
    return dict(Counter(event["action"] for event in events))
