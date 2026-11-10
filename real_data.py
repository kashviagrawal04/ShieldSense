"""
Real-data adapter. Feed any 1 Hz-or-faster recording with heart rate and SpO2.

CSV format (header required):
    time_s,hr,spo2
    0,72,97
    1,73,97
    ...

Sources that can be exported to this format:
  - PhysioNet "Apnea-ECG" records with SpO2 channels (a01r-a04r, b01r, c01r-c03r)
  - PhysioNet "MIMIC-III Waveform Database Matched Subset" numerics (HR, SpO2)
  - Any pulse-oximeter log (e.g. Wellue / Viatom O2Ring CSV export)

Usage:
    from real_data import CSVSource
    src = CSVSource(["rec1.csv", "rec2.csv"])
    env = WearableEnv(episode_source=src, duration_s=7200)
"""
import csv
import numpy as np
from data import _extract_events


def load_csv(path):
    t, hr, spo2 = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                t.append(float(row["time_s"])); hr.append(float(row["hr"])); spo2.append(float(row["spo2"]))
            except (ValueError, KeyError):
                continue          # skip blank / corrupt rows
    t, hr, spo2 = map(np.asarray, (t, hr, spo2))
    ok = (hr > 20) & (hr < 250) & (spo2 > 50) & (spo2 <= 100)      # drop sensor dropouts
    t, hr, spo2 = t[ok], hr[ok], spo2[ok]
    grid = np.arange(int(t[0]), int(t[-1]) + 1)                     # resample to 1 Hz
    return np.interp(grid, t, hr).astype(np.float32), np.interp(grid, t, spo2).astype(np.float32)


class CSVSource:
    """Returns random windows of `duration_s` seconds from a set of recordings."""

    def __init__(self, paths, min_event_s=10):
        """min_event_s: a critical episode counts only if it lasts >= this long
        (clinical scoring convention: desaturation events are >= 10 s)."""
        self.recs = [load_csv(p) for p in paths]
        self.min_event_s = min_event_s

    def __call__(self, seed, duration_s):
        rng = np.random.default_rng(seed)
        long_enough = [r for r in self.recs if len(r[0]) > duration_s]
        if not long_enough:
            raise ValueError("No recording is longer than duration_s")
        hr, spo2 = long_enough[rng.integers(len(long_enough))]
        s = int(rng.integers(0, len(hr) - duration_s))
        hr, spo2 = hr[s:s + duration_s], spo2[s:s + duration_s]
        critical = (spo2 < 90) | (hr > 130)
        events = [e for e in _extract_events(critical, spo2) if e.end - e.start + 1 >= self.min_event_s]
        return hr, spo2, events
