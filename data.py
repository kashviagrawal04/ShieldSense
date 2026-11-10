"""
Synthetic physiological signal generator with labelled critical events.

Produces 1 Hz ground-truth heart rate (HR, bpm) and SpO2 (%) traces with:
  - SpO2 desaturation events (apnea-like): gradual precursor decline, then SpO2 < 90 %
  - Tachycardia events: HR ramps up and stays > 130 bpm
  - Benign exercise bumps: HR rises to 105-125 bpm (below threshold) -> false-alarm traps
  - "Sudden" events with very short precursors, to stress-test the policy

Critical event definition (ground truth):  SpO2 < 90  OR  HR > 130.

Swap this module for a real-data loader (PhysioNet apnea-ECG / MIMIC / PPG-DaLiA)
that returns the same (hr, spo2, events) structure.
"""
from dataclasses import dataclass
import numpy as np

SPO2_CRIT = 90.0
HR_CRIT = 130.0


@dataclass
class Event:
    kind: str      # "desat" or "tachy"
    start: int     # first second the signal is critical
    end: int       # last second (inclusive) the signal is critical


def _smooth_noise(rng, n, scale, alpha=0.98):
    x = np.zeros(n)
    e = rng.normal(0, scale, n)
    for i in range(1, n):
        x[i] = alpha * x[i - 1] + e[i]
    return x


def generate_episode(duration_s=14400, seed=None, n_desat=(1, 4), n_tachy=(0, 2),
                     n_benign=(3, 6), sudden_frac=0.25):
    rng = np.random.default_rng(seed)
    t = np.arange(duration_s)

    hr = 72 + rng.uniform(-6, 6) + 4 * np.sin(2 * np.pi * t / 5400) + _smooth_noise(rng, duration_s, 0.3)
    spo2 = 97 + rng.uniform(-1, 1) + _smooth_noise(rng, duration_s, 0.05)

    occupied = np.zeros(duration_s, bool)

    def place(length):
        for _ in range(200):
            s = int(rng.integers(300, duration_s - length - 300))
            if not occupied[s - 120:s + length + 120].any():
                occupied[s:s + length] = True
                return s
        return None

    # ---- critical events, placed in clusters (apneas / arrhythmia bursts recur) ----
    def build(kind, s, sudden):
        if kind == "desat":
            pre = int(rng.integers(4, 10)) if sudden else int(rng.integers(30, 90))
            crit, rec = int(rng.integers(10, 60)), int(rng.integers(15, 30))
        else:
            pre = int(rng.integers(4, 10)) if sudden else int(rng.integers(30, 80))
            crit, rec = int(rng.integers(20, 120)), int(rng.integers(30, 60))
        return pre, crit, rec

    plans, cursor = [], 600
    n_clusters = int(rng.integers(1, 3, endpoint=True))
    centers = sorted(rng.choice(np.arange(600, duration_s - 2400), n_clusters, replace=False))
    for c in centers:
        cursor = max(cursor, int(c))
        for _ in range(int(rng.integers(2, 5, endpoint=True))):
            kind = "desat" if rng.random() < 0.75 else "tachy"
            plans.append((kind, cursor, rng.random() < sudden_frac))
            cursor += int(rng.integers(200, 420))
        cursor += 600
    if rng.random() < 0.4:   # occasional isolated event
        plans.append(("desat" if rng.random() < 0.6 else "tachy",
                      int(rng.integers(600, duration_s - 400)), rng.random() < sudden_frac))

    for kind, s, sudden in plans:
        pre, crit, rec = build(kind, s, sudden)
        L = pre + crit + rec
        if s + L >= duration_s - 5 or occupied[max(0, s - 30):s + L + 30].any():
            continue
        occupied[s:s + L] = True
        if kind == "desat":
            base, low = spo2[s], rng.uniform(80, 88)
            prof = np.concatenate([
                np.linspace(base, 89.0, pre, endpoint=False),
                low + (89.0 - low) * (1 - np.sin(np.linspace(0, np.pi, crit))),
                np.linspace(89.5, base, rec)])
            spo2[s:s + L] = prof + rng.normal(0, 0.15, L)
            hr[s:s + L] += np.linspace(0, 8, L)
        else:
            base, peak = hr[s], rng.uniform(136, 155)
            prof = np.concatenate([
                np.linspace(base, 131.0, pre, endpoint=False),
                131 + (peak - 131) * np.sin(np.linspace(0, np.pi, crit)) ** 0.5,
                np.linspace(129.5, base, rec)])
            hr[s:s + L] = prof + rng.normal(0, 0.8, L)

    # benign exercise bumps (HR up, stays below threshold)
    for _ in range(rng.integers(*n_benign, endpoint=True)):
        L = int(rng.integers(120, 400))
        s = place(L)
        if s is None:
            continue
        peak = rng.uniform(100, 120)
        env = np.sin(np.linspace(0, np.pi, L)) ** 0.7
        hr[s:s + L] += (peak - hr[s:s + L].mean()) * env

    spo2 = np.clip(spo2, 70, 100)
    critical = (spo2 < SPO2_CRIT) | (hr > HR_CRIT)
    events = _extract_events(critical, spo2)
    return hr.astype(np.float32), spo2.astype(np.float32), events


def _extract_events(mask, spo2, merge_gap=5):
    events, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and (mask[j + 1] or mask[j + 1:j + 1 + merge_gap].any()):
                j += 1
            kind = "desat" if (spo2[i:j + 1] < SPO2_CRIT).any() else "tachy"
            events.append(Event(kind, i, j))
            i = j + 1
        else:
            i += 1
    return events
