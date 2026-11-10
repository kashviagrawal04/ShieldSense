# ShieldSense
### Shielded Reinforcement-Learning Sampling Controller for Battery-Powered Health Wearables with Guaranteed Critical-Event Detection and Reserved Escalation Energy

A wearable that measures heart rate (HR) and blood-oxygen (SpO₂) less often when the
wearer is stable, measures fast the moment risk rises, and **never misses a critical
event** — with a hard upper bound on how late an event can be detected.

---

## 1. Problem

Wearables either sample at a **fixed high rate** (accurate, but the battery dies in days)
or at a **fixed low rate / simple threshold rule** (long battery, but short dangerous
events such as an apnea desaturation, SpO₂ < 90 %, are missed).

## 2. What the system does

```
 sensor reading ──► risk module ──► RL controller ──► SAFETY SHIELD ──► sensor rate
   (HR, SpO₂)       (level+trend)    (picks next        (clips interval       (next reading
                         ▲            interval)          to risk-based cap)     after N s)
                         │                                      ▲
                         └──────── battery manager: protected escalation reserve ┘
```

| Component | What it does |
|---|---|
| **Risk module** | Risk score 0–1 from the latest reading *and* its 20-s trend; looks 15 s ahead (predictive pre-escalation). |
| **RL controller** | Tabular Q-learning agent (a 2,880 × 7 lookup table — small enough for a microcontroller). Chooses the next sampling interval from {1, 2, 5, 10, 20, 30, 60} s. Learns that critical events cluster, so it stays alert after an event and relaxes after long calm periods. |
| **Safety shield** | Overrides the RL agent. Each risk tier has a maximum allowed interval (risk ≥ 0.8 → 1 s, ≥ 0.5 → 2 s, ≥ 0.2 → 5 s, calm → *base cap*). The base cap (10 s) is a **hard bound on worst-case detection delay**, even for events with no warning signs. Once an event is confirmed, it is tracked every ≤ 5 s. |
| **Protected escalation reserve** | 30 % of the battery is locked. When the main budget runs out the device enters survival mode (one reading/min) but the reserve still funds *frugal* escalation (every 3 s on risk, every 30 s while tracking a confirmed event). |

## 3. Results (simulation, held-out test sessions never seen in training)

100 two-hour sessions, **685 critical events** (apnea desaturations, tachycardia;
25 % are "sudden" with < 10 s warning, plus harmless exercise spikes as false-alarm traps).

| Controller | Missed | Mean delay | Worst delay | Power | Battery* |
|---|---|---|---|---|---|
| Fixed 1 s | 0 | 0.0 s | 0 s | 2.030 mW | 3.8 d |
| Fixed 2 s | 0 | 0.5 s | 1 s | 1.030 mW | 7.5 d |
| Fixed 5 s | 0 | 1.9 s | 4 s | 0.430 mW | 17.9 d |
| Fixed 10 s | 0 | 4.5 s | 9 s | 0.230 mW | 33.5 d |
| Fixed 20 s | 2 | 9.3 s | 19 s | 0.130 mW | 59.2 d |
| Fixed 60 s | 177 | 22.2 s | 59 s | 0.064 mW | 121.2 d |
| Threshold rule (prior-art style) | 94 | 15.3 s | 56 s | 0.141 mW | 54.8 d |
| Shield only, no RL (cap 60 s) | 65 | 11.8 s | 58 s | 0.092 mW | 84.2 d |
| RL, no shield | 5 | 2.5 s | 37 s | 0.280 mW | 27.5 d |
| **Proposed: RL + shield (cap 10 s)** | **0** | **0.4 s** | **6 s** | **0.337 mW** | **22.9 d** |

\*Projected life of a 200 mAh / 3.7 V battery with 25 % of it allotted to sensing.
Re-verified on 200 sessions (1,368 events): 0 missed, 0.41 s mean, 6 s worst, 22.8 d.

**Headline findings**
- Same detection speed as fixed 2 s sampling with **~3× the battery life** (22.9 vs 7.5 days).
- **~4.6× faster** average detection than fixed 5 s on **22 % less power**.
- **0 missed vs 94** for the threshold rule used in existing patents.
- The shield is essential: the same RL agent without it missed 5 events and had a 37 s worst case.
- Worst-case delay stayed within the guaranteed bound (6 s ≤ 10 s cap).

**Low-battery test** (same total energy, main budget runs out mid-session):

| Low-battery handling | Events detected after battery low | Runtime |
|---|---|---|
| None | 0 % | 50 / 120 min |
| Conventional battery saver (fixed 1/min) | 73 % | 120 / 120 min |
| **Protected escalation reserve (ours)** | **88 %** | **120 / 120 min** |

Figures: `figures/fig1_tradeoff.png`, `fig2_missed.png`, `fig3_example.png`, `fig4_low_battery.png`.

## 4. What is new vs prior art

| Already exists | Source |
|---|---|
| Adaptive sampling to save battery | US 10,656,695 |
| Faster sampling when health risk rises | US 10,758,150; US 12,059,238 |
| Threshold jump to a high rate | US 12,364,400 |
| Sampling based on physiological state + power | US 11,653,845 |
| RL choosing a sampling rate | DRDS (Alexandria Eng. J.), GEM-RL (DATE 2023) |
| Generic safety shields for RL | Alshiekh et al., AAAI 2018 |

**New in this work (candidate claims):**
1. A risk-tiered safety shield wrapped around an RL sampling controller that guarantees a maximum detection delay per risk tier, including a hard bound for unheralded events.
2. A protected escalation energy reserve that only risk-triggered sampling may spend, with frugal escalation and tracking rates while on the reserve.
3. Predictive pre-escalation from a noise-robust windowed trend (dependent claim).
4. Event-recurrence awareness (time since last critical reading) in the controller state (dependent claim).

## 5. Limitations (state these honestly)

- **Synthetic data.** Signals come from a physiological generator (`data.py`). PhysioNet
  was not reachable from the build environment. Re-run on real recordings with
  `real_data.py` before publishing or filing.
- **Energy model is datasheet-based**, not measured: 2 mJ per reading, 0.03 mW sleep (`env.py`).
- **Trade-off context:** fixed 10 s sampling also missed nothing and uses less power, but is
  ~11× slower to detect on average. The contribution is fast (≈ 0.4 s mean) detection with a
  guaranteed bound at low power, not the lowest possible power.
- At higher energy weights the simple tabular agent falls below the fixed-rate curve, so only
  the λ = 0.01 operating point is reported. A deep-RL agent (PPO/DQN) is future work.

## 6. How to run

```bash
pip install -r requirements.txt
python run_all.py          # train -> evaluate -> low-battery test -> figures (~15-20 min)
```
Or step by step:
```bash
python train.py 4000 0.01 shield 10     # episodes, energy weight λ, shield|noshield, base cap (s)
python evaluate.py 100                  # 100 held-out test sessions -> results.json
python reserve_test.py                  # low-battery experiment -> reserve_results.json
python make_figures.py                  # -> figures/
```

### Using real data
Export recordings as CSV with columns `time_s,hr,spo2` (any rate ≥ 1 Hz), then:
```python
from real_data import CSVSource
from env import WearableEnv
env = WearableEnv(episode_source=CSVSource(["rec1.csv", "rec2.csv"]), base_cap=10)
```
Suitable sources: PhysioNet Apnea-ECG (records with SpO₂), MIMIC-III Waveform Matched Subset
numerics, or pulse-oximeter logs (e.g. O2Ring CSV export).

## 7. Files

| File | Purpose |
|---|---|
| `data.py` | Synthetic HR/SpO₂ generator with labelled, clustered critical events |
| `env.py` | Simulator: energy model, risk module, safety shield, escalation reserve (Gymnasium env) |
| `policies.py` | Fixed-rate, threshold rule, shield-only, tabular Q-learning agent |
| `train.py` | Train an agent |
| `evaluate.py` | Compare all controllers on held-out sessions |
| `reserve_test.py` | Low-battery experiment |
| `make_figures.py` | Result figures |
| `real_data.py` | CSV loader for real recordings |
| `run_all.py` | Reproduce everything |
| `q_*.pkl` | Trained agents |

> Keep this repository **private** until the provisional patent application is filed —
> public disclosure can destroy novelty.
