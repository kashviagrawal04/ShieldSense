"""
Wearable sampling simulator, risk module, safety shield and reserved escalation energy.

Event-driven: each step = one sensor reading. The controller picks the interval
(seconds) until the next reading. Energy, detection delay and missed events are
computed against the 1 Hz ground-truth signal.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from data import generate_episode, SPO2_CRIT, HR_CRIT

# ---------------- energy model (sensing subsystem; assumptions, tune from datasheet) ----
INTERVALS = np.array([1, 2, 5, 10, 20, 30, 60])   # seconds between readings (actions)
E_READ_MJ = 2.0          # energy per reading: sensor wake + LED burst + MCU processing (mJ)
P_SLEEP_MW = 0.03        # sleep power between readings (mW = mJ/s)
BATTERY_J = 0.200 * 3.7 * 3600 * 0.25   # 200 mAh @3.7 V, 25 % budget allotted to sensing -> J

# ---------------- risk module ----------------
HORIZON_S = 15.0
TREND_WIN_S = 20.0


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def risk_score(hr, spo2, d_hr, d_spo2):
    """Risk in [0,1] from the latest reading and its trend (predictive pre-escalation)."""
    if hr > HR_CRIT or spo2 < SPO2_CRIT:
        return 1.0
    spo2_pred = spo2 + min(d_spo2, 0.0) * HORIZON_S
    hr_pred = hr + max(d_hr, 0.0) * HORIZON_S
    r_s = _sig((92.5 - min(spo2, spo2_pred)) / 0.8)
    r_h = _sig((max(hr, hr_pred) - 126.0) / 2.5)
    return float(max(r_s, r_h))


# ---------------- safety shield ----------------
# risk tier lower bounds -> maximum permitted interval (= guaranteed worst-case detection delay)
SHIELD_TIERS = [(0.8, 1), (0.5, 2), (0.2, 5), (0.05, 20), (0.0, 60)]
ESCALATION_RISK = 0.8


RESERVE_ESC_FLOOR = 3    # on reserve: escalate to one reading every 3 s (not 1 s)
RESERVE_TRACK_CAP = 30   # on reserve: once alarm is raised, check every 30 s for event end
CONFIRMED_CAP = 5   # once a critical reading is confirmed (alarm raised), track the event every <=5 s


def shield_cap(risk, base_cap=60):
    """Maximum permitted interval. base_cap bounds the calm-period interval and therefore the
    worst-case detection delay of an *unheralded* event (no warning signs)."""
    if risk >= 1.0:          # current reading is itself critical -> event already detected
        return CONFIRMED_CAP
    for lo, cap in SHIELD_TIERS:
        if risk >= lo:
            return min(cap, base_cap)
    return min(SHIELD_TIERS[-1][1], base_cap)


class WearableEnv(gym.Env):
    """
    Observation: [hr_n, spo2_n, d_hr_n, d_spo2_n, risk, battery_frac, reserve_frac, last_interval_n, shield_cap_n]
    Action: index into INTERVALS.
    """
    metadata = {"render_modes": []}

    def __init__(self, duration_s=7200, use_shield=True, use_reserve=True, reserve_frac=0.10,
                 battery_j=None, seed=None, base_cap=60, low_batt_mode="reserve", episode_source=None, lam=0.01, miss_penalty=50.0, delay_penalty=2.0,
                 fixed_episodes=None):
        super().__init__()
        self.duration_s = duration_s
        self.use_shield = use_shield
        self.use_reserve = use_reserve
        self.reserve_frac = reserve_frac if (use_reserve and low_batt_mode != "none") else 0.0
        self.battery_j = BATTERY_J if battery_j is None else battery_j
        self.base_cap, self.low_batt_mode = base_cap, low_batt_mode
        self.episode_source = episode_source
        self.lam, self.miss_penalty, self.delay_penalty = lam, miss_penalty, delay_penalty
        self.rng = np.random.default_rng(seed)
        self.fixed_episodes = fixed_episodes
        self.action_space = spaces.Discrete(len(INTERVALS))
        self.observation_space = spaces.Box(-5, 5, shape=(10,), dtype=np.float32)

    # ---- helpers ----
    def _read(self, t):
        hr = self.hr[t] + self.rng.normal(0, 1.0)
        spo2 = self.spo2[t] + self.rng.normal(0, 0.3)
        return float(hr), float(spo2)

    def _trend(self):
        """Least-squares slope over the readings in the last TREND_WIN_S seconds (noise-robust)."""
        if len(self.hist) < 2 or self.hist[-1][0] - self.hist[0][0] < 5:
            return 0.0, 0.0
        h = np.array(self.hist)
        tt = h[:, 0] - h[:, 0].mean()
        den = (tt ** 2).sum()
        return float((tt * h[:, 1]).sum() / den), float((tt * h[:, 2]).sum() / den)

    def _obs(self):
        cap = self.cap()
        return np.array([
            (self.last_hr - 80) / 30, (self.last_spo2 - 95) / 5,
            np.clip(self.d_hr, -5, 5), np.clip(self.d_spo2 * 5, -5, 5),
            self.risk, self.normal_j / self.battery_j, self.reserve_j / self.battery_j,
            self.last_int / 60.0, cap / 60.0, min(self.since_crit, 3600) / 3600,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.fixed_episodes is not None:
            ep_seed = self.fixed_episodes[self.ep_idx % len(self.fixed_episodes)] if hasattr(self, "ep_idx") else self.fixed_episodes[0]
            self.ep_idx = getattr(self, "ep_idx", 0) + 1
        else:
            ep_seed = int(self.rng.integers(1e9))
        if self.episode_source is not None:
            self.hr, self.spo2, self.events = self.episode_source(ep_seed, self.duration_s)
        else:
            self.hr, self.spo2, self.events = generate_episode(self.duration_s, seed=ep_seed)
        self.t = 0
        self.reserve_j = self.battery_j * self.reserve_frac
        self.normal_j = self.battery_j - self.reserve_j
        self.dead = False
        self.last_hr, self.last_spo2 = self._read(0)
        self.d_hr = self.d_spo2 = 0.0
        self.hist = [(0, self.last_hr, self.last_spo2)]
        self.since_crit = 10_000
        self.risk = risk_score(self.last_hr, self.last_spo2, 0, 0)
        self.last_int = 1
        self.energy_mj = E_READ_MJ
        self.n_reads = 1
        self.ev_status = {i: None for i in range(len(self.events))}   # None / delay / "missed"
        self.forced = 0
        return self._obs(), {}

    def cap(self):
        c = shield_cap(self.risk, self.base_cap)
        if self.on_reserve():
            # frugal escalation while running on the protected reserve
            if self.risk >= 1.0:
                return RESERVE_TRACK_CAP
            return max(c, RESERVE_ESC_FLOOR)
        return c

    def on_reserve(self):
        return self.low_batt_mode == "reserve" and self.normal_j <= 0 < self.reserve_j

    def apply_shield(self, interval):
        """Post-posed shield: clip the controller's interval to the risk-dependent cap."""
        if not self.use_shield:
            return interval
        cap = self.cap()
        if interval > cap:
            self.forced += 1
            return cap
        return interval

    def step(self, action):
        interval = int(INTERVALS[action])
        interval = self.apply_shield(interval)
        escalation = self.risk >= ESCALATION_RISK  # includes confirmed events

        # low-battery behaviour
        if self.normal_j <= 0:
            if self.reserve_j <= 0:
                self.dead = True
            elif self.low_batt_mode == "saver":
                interval = 60          # conventional battery saver: minimal fixed sensing, no escalation
            elif self.low_batt_mode == "reserve":
                if self.risk < 0.2:
                    interval = 60      # survival mode: calm -> minimal sensing
                else:
                    interval = self.cap()   # protected reserve funds frugal escalation (longest safe interval)

        t_prev, t = self.t, min(self.t + interval, self.duration_s - 1)
        e_mj = E_READ_MJ + P_SLEEP_MW * (t - t_prev)
        reward = 0.0

        if not self.dead:
            if self.normal_j > 0:
                self.normal_j -= e_mj / 1000
            else:
                self.reserve_j -= e_mj / 1000
            self.energy_mj += e_mj
            self.n_reads += 1
            reward -= self.lam * e_mj

            # event bookkeeping
            for i, ev in enumerate(self.events):
                if self.ev_status[i] is not None or ev.start > t:
                    continue
                if ev.start <= t <= ev.end:
                    delay = t - ev.start
                    self.ev_status[i] = delay
                    reward -= self.delay_penalty * max(0, delay - 2)
                elif ev.end < t:
                    self.ev_status[i] = "missed"
                    reward -= self.miss_penalty

            hr, spo2 = self._read(t)
            self.hist.append((t, hr, spo2))
            self.hist = [h for h in self.hist if t - h[0] <= TREND_WIN_S] or [self.hist[-1]]
            self.d_hr, self.d_spo2 = self._trend()
            self.last_hr, self.last_spo2 = hr, spo2
            self.risk = risk_score(hr, spo2, self.d_hr, self.d_spo2)
            self.since_crit = 0 if (hr > HR_CRIT or spo2 < SPO2_CRIT) else self.since_crit + (t - t_prev)
        self.last_int = t - t_prev
        self.t = t

        done = self.t >= self.duration_s - 1 or self.dead
        if done:  # anything not detected by the end counts as missed
            for i, ev in enumerate(self.events):
                if self.ev_status[i] is None:
                    self.ev_status[i] = "missed"
                    reward -= self.miss_penalty
        return self._obs(), float(reward), done, False, {}

    # ---- metrics ----
    def metrics(self):
        delays = [v for v in self.ev_status.values() if v != "missed" and v is not None]
        missed = sum(1 for v in self.ev_status.values() if v == "missed")
        avg_mw = self.energy_mj / max(self.t, 1)
        return dict(
            events=len(self.events), missed=missed,
            mean_delay=float(np.mean(delays)) if delays else np.nan,
            max_delay=float(np.max(delays)) if delays else np.nan,
            avg_power_mw=avg_mw, reads=self.n_reads, forced=self.forced,
            survived_s=self.t,
        )
