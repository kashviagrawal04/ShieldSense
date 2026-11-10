"""
Controllers: fixed-rate baselines, threshold rule (prior-art style), shield-only,
and a tabular Q-learning agent (lookup table -> deployable on an ESP32).
"""
import numpy as np
from env import INTERVALS

IDX = {int(v): i for i, v in enumerate(INTERVALS)}


class Fixed:
    def __init__(self, interval):
        self.a = IDX[interval]
        self.name = f"Fixed {interval}s"

    def act(self, env, obs, train=False):
        return self.a


class Threshold:
    """Prior-art style (cf. US 12,364,400): low rate until a reading is abnormal, then max rate."""
    name = "Threshold rule"

    def act(self, env, obs, train=False):
        abnormal = env.last_spo2 < 93 or env.last_hr > 120
        return IDX[1] if abnormal else IDX[60]


class ShieldOnly:
    """Always take the longest interval the shield permits (no learning)."""
    name = "Shield only (no RL)"

    def act(self, env, obs, train=False):
        return IDX[env.cap()]


def discretize(env):
    r = env.risk
    rt = 0 if r < 0.05 else 1 if r < 0.2 else 2 if r < 0.5 else 3 if r < 0.8 else 4
    s = env.last_spo2
    sb = 0 if s < 92 else 1 if s < 94 else 2 if s < 96 else 3
    h = env.last_hr
    hb = 0 if h < 100 else 1 if h < 115 else 2 if h < 125 else 3
    tr = 2 if (env.d_spo2 < -0.05 or env.d_hr > 0.3) else 0 if (env.d_spo2 > 0.05 or env.d_hr < -0.3) else 1
    bf = env.normal_j / env.battery_j
    bb = 0 if bf > 0.5 else 1 if bf > 0.2 else 2
    sc = env.since_crit
    cb = 0 if sc < 150 else 1 if sc < 450 else 2 if sc < 1200 else 3
    return ((((rt * 4 + sb) * 4 + hb) * 3 + tr) * 3 + bb) * 4 + cb


N_STATES = 5 * 4 * 4 * 3 * 3 * 4


class QAgent:
    def __init__(self, shielded=True, alpha=0.1, gamma=0.999, eps=0.2, seed=0):
        self.Q = np.zeros((N_STATES, len(INTERVALS)))
        self.shielded = shielded
        self.alpha, self.gamma, self.eps = alpha, gamma, eps
        self.rng = np.random.default_rng(seed)
        self.name = "RL + shield" if shielded else "RL (no shield)"

    def allowed(self, env):
        if not self.shielded:
            return np.arange(len(INTERVALS))
        cap = env.cap()
        return np.where(INTERVALS <= cap)[0]

    def act(self, env, obs, train=False):
        s = discretize(env)
        allowed = self.allowed(env)
        if train and self.rng.random() < self.eps:
            return int(self.rng.choice(allowed))
        q = self.Q[s, allowed]
        return int(allowed[np.argmax(q)])

    def train(self, env_fn, episodes=3000, log_every=500):
        for ep in range(episodes):
            env = env_fn()
            env.reset(seed=int(self.rng.integers(1e9)))
            self.eps = max(0.02, 0.3 * (1 - ep / (0.8 * episodes)))
            done = False
            while not done:
                s = discretize(env)
                a = self.act(env, None, train=True)
                _, r, done, _, _ = env.step(a)
                s2 = discretize(env)
                g = self.gamma ** env.last_int   # semi-MDP: discount by real elapsed seconds
                target = r if done else r + g * self.Q[s2, self.allowed(env)].max()
                self.Q[s, a] += self.alpha * (target - self.Q[s, a])
            if log_every and (ep + 1) % log_every == 0:
                m = env.metrics()
                print(f"  ep {ep+1}: missed {m['missed']}/{m['events']}  power {m['avg_power_mw']:.3f} mW", flush=True)
        return self
