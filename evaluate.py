"""Evaluate all controllers on held-out episodes (seeds never used in training)."""
import numpy as np, pickle, json, sys
from env import WearableEnv, BATTERY_J
from policies import Fixed, Threshold, ShieldOnly

TEST_SEEDS = range(900_000, 900_200)


def run(policy, shield, seeds=None, **kw):
    seeds = TEST_SEEDS if seeds is None else seeds
    rows = []
    kw.setdefault("base_cap", getattr(policy, "base_cap", 60))
    for s in seeds:
        env = WearableEnv(use_shield=shield, **kw)
        env.reset(seed=s)
        done = False
        while not done:
            _, _, done, _, _ = env.step(policy.act(env, None))
        rows.append((env.metrics(), [v for v in env.ev_status.values()]))
    return rows


def summarise(name, rows):
    ms = [r[0] for r in rows]
    status = [v for r in rows for v in r[1]]
    delays = np.array([v for v in status if v != "missed"], float)
    ev, missed = len(status), sum(v == "missed" for v in status)
    pw = float(np.mean([m["avg_power_mw"] for m in ms]))
    return dict(name=name, events=ev, missed=missed, miss_pct=100 * missed / ev,
                mean_delay=float(delays.mean()), p95_delay=float(np.percentile(delays, 95)),
                max_delay=float(delays.max()), power_mw=pw,
                battery_days=BATTERY_J / (pw / 1000) / 86400)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        TEST_SEEDS = range(900_000, 900_000 + int(sys.argv[1]))
    import glob
    ctrls = [(Fixed(1), False), (Fixed(2), False), (Fixed(5), False), (Fixed(10), False), (Fixed(20), False),
             (Fixed(30), False), (Fixed(60), False), (Threshold(), False)]
    for c in (60, 20):
        so = ShieldOnly(); so.base_cap = c; so.name = f"Shield only, cap {c}s"; ctrls.append((so, True))
    for f in sorted(glob.glob("q_*_lam*.pkl")):
        ag = pickle.load(open(f, "rb"))
        ag.name = f"{ag.name}, cap {ag.base_cap}s" if ag.shielded else ag.name
        ctrls.append((ag, ag.shielded))
    out = []
    print(f"{'controller':22s} {'missed':>9s} {'mean d':>7s} {'p95 d':>6s} {'max d':>6s} {'power':>8s} {'battery':>8s}")
    for p, sh in ctrls:
        r = summarise(p.name, run(p, sh))
        out.append(r)
        print(f"{r['name']:22s} {r['missed']:3d}/{r['events']:<4d} {r['mean_delay']:6.1f}s {r['p95_delay']:5.0f}s "
              f"{r['max_delay']:5.0f}s {r['power_mw']:6.3f}mW {r['battery_days']:6.1f}d", flush=True)
    json.dump(out, open("results.json", "w"), indent=1)
