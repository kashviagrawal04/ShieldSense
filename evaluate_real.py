"""Evaluate all controllers on real recordings converted by convert_datasets.py.

    python evaluate_real.py datasets_csv [windows_per_record]
Each record is cut into random 2-hour windows; agents trained on synthetic data are applied unchanged.
"""
import sys, glob, os, json, pickle
import numpy as np
from real_data import CSVSource
from evaluate import run, summarise
from policies import Fixed, Threshold, ShieldOnly

src_dir = sys.argv[1] if len(sys.argv) > 1 else "datasets_csv"
n_win = int(sys.argv[2]) if len(sys.argv) > 2 else 20
paths = sorted(p for p in glob.glob(os.path.join(src_dir, "*.csv")) if not p.endswith("_events.csv"))
ctrls = [(Fixed(1), False), (Fixed(2), False), (Fixed(5), False), (Fixed(10), False), (Fixed(20), False),
         (Fixed(60), False), (Threshold(), False)]
so = ShieldOnly(); so.base_cap = 10; so.name = "Shield only, cap 10s"; ctrls.append((so, True))
for f, nm in [("q_noshield_lam0.01_cap60.pkl", "RL (no shield)"), ("q_shield_lam0.01_cap10.pkl", "RL + shield, cap 10s")]:
    ag = pickle.load(open(f, "rb")); ag.name = nm; ctrls.append((ag, ag.shielded))

out = {}
for p in paths:
    name = os.path.basename(p)[:-4]
    src = CSVSource([p])
    seeds = range(1000, 1000 + n_win)
    print(f"\n== {name} ({n_win} x 2-h windows) ==")
    print(f"{'controller':22s} {'missed':>9s} {'mean d':>7s} {'max d':>6s} {'power':>8s} {'battery':>8s}")
    out[name] = []
    for pol, sh in ctrls:
        r = summarise(pol.name, run(pol, sh, seeds=seeds, episode_source=src))
        out[name].append(r)
        print(f"{r['name']:22s} {r['missed']:3d}/{r['events']:<4d} {r['mean_delay']:6.1f}s {r['max_delay']:5.0f}s "
              f"{r['power_mw']:6.3f}mW {r['battery_days']:6.1f}d", flush=True)
json.dump(out, open("results_real.json", "w"), indent=1)
