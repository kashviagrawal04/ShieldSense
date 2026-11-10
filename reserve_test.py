"""Low-battery experiment: same total energy, three ways of handling an almost-empty battery."""
import numpy as np, pickle, json
from env import WearableEnv
from policies import Fixed

ag = pickle.load(open("q_shield_lam0.01_cap10.pkl", "rb"))
SEEDS = range(950_000, 950_100)
BATT_J, RESERVE = 1.6, 0.30          # deliberately small battery: normal budget runs out mid-session
modes = [("No low-battery handling", "none"),
         ("Conventional battery saver", "saver"),
         ("Protected escalation reserve (ours)", "reserve")]
out = []
for label, mode in modes:
    ev = missed = late_ev = late_missed = 0
    alive = []
    for s in SEEDS:
        env = WearableEnv(use_shield=True, base_cap=10, battery_j=BATT_J, reserve_frac=RESERVE,
                          low_batt_mode=mode)
        env.reset(seed=s)
        done, t_low = False, None
        while not done:
            _, _, done, _, _ = env.step(ag.act(env, None))
            if t_low is None and env.normal_j <= 0:
                t_low = env.t
        alive.append(env.t)
        cut = t_low if t_low is not None else 1e9
        for i, e in enumerate(env.events):
            ev += 1; m = env.ev_status[i] == "missed"; missed += m
            if e.start >= cut:
                late_ev += 1; late_missed += m
    r = dict(mode=label, events=ev, missed=missed, late_events=late_ev, late_missed=late_missed,
             late_detected_pct=100 * (late_ev - late_missed) / max(late_ev, 1),
             mean_runtime_min=float(np.mean(alive)) / 60)
    out.append(r)
    print(f"{label:38s} missed {missed:3d}/{ev}  | after battery low: detected {late_ev-late_missed}/{late_ev} "
          f"({r['late_detected_pct']:.0f}%)  | runtime {r['mean_runtime_min']:.0f} min")
json.dump(out, open("reserve_results.json", "w"), indent=1)
