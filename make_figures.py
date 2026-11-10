"""Generate result figures from results.json, reserve_results.json and one example episode."""
import json, pickle, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import WearableEnv, SPO2_CRIT
from policies import Fixed

BLUE, ORANGE, GRAY, LIGHTGRAY = "#2a78d6", "#eb6834", "#8a8984", "#d9d8d3"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": LIGHTGRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8, "axes.axisbelow": True,
})
os.makedirs("figures", exist_ok=True)
R = {r["name"]: r for r in json.load(open("results.json"))}
OURS = "RL + shield, cap 10s"

# ---- Fig 1: battery life vs detection delay ----
fig, ax = plt.subplots(figsize=(7.2, 4.4))
fixed = [R[f"Fixed {s}s"] for s in (1, 2, 5, 10, 20, 30, 60)]
ax.plot([r["battery_days"] for r in fixed], [r["mean_delay"] for r in fixed], color=GRAY, lw=2,
        marker="o", ms=7, mec=SURF, mew=1.5, label="Fixed-rate sampling", zorder=2)
OFF = {1: ((0, -15), "center"), 2: ((5, 5), "left"), 5: ((-6, 6), "right"), 10: ((7, -12), "left"),
       20: ((8, -12), "left"), 30: ((-8, 7), "right"), 60: ((-8, 7), "right")}
for r, s in zip(fixed, (1, 2, 5, 10, 20, 30, 60)):
    (dx, dy), ha = OFF[s]
    ax.annotate(f"{s}s" + (f"  ({r['missed']} missed)" if r["missed"] else ""),
                (r["battery_days"], r["mean_delay"]), xytext=(dx, dy), textcoords="offset points",
                color=INK2, fontsize=8.5, ha=ha)
for name, mk, dx, ha in [("Threshold rule", "s", -9, "right"), ("Shield only, cap 60s", "D", 9, "left")]:
    r = R[name]
    ax.scatter(r["battery_days"], r["mean_delay"], marker=mk, s=60, color=LIGHTGRAY, edgecolor=GRAY, zorder=3)
    ax.annotate(f"{name}\n({r['missed']} missed)", (r["battery_days"], r["mean_delay"]),
                xytext=(dx, 0), textcoords="offset points", color=INK2, fontsize=8.5, va="center", ha=ha)
r = R[OURS]
ax.scatter(r["battery_days"], r["mean_delay"], s=110, color=ORANGE, edgecolor=SURF, lw=2, zorder=4,
           label="Proposed: shielded RL (0 missed)")
ax.annotate("Proposed\n0 missed, worst case ≤10 s", (r["battery_days"], r["mean_delay"]),
            xytext=(75, 4), textcoords="offset points", color=INK, fontsize=9, fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("Projected battery life of sensing budget (days), higher is better")
ax.set_ylabel("Mean detection delay (s), lower is better")
ax.set_title("Detection speed vs battery life (100 test sessions, 685 critical events)", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig1_tradeoff.png", dpi=200); plt.close(fig)

# ---- Fig 2: missed critical events ----
order = ["Fixed 60s", "Threshold rule", "Shield only, cap 60s", "Fixed 30s", "RL (no shield)",
         "Fixed 20s", "Fixed 10s", "Fixed 5s", OURS]
labels = [n.replace(OURS, "Proposed (shielded RL)") for n in order]
vals = [R[n]["missed"] for n in order]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
cols = [ORANGE if n == OURS else BLUE for n in order]
bars = ax.barh(labels, vals, color=cols, height=0.62, edgecolor=SURF, linewidth=2)
for b, v, n in zip(bars, vals, order):
    ax.text(b.get_width() + 2, b.get_y() + b.get_height() / 2,
            f"{v}  ·  {R[n]['battery_days']:.0f} d battery", va="center", color=INK2, fontsize=8.5)
ax.set_xlabel("Missed critical events (out of 685)")
ax.set_xlim(0, max(vals) * 1.35); ax.grid(axis="y", visible=False)
ax.set_title("Missed critical events by controller", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig2_missed.png", dpi=200); plt.close(fig)

# ---- Fig 3: example timeline ----
ag = pickle.load(open("q_shield_lam0.01_cap10.pkl", "rb"))
def trace(policy, shield, seed):
    env = WearableEnv(use_shield=shield, base_cap=10); env.reset(seed=seed)
    ts, done = [0], False
    while not done:
        _, _, done, _, _ = env.step(policy.act(env, None)); ts.append(env.t)
    return env, np.array(ts)
seed = 900_003
env_o, t_o = trace(ag, True, seed)
env_f, t_f = trace(Fixed(10), False, seed)
ev = [e for e in env_o.events if e.kind == "desat"][0]
lo, hi = ev.start - 240, ev.end + 240
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
x = np.arange(lo, hi)
a1.plot(x - ev.start, env_o.spo2[lo:hi], color=INK2, lw=1.5, label="True SpO₂")
a1.axhline(SPO2_CRIT, color=GRAY, lw=1, ls="--"); a1.text(-235, SPO2_CRIT - 1.3, "critical < 90 %", color=INK2, fontsize=8.5)
a1.axvspan(0, ev.end - ev.start, color=LIGHTGRAY, alpha=0.6, lw=0)
mo = (t_o >= lo) & (t_o < hi); mf = (t_f >= lo) & (t_f < hi)
a1.scatter(t_o[mo] - ev.start, env_o.spo2[t_o[mo]] + 0.0, s=14, color=ORANGE, zorder=3, label="Proposed readings")
a1.scatter(t_f[mf] - ev.start, env_o.spo2[t_f[mf]] - 0.0, s=22, marker="s", facecolor="none",
           edgecolor=BLUE, lw=1.2, zorder=3, label="Fixed 10 s readings")
d_o = env_o.ev_status[env_o.events.index(ev)]; d_f = env_f.ev_status[env_f.events.index(ev)]
a1.set_ylabel("SpO₂ (%)")
a1.set_title(f"Example apnea desaturation — detected after {d_o}s (proposed) vs {d_f}s (fixed 10 s)",
             loc="left", fontsize=11)
a1.legend(frameon=False, loc="lower left", fontsize=8.5, ncol=1)
gap_o = np.diff(t_o); a2.step(t_o[1:][mo[1:]] - ev.start, gap_o[mo[1:]], where="pre", color=ORANGE, lw=2)
a2.axhline(10, color=BLUE, lw=1.5, ls=":")
a2.text(hi - ev.start - 5, 11, "fixed 10 s", color=INK2, fontsize=8.5, ha="right")
a2.set_ylabel("Interval (s)"); a2.set_xlabel("Time relative to event onset (s)")
a2.set_ylim(0, 22)
fig.tight_layout(); fig.savefig("figures/fig3_example.png", dpi=200); plt.close(fig)

# ---- Fig 4: low-battery behaviour ----
RR = json.load(open("reserve_results.json"))
fig, ax = plt.subplots(figsize=(7.6, 3.0))
names = [r["mode"] for r in RR]; vals = [r["late_detected_pct"] for r in RR]
cols = [ORANGE if "ours" in n else BLUE for n in names]
bars = ax.barh(names, vals, color=cols, height=0.6, edgecolor=SURF, linewidth=2)
for b, r in zip(bars, RR):
    ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2,
            f"{r['late_detected_pct']:.0f}%  ·  {r['mean_runtime_min']:.0f}/120 min", va="center", clip_on=False, color=INK2, fontsize=8.5)
ax.set_xlim(0, 100); ax.set_xlabel("Critical events detected after the main battery budget is exhausted (%)")
ax.grid(axis="y", visible=False); ax.invert_yaxis()
ax.set_title("Low-battery behaviour (same total energy)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig4_low_battery.png", dpi=200); plt.close(fig)
print("figures written")
