import numpy as np, pickle, sys, time
from env import WearableEnv
from policies import QAgent
eps = int(sys.argv[1]); lam = float(sys.argv[2]); shielded = sys.argv[3] == "shield"
base_cap = int(sys.argv[4]) if len(sys.argv) > 4 else 60
ag = QAgent(shielded=shielded, seed=0)
t0 = time.time()
ag.train(lambda: WearableEnv(use_shield=shielded, lam=lam, base_cap=base_cap), episodes=eps, log_every=0)
ag.lam = lam
ag.base_cap = base_cap if shielded else 60
pickle.dump(ag, open(f"q_{sys.argv[3]}_lam{lam}_cap{base_cap}.pkl", "wb"))
print(f"{ag.name} lam={lam} cap={base_cap} trained in {time.time()-t0:.0f}s", flush=True)
