"""Reproduce everything: train agents -> evaluate -> low-battery test -> figures.  (~15-20 min on a laptop)"""
import subprocess, sys
def sh(*a):
    print(">>", " ".join(a), flush=True); subprocess.run([sys.executable, *a], check=True)
for cap in ("10", "20", "60"):
    sh("train.py", "4000", "0.01", "shield", cap)
sh("train.py", "4000", "0.01", "noshield", "60")
sh("evaluate.py", "100")
sh("reserve_test.py")
sh("make_figures.py")
