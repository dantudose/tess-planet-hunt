"""Run every star of a sample CSV (columns tic, sector) through the full pipeline, each as its own process.
Resumable: stars with a result.json are skipped; repeats rounds until all are done or 3 rounds make no progress.
  .venv/bin/python -I scripts/run_sample.py results/holdout/sample.csv --out holdout --workers 7
"""
import os, sys, argparse, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("sample"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=7)
a = ap.parse_args()
rows = list(pd.read_csv(a.sample).itertuples())
res = lambda r: os.path.join(ROOT, "results", a.out, f"TIC{r.tic}", "result.json")


def one(r):
    if os.path.exists(res(r)):
        return
    t = time.time()
    cmd = [sys.executable, "-I", os.path.join(ROOT, "scripts", "run_target.py"), str(r.tic), "--sectors", str(r.sector),
           "--tag", f"{a.out}/TIC{r.tic}"]
    d = os.path.dirname(res(r)); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "stdout.txt"), "w") as fh:
        try:
            subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, timeout=7200)
        except subprocess.TimeoutExpired:
            pass
    print(time.strftime("%H:%M:%S"), r.tic, "ok" if os.path.exists(res(r)) else "NO RESULT", f"{time.time()-t:.0f}s", flush=True)


prev, stall = None, 0
while True:
    left = [r for r in rows if not os.path.exists(res(r))]
    print(f"=== {time.ctime()}  {len(left)} of {len(rows)} to do", flush=True)
    if not left:
        break
    stall = stall + 1 if len(left) == prev else 0
    if stall >= 3:
        print(f"=== stopping: {len(left)} give no result", flush=True); break
    prev = len(left)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, left))
