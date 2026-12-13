"""2-transit track: run stars through the unchanged pipeline with min_transits = 2 instead of 3.

Nothing in tesspipe/ is edited: the value is passed as a run-time config. Every other threshold is the default.
A result from this track is never a planet candidate by our rules (METHODS.md, 2026-12-12); at best it is a
"2-transit signal, period unconfirmed".

  .venv/bin/python -I scripts/run_duo.py results/S109_new2min/duo_sample.csv --out S109_new2min_duo --workers 3
  .venv/bin/python -I scripts/run_duo.py --tic 55440697 --sector 109 --out S109_new2min_duo      (one star)
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import argparse, dataclasses, subprocess, time, warnings
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("sample", nargs="?"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--tic", type=int); ap.add_argument("--sector", type=int)
a = ap.parse_args()

if a.tic:
    from tesspipe.config import DEFAULT
    from tesspipe.pipeline import run_target
    run_target(a.tic, sectors=[a.sector], cfg=dataclasses.replace(DEFAULT, min_transits=2), tag=f"{a.out}/TIC{a.tic}")
    sys.exit()

import pandas as pd
rows = list(pd.read_csv(a.sample).itertuples())
res = lambda r: os.path.join(ROOT, "results", a.out, f"TIC{r.tic}", "result.json")


def one(r):
    if os.path.exists(res(r)):
        return
    t = time.time()
    d = os.path.dirname(res(r)); os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "--tic", str(r.tic), "--sector", str(r.sector), "--out", a.out]
    with open(os.path.join(d, "stdout.txt"), "w") as fh:
        try:
            subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, timeout=7200)
        except subprocess.TimeoutExpired:
            pass
    print(time.strftime("%H:%M:%S"), r.tic, "ok" if os.path.exists(res(r)) else "NO RESULT", f"{time.time()-t:.0f}s", flush=True)


for attempt in range(3):   # resumable; up to 3 rounds for stars that gave no result
    left = [r for r in rows if not os.path.exists(res(r))]
    print(f"=== {time.ctime()}  {len(left)} of {len(rows)} to do", flush=True)
    if not left:
        break
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, left))
