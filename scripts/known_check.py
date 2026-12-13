"""Vetting calibration on the sector's own known objects: every TCE that matches a TFOP-confirmed/known
planet (CP/KP) should survive as a candidate; every TCE matching a TFOP false positive (FP) should not.
Runs every vetting stage except TRICERATOPS.  Output: results/S<N>_known/TIC*/ and a summary table.
  .venv/bin/python -I scripts/known_check.py 108 --workers 4
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, traceback, warnings
from multiprocessing import Pool
warnings.filterwarnings("ignore")
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(args):
    """Each target runs as its own process (TLS starts worker processes, which a Pool worker may not)."""
    import subprocess
    tic, sector = args
    out = os.path.join(ROOT, "results", f"S{sector:03d}_known", f"TIC{tic}")
    if os.path.exists(os.path.join(out, "result.json")):
        return tic, "done"
    cmd = [sys.executable, "-I", os.path.join(ROOT, "scripts", "run_target.py"), str(tic), "--sectors", str(sector),
           "--no-triceratops", "--tag", f"S{sector:03d}_known/TIC{tic}"]
    try:
        subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)
    except subprocess.TimeoutExpired:
        return tic, "error: timeout"
    return tic, "ok" if os.path.exists(os.path.join(out, "result.json")) else "error: no result"


def summarize(sector):
    k = pd.read_csv(os.path.join(ROOT, "results", f"known_tces_S{sector:03d}.csv"))
    rows = []
    for _, r in k.iterrows():
        f = os.path.join(ROOT, "results", f"S{sector:03d}_known", f"TIC{int(r.tic)}", "result.json")
        if not os.path.exists(f):
            rows.append(dict(tic=r.tic, TOI=r.TOI, tfop=r["TFOPWG Disposition"], label="(no result)", fails="")); continue
        s = json.load(open(f))
        res = [x for x in s["results"] if any(abs(x["signal"]["period"] / r["Period (days)"] - m) < 0.01 * m for m in (1, .5, 2))]
        lab = res[0]["disposition"]["label"] if res else "(signal not vetted)"
        rows.append(dict(tic=r.tic, TOI=r.TOI, tfop=r["TFOPWG Disposition"], label=lab,
                         fails=",".join(res[0]["disposition"]["fails"]) if res else ""))
    d = pd.DataFrame(rows)
    n_missing = int((d.label == "(no result)").sum())
    if n_missing:
        print(f"WARNING: {n_missing} targets have no result")
    d["kept"] = d.label.str.startswith(("PLANET CANDIDATE", "WEAK PLANET CANDIDATE"))
    pl, fp = d[d.tfop.isin(["CP", "KP"])], d[d.tfop == "FP"]
    print(f"known planets (CP/KP): {pl.kept.sum()}/{len(pl)} kept as candidates")
    print(f"known false positives (FP): {(~fp.kept).sum()}/{len(fp)} rejected")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
    print(d[(d.tfop.isin(["CP", "KP"]) & ~d.kept) | ((d.tfop == "FP") & d.kept)][["tic", "TOI", "tfop", "fails", "label"]].to_string(index=False))
    d.to_csv(os.path.join(ROOT, "results", f"known_check_S{sector:03d}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sector", type=int); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if not a.summary:
        k = pd.read_csv(os.path.join(ROOT, "results", f"known_tces_S{a.sector:03d}.csv"))
        with Pool(a.workers) as p:
            for tic, st in p.imap_unordered(one, [(int(t), a.sector) for t in k.tic.unique()]):
                print(tic, st, flush=True)
    summarize(a.sector)
