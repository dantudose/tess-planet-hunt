"""Score the held-out sample against GATE v3 (criteria in METHODS.md, fixed before the run).
  .venv/bin/python -I scripts/gate_v3.py results/holdout
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import beta
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1]
sm = pd.read_csv(os.path.join(ROOT, "results", "holdout", "sample.csv"))
cat = os.path.join(ROOT, "data", "catalogs")
toi = pd.read_csv(os.path.join(cat, "toi.csv"), comment="#", low_memory=False)
eb = pd.read_csv(os.path.join(cat, "tess_eb_prsa2022.csv")); eb["TIC"] = pd.to_numeric(eb.TIC, errors="coerce")
pm = lambda p, q: np.isfinite(q) and any(abs(p / q - m) < 0.01 * m for m in (1, 0.5, 2))
CATS = ("PLANET CANDIDATE", "LARGE COMPANION", "INCOMPLETE", "WEAK PLANET CANDIDATE", "LIKELY NEARBY FALSE POSITIVE",
        "FALSE POSITIVE", "UNRELIABLE", "NOT A CANDIDATE")
rows = []
for r in sm.itertuples():
    tt = toi[toi["TIC ID"] == r.tic]
    want = ["CP", "KP"] if r.kind == "planet" else ["FP"]
    per = list(tt[tt["TFOPWG Disposition"].isin(want)]["Period (days)"])
    if r.kind == "impostor":
        per += list(eb[eb.TIC == r.tic].Per)
    f = os.path.join(out, f"TIC{r.tic}", "result.json")
    d = dict(tic=r.tic, sector=r.sector, kind=r.kind, label="NOT VETTED", cat="NOT VETTED", rp=np.nan)
    if os.path.exists(f):
        s = json.load(open(f))
        ms = [x for x in s["results"] if any(pm(x["signal"]["period"], q) for q in per)]
        if ms:
            d["label"] = ms[0]["disposition"]["label"]
            d["cat"] = next(c for c in CATS if d["label"].startswith(c))
            rj = (ms[0]["fit"].get("Rp_jup") or [None] * 3)[1]
            d["rp"] = rj if rj is not None else np.nan
        else:
            d["cat"] = d["label"] = "NO MATCHING DETECTION"
    rows.append(d)
d = pd.DataFrame(rows)
print(pd.crosstab(d.cat, d.kind, margins=True).to_string())
ci = lambda k, n: (beta.ppf(.025, k, n - k + 1) if k else 0.0, beta.ppf(.975, k + 1, n - k) if k < n else 1.0)
s = d[d.cat != "NO MATCHING DETECTION"]
pl, im = s[s.kind == "planet"], s[s.kind == "impostor"]
kept = pl.cat.isin(CATS[:4]); leak = im.cat.isin(CATS[:3] + ("NOT VETTED",))
def line(name, k, n, ok, need):
    lo, hi = ci(k, n)
    print(f"{name}: {k}/{n} = {k/n:.1%} (95% {lo:.1%}-{hi:.1%}), need {need} -> {'PASS' if ok else 'FAIL'}")
    return ok
print("\n=== GATE v3")
okn = len(im) >= 100 and len(pl) >= 40
print(f"validity: {len(pl)} planets (need 40), {len(im)} impostors (need 100) -> {'OK' if okn else 'NOT VALID'}")
g = [line("G1 planets kept", int(kept.sum()), len(pl), kept.mean() >= .9, ">= 90%") if len(pl) else False,
     line("G2 impostors PLANET/LARGE/INCOMPLETE", int(leak.sum()), len(im), leak.mean() <= .1, "<= 10%") if len(im) else False]
sp = pl[pl.rp < 0.8]
g.append(line("G3 small planets PLANET/WEAK", int(sp.cat.isin(["PLANET CANDIDATE", "WEAK PLANET CANDIDATE"]).sum()), len(sp),
              sp.cat.isin(["PLANET CANDIDATE", "WEAK PLANET CANDIDATE"]).mean() >= .5, ">= 50%") if len(sp) else False)
print("not vetted:", int((s.cat == "NOT VETTED").sum()), "-> VERDICT:", "INCOMPLETE" if (s.cat == "NOT VETTED").any() else
      "PASS" if okn and all(g) else "FAIL")
print("\nfor information: impostors labelled PLANET CANDIDATE only:", int((im.cat == "PLANET CANDIDATE").sum()))
print("lost planets:\n", pl[~kept][["tic", "label"]].to_string(index=False) if (~kept).any() else " none")
print("leaked impostors:\n", im[leak][["tic", "rp", "label"]].to_string(index=False) if leak.any() else " none")
d.to_csv(os.path.join(out, "gate_v3.csv"), index=False)
