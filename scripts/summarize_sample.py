"""One line per star (and per vetted signal) for a sample run by run_sample.py, next to SPOC's own TCEs.

  .venv/bin/python -I scripts/summarize_sample.py S109_new2min

Reads results/<out>/sample.csv, results/<out>/TIC*/result.json and, if present, results/<out>/spoc_tces.csv.
Writes results/<out>/summary.csv and prints a table. It only reports labels; it changes nothing.
"""
import json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(ROOT, "results", sys.argv[1])
CATS = ("PLANET CANDIDATE", "LARGE COMPANION", "INCOMPLETE", "WEAK PLANET CANDIDATE", "LIKELY NEARBY FALSE POSITIVE",
        "FALSE POSITIVE", "UNRELIABLE", "NOT A CANDIDATE")
sample = pd.read_csv(os.path.join(out, "sample.csv"))
sp = os.path.join(out, "spoc_tces.csv")
spoc = pd.read_csv(sp) if os.path.exists(sp) else pd.DataFrame(columns=["ticid"])
same = lambda p, q: any(abs(p / q - m) < 0.02 * m for m in (1, 0.5, 2, 1 / 3, 3))
mid = lambda v: v[1] if isinstance(v, list) and len(v) == 3 and v[1] is not None else np.nan

rows = []
for r in sample.itertuples():
    tces = spoc[spoc.ticid == r.tic]
    base = dict(tic=r.tic, tmag=tces.tmag.iloc[0] if len(tces) else np.nan,
                ctoi=bool(tces.ctoi_host.iloc[0]) if len(tces) else False,
                spoc_P=" / ".join(f"{p:.3f}" for p in tces.tce_period),
                spoc_depth_ppm=" / ".join(f"{d:.0f}" for d in tces.tce_depth),
                spoc_ntr=" / ".join(str(int(n)) for n in tces.tce_num_transits))
    f = os.path.join(out, f"TIC{r.tic}", "result.json")
    if not os.path.exists(f):
        rows.append(dict(base, cat="NOT VETTED", label="no result.json")); continue
    s = json.load(open(f))
    if not s["results"]:
        sig = s.get("search_signals") or []
        best = max(sig, key=lambda x: x.get("sde") or 0) if sig else None
        row = dict(base, cat="NO DETECTION", label="no signal above SDE 9 / SNR 7.1 with >= 3 transits",
                   P=best["period"] if best else np.nan, sde=best["sde"] if best else np.nan,
                   snr=best["snr"] if best else np.nan, ntr=best["n_transits"] if best else np.nan,
                   depth_ppm=best["depth"] * 1e6 if best else np.nan)
        lg = os.path.join(out, f"TIC{r.tic}", "log.txt")
        m = re.search(r"TLS P=([\d.]+) SDE=([\d.]+) SNR=([\d.]+) depth=(-?[\d.]+)ppm Ntr=(\d+)", open(lg).read()) if not best and os.path.exists(lg) else None
        if m:  # strongest sub-threshold peak of the first search, from the run log
            row.update(P=float(m[1]), sde=float(m[2]), snr=float(m[3]), depth_ppm=float(m[4]), ntr=int(m[5]))
        rows.append(row)
        continue
    for x in s["results"]:
        g, fit, disp = x["signal"], x["fit"], x["disposition"]
        tri = x.get("triceratops") or {}
        rows.append(dict(base, cat=next((c for c in CATS if disp["label"].startswith(c)), "OTHER"), label=disp["label"],
                         P=g["period"], sde=g["sde"], snr=g["snr"], ntr=g["n_transits"], depth_ppm=mid(fit.get("depth_ppm")),
                         rp_earth=mid(fit.get("Rp_earth")), fails=",".join(disp.get("fails", [])),
                         flags=",".join(disp.get("flags", [])), fpp=tri.get("fpp_mean", tri.get("FPP")),
                         nfpp=tri.get("nfpp_mean", tri.get("NFPP")),
                         spoc_match=any(same(g["period"], q) for q in tces.tce_period if q > 0),
                         known=bool((x.get("context") or {}).get("known", {}).get("known_signal"))))
d = pd.DataFrame(rows)
d.to_csv(os.path.join(out, "summary.csv"), index=False)
stars = d.groupby("tic").cat.apply(lambda c: min(c, key=lambda k: (list(CATS) + ["NO DETECTION", "NOT VETTED", "OTHER"]).index(k)))
print(f"{sample.tic.nunique()} stars; best label per star:")
print(stars.value_counts().to_string())
print("\nall vetted signals by label:")
print(d[~d.cat.isin(["NO DETECTION", "NOT VETTED"])].cat.value_counts().to_string())
pd.set_option("display.width", 320); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 46)
cols = [c for c in ["tic", "tmag", "ctoi", "cat", "P", "ntr", "sde", "snr", "depth_ppm", "rp_earth", "fails", "flags", "fpp", "nfpp",
                    "spoc_match", "spoc_P", "spoc_depth_ppm"] if c in d.columns]
order = {c: i for i, c in enumerate(list(CATS) + ["NO DETECTION", "NOT VETTED", "OTHER"])}
print("\n" + d.assign(o=d.cat.map(order)).sort_values(["o", "tic"])[cols].round(3).to_string(index=False))
