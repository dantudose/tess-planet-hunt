"""Copy the result tables that are published with the code into tables/, and build the per-signal vetting
table for sector 108 from the result.json files. The per-star results/ folders themselves are not published.

  .venv/bin/python -I scripts/export_tables.py
"""
import glob, json, os, shutil
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, T = os.path.join(ROOT, "results"), os.path.join(ROOT, "tables")
os.makedirs(T, exist_ok=True)
CATS = ("PLANET CANDIDATE", "LARGE COMPANION", "INCOMPLETE", "WEAK PLANET CANDIDATE", "LIKELY NEARBY FALSE POSITIVE",
        "FALSE POSITIVE", "UNRELIABLE", "NOT A CANDIDATE")
mid = lambda v: v[1] if isinstance(v, list) and len(v) == 3 and v[1] is not None else np.nan

copies = {
    "scans/scan_S108.csv": "S108_search.csv",
    "scans/injection_S108.csv": "S108_injection_recovery.csv",
    "known_check_S108.csv": "S108_known_object_check.csv",
    "summary_S108_v2.txt": "S108_summary.txt",
    "holdout/sample.csv": "gate_v3_holdout_sample.csv",
    "holdout/gate_v3.csv": "gate_v3_holdout_scores.csv",
    "holdout/gate_v3_verdict.txt": "gate_v3_verdict.txt",
    "calibration_summary.json": "calibration_summary.json",
    "S109_new2min/sample.csv": "S109_new2min_sample.csv",
    "S109_new2min/spoc_tces.csv": "S109_new2min_spoc_tces.csv",
    "S109_new2min/summary.csv": "S109_new2min_results.csv",
    "S109_new2min_duo/summary.csv": "S109_two_transit_results.csv",
}
for src, dst in copies.items():
    shutil.copyfile(os.path.join(R, src), os.path.join(T, dst))

rows = []
for f in sorted(glob.glob(os.path.join(R, "S108", "TIC*", "result.json"))):
    s = json.load(open(f))
    for x in s["results"]:
        g, fit, d = x["signal"], x["fit"], x["disposition"]
        tri = x.get("triceratops") or {}
        k = x["context"]["known"]
        rows.append(dict(
            tic=s["tic"], tmag=s["star"].get("Tmag"), period_d=g["period"], t0_btjd=mid(fit.get("t0")), sde=g["sde"],
            snr=g["snr"], n_transits=g["n_transits"], depth_ppm=mid(fit.get("depth_ppm")), rp_earth=mid(fit.get("Rp_earth")),
            category=next((c for c in CATS if d["label"].startswith(c)), "OTHER"), fails=",".join(d.get("fails", [])),
            flags=",".join(d.get("flags", [])), fpp=tri.get("FPP"), nfpp=tri.get("NFPP"),
            already_known=bool(k.get("known_signal")),
            matching_toi_ctoi=";".join(f"{m['id']} [{m['disposition']}]" for m in k.get("matching", [])),
            label=d["label"]))
pd.DataFrame(rows).to_csv(os.path.join(T, "S108_vetting.csv"), index=False)
print(f"{len(copies) + 1} tables in {T}; S108_vetting.csv has {len(rows)} signals")

ex = os.path.join(ROOT, "examples", "TIC55440696")
os.makedirs(ex, exist_ok=True)
for name in ("result.json", "log.txt", "sheet_signal1.png"):
    shutil.copyfile(os.path.join(R, "S109_new2min_duo", "TIC55440696", name), os.path.join(ex, name))
print("example copied to", ex)
