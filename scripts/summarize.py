"""Summarise a sector run: scan statistics, known-TOI recovery, injection completeness, vetting outcomes.

  .venv/bin/python -I scripts/summarize.py 108
"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sector = int(sys.argv[1]) if len(sys.argv) > 1 else 108

scan = pd.read_csv(os.path.join(ROOT, "results", "scans", f"scan_S{sector:03d}.csv")).drop_duplicates("tic", keep="last")
print(f"=== Sector {sector} scan: {len(scan)} stars processed")
print("   stages:", scan["stage"].value_counts().to_dict())
tce = scan[scan["tce"] == True]
print(f"   TCEs: {len(tce)}")

# --- recovery of already-known TOIs in this sector (period match, any multiple)
toi = pd.read_csv(os.path.join(ROOT, "data", "catalogs", "toi.csv"), comment="#", low_memory=False)
toi = toi[toi["Period (days)"].between(0.5, 13.0)]
known = scan.merge(toi[["TIC ID", "TOI", "Period (days)", "Depth (ppm)", "TFOPWG Disposition"]],
                   left_on="tic", right_on="TIC ID", how="inner")
if len(known):
    def hit(r):
        if r["tce"] is not True and r["tce"] != "True":
            return False
        return any(abs(r["tls_P"] / r["Period (days)"] - m) < 0.01 * m for m in (1, 0.5, 2))
    known["recovered"] = known.apply(hit, axis=1)
    # only count TOIs that should be detectable in one sector: >=3 transits and depth above ~3x scatter/sqrt(N)
    det = known[(known["Period (days)"] < 9) & (known["Depth (ppm)"] > 1000)]
    print(f"   known TOIs (P 0.5-13 d) among scanned stars: {len(known)}; recovered {known['recovered'].sum()}")
    print(f"   ... of which 'easy' (P<9 d, depth>1000 ppm): {len(det)}; recovered {det['recovered'].sum()}")
    miss = det[~det["recovered"]]
    if len(miss):
        print("   missed easy TOIs (investigate):")
        print(miss[["tic", "TOI", "Period (days)", "Depth (ppm)", "stage", "bls_sde", "tls_P", "tls_sde", "tls_snr"]]
              .head(15).to_string(index=False))

# --- injection completeness
ip = os.path.join(ROOT, "results", "scans", f"injection_S{sector:03d}.csv")
if os.path.exists(ip):
    inj = pd.read_csv(ip)
    inj = inj[inj["stage"] != "error"]
    print(f"\n=== Injection-recovery: {len(inj)} injections")
    inj["rp_bin"] = pd.cut(inj["inj_rp_earth"], [0.7, 1.25, 2, 3, 4, 6])
    inj["P_bin"] = pd.cut(inj["inj_P"], [0.5, 2, 5, 13])
    for col in ("recovered_tls", "recovered"):
        if col in inj:
            print(f"   completeness ({'TLS only' if col == 'recovered_tls' else 'with BLS pre-filter'}):")
            print(inj.pivot_table(index="rp_bin", columns="P_bin", values=col, aggfunc="mean").round(2).to_string())
    inj["recovered"] = inj["recovered"].astype(str) == "True"
    for q, name in ((True, "QUIET stars (rms < 1000 ppm per 2-min cadence)"), (False, "VARIABLE/faint stars (rms >= 1000 ppm)")):
        dq = inj[(inj["rms_ppm"] < 1000) == q]
        print(f"   completeness, {name}, n={len(dq)}   [cell counts in brackets]")
        fr = dq.pivot_table(index="rp_bin", columns="P_bin", values="recovered", aggfunc="mean", observed=False).round(2)
        ct = dq.pivot_table(index="rp_bin", columns="P_bin", values="recovered", aggfunc="count", observed=False)
        print(fr.astype(str).radd("").add(" [").add(ct.astype(str)).add("]").to_string())
    if "recovered_tls" in inj:
        lost = (inj["recovered_tls"] == True) & (inj["recovered"] != True)
        print(f"   planets lost by the BLS pre-filter: {lost.sum()} of {int((inj['recovered_tls'] == True).sum())} TLS recoveries")

# --- vetting outcomes
rows = []
for f in glob.glob(os.path.join(ROOT, "results", f"S{sector:03d}", "TIC*", "result.json")):
    s = json.load(open(f))
    for r in s["results"]:
        d = r["disposition"]
        rows.append(dict(tic=s["tic"], P=r["signal"]["period"], depth_ppm=r["fit"].get("depth_model_ppm"),
                         Rp_earth=(r["fit"].get("Rp_earth") or [None, None])[1], label=d["label"],
                         fails=",".join(d["fails"]), flags=",".join(d["flags"]),
                         known=bool(r["context"]["known"].get("known_signal")),
                         star_has_toi=bool(r["context"]["known"].get("star_has_toi_or_ctoi"))))
v = pd.DataFrame(rows)
print(f"\n=== Vetting: {len(v)} signals vetted")
if len(v):
    cat = v["label"].str.split(":").str[0].str.split(";").str[0].str.split(" with").str[0].str.split("  |", regex=False).str[0]
    print(cat.value_counts().to_string())
    cand = v[v["label"].str.startswith(("PLANET CANDIDATE", "WEAK PLANET CANDIDATE"))]
    new = cand[~cand["known"]]
    print(f"\n   planet candidates: {len(cand)}  (already known: {cand['known'].sum()}, NOT in ExoFOP: {len(new)})")
    if len(new):
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
        print(new.sort_values("flags")[["tic", "P", "depth_ppm", "Rp_earth", "flags", "label"]].to_string(index=False))

# --- GATE (fixed in METHODS.md before the v2 re-vet): known planets kept / known impostors not clean candidates
if len(v):
    eb = pd.read_csv(os.path.join(ROOT, "data", "catalogs", "tess_eb_prsa2022.csv"))
    eb["TIC"] = pd.to_numeric(eb["TIC"], errors="coerce")
    tall = pd.read_csv(os.path.join(ROOT, "data", "catalogs", "toi.csv"), comment="#", low_memory=False)
    pmatch = lambda p, q: any(abs(p / q - m) < 0.01 * m for m in (1, 0.5, 2))
    cpkp_hosts = set(tall[tall["TFOPWG Disposition"].isin(["CP", "KP"])]["TIC ID"].astype(int))
    planets, impostors = [], []
    for _, r in v.iterrows():
        tt = tall[tall["TIC ID"] == r.tic]
        disp = [d for d, q in zip(tt["TFOPWG Disposition"], tt["Period (days)"]) if np.isfinite(q) and pmatch(r.P, q)]
        e = eb[(eb.TIC == r.tic) & [np.isfinite(q) and pmatch(r.P, q) for q in eb.Per]]
        kept = r.label.startswith(("PLANET CANDIDATE", "WEAK PLANET CANDIDATE"))
        clean = r.label.startswith("PLANET CANDIDATE")
        if any(d in ("CP", "KP") for d in disp):
            planets.append(dict(tic=r.tic, kept=kept, label=r.label))
        elif ("FP" in disp) or (len(e) and r.tic not in cpkp_hosts):
            impostors.append(dict(tic=r.tic, clean=clean, label=r.label, src="TFOP FP" if "FP" in disp else "TESS EB cat"))
    pl, im = pd.DataFrame(planets), pd.DataFrame(impostors)
    print("\n=== GATE detail, per vetted signal (not the verdict)")
    if len(pl):
        fk = pl.kept.mean()
        print(f"   known planets kept:        {pl.kept.sum()}/{len(pl)} = {fk:.0%}   (per signal; verdict below)")
        for _, x in pl[~pl.kept].iterrows():
            print(f"      lost: TIC {x.tic}: {x.label[:120]}")
    if len(im):
        fc = im.clean.mean()
        print(f"   impostors clean candidate: {im.clean.sum()}/{len(im)} = {fc:.0%}   (per signal; verdict below)")
        for _, x in im[im.clean].iterrows():
            print(f"      leaked ({x.src}): TIC {x.tic}: {x.label[:120]}")

    # Coverage: METHODS.md defines the gate per TCE. Known objects with no result must not silently drop
    # out of the denominator, so the verdict is bounded by the best and worst outcome of the missing ones.
    kind = {}
    for _, r in tce.iterrows():
        tt = tall[tall["TIC ID"] == r.tic]
        disp = {d for d, q in zip(tt["TFOPWG Disposition"], tt["Period (days)"]) if np.isfinite(q) and pmatch(r.tls_P, q)}
        e = any(np.isfinite(q) and pmatch(r.tls_P, q) for q in eb[eb.TIC == r.tic].Per)
        if disp & {"CP", "KP"}:
            kind[int(r.tic)] = ("planet", r.tls_P)
        elif "FP" in disp or (e and r.tic not in cpkp_hosts):
            kind[int(r.tic)] = ("impostor", r.tls_P)
    print("\n=== GATE VERDICT per TCE (use this one; the block above counts only signals already vetted)")
    for name, want in (("planet", "PLANET or WEAK"), ("impostor", "clean PLANET CANDIDATE")):
        good = ("PLANET CANDIDATE", "WEAK PLANET CANDIDATE") if name == "planet" else ("PLANET CANDIDATE",)
        n = hit_n = miss = 0
        for tic, (k, P) in kind.items():
            if k != name:
                continue
            n += 1
            rr = v[v.tic == tic]
            if not len(rr) and not os.path.exists(os.path.join(ROOT, "results", f"S{sector:03d}", f"TIC{tic}", "result.json")):
                miss += 1; continue
            rr = rr[[pmatch(p, P) for p in rr.P]]
            hit_n += int(len(rr) > 0 and rr.iloc[0].label.startswith(good))
        if not n:
            continue
        lo, hi = hit_n / n, (hit_n + miss) / n
        ok = (lambda f: f >= 0.9) if name == "planet" else (lambda f: f <= 0.1)
        verdict = "INCOMPLETE" if ok(lo) != ok(hi) else ("PASS" if ok(lo) else "FAIL")
        print(f"   {name}s labelled {want}: {hit_n} of {n}, {miss} not vetted -> {lo:.1%} to {hi:.1%}  -> {verdict}")
