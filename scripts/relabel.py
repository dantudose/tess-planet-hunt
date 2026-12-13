"""Re-apply the current disposition rules to stored result.json files (no re-fitting).
Used when a labelling rule changes (see METHODS.md calibration log). Old label kept as 'label_previous'.
  .venv/bin/python -I scripts/relabel.py results/S108
"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
from tesspipe.pipeline import disposition, variability_test
from tesspipe.vet import grazing_ceiling_scale
from tesspipe.pixel import saturated_aperture_check

for f in sorted(glob.glob(os.path.join(sys.argv[1], "TIC*", "result.json")) + glob.glob(os.path.join(sys.argv[1], "result.json"))):
    s = json.load(open(f))
    changed = False
    for r in s["results"]:
        pix = r.get("pixel") or {}
        if "saturated" in str(pix.get("note", "")) and "saturated_aperture" not in pix and pix.get("per_sector"):
            sat = saturated_aperture_check(pix["per_sector"])
            pix.update(aperture_passed=sat["passed"], saturated_aperture=sat)
            print(f"TIC {s['tic']}: saturated-target aperture test {sat['summary']}")
        if "variability" not in r["tests"] and s.get("search_signals"):
            r["tests"]["variability"] = variability_test(r["signal"], s["search_signals"], r["signal"]["depth"])
        # gate-v3 rules recomputed from stored values (no re-fit)
        sec, fit = r["tests"].get("secondary", {}), r["fit"]
        if sec.get("significant") and sec.get("planet_max_ppm") and "grazing_ceiling_scale" not in sec and sec.get("status") in ("PASS", "FLAG"):
            g = grazing_ceiling_scale(fit["rp_rs"][1], (fit["depth_model_ppm"] or 0) / 1e6, fit.get("p_grazing"))
            if (fit.get("p_grazing") or 0) >= 0.5:
                low = sec["used"]["depth_ppm"] - 2 * sec["used"]["err_ppm"]
                offweak = sec["used"] is not sec.get("at_phase_half") and sec["used"]["sigma"] < 5
                sec["status"] = "FLAG" if (low <= g * sec["planet_max_ppm"] or offweak) else "FAIL"
                sec["passed"] = sec["status"] != "FAIL"
            sec["grazing_ceiling_scale"] = g
        if r["tests"]["radius"].get("status") == "N/A" and (fit["depth_model_ppm"] or 0) > 1e5:
            r["tests"]["radius"].update(status="FAIL", passed=False, too_large=True)
        new = disposition(r["tests"], r.get("pixel"), r.get("triceratops"), r["context"].get("known"))
        if new["label"] != r["disposition"]["label"]:
            print(f"TIC {s['tic']}:\n   was: {r['disposition']['label'][:150]}\n   now: {new['label'][:150]}")
            new["label_previous"] = r["disposition"]["label"]
            r["disposition"] = new; changed = True
    if changed:
        json.dump(s, open(f, "w"), indent=1, default=str)
