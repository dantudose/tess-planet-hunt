"""Calibration run: known planets must be recovered, known false positives must be rejected.

Expected outcomes are written here BEFORE running (2026-11-27) and are not edited afterwards
to match results. A calibration failure means the pipeline is fixed, not the expectation.
"""
import os, sys, json, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
from tesspipe.pipeline import run_target

CALIB = [
    # tag, TIC, sectors, truth, expectation
    ("calib_WASP18", 100100827, [2, 3], "hot Jupiter (TOI-185, KP) with real planetary occultation ~340 ppm",
     dict(kind="planet", periods=[0.94145])),
    ("calib_piMen", 261136679, [1], "pi Men c (TOI-144.01, CP), 2 R_E, ~300 ppm",
     dict(kind="planet", periods=[6.26783])),
    ("calib_TOI700", 150428135, list(range(1, 14)), "TOI-700 b,c,d (CP) in year-1 data; e (27.8 d) was found only with later data",
     dict(kind="planet", periods=[9.97727, 16.05111, 37.42368], optional=[27.80969])),
    ("calib_TOI187", 260304296, [1, 2, 3], "TOI-187.01: EB (V-shaped, odd-even, true period 2x)",
     dict(kind="fp")),
    ("calib_TOI349", 382474101, [2, 29], "TOI-349.01: EB with ~400 ppm secondary (TFOP EB/ST2)",
     dict(kind="fp_or_flagged")),
    ("calib_TOI387", 92359850, [4, 31], "TOI-387.01: NEB, event on neighbour TIC 92359852",
     dict(kind="fp_offtarget")),
    # Added 2026-11-28 after TOI-387 proved INCONCLUSIVE: it is a QLP (FFI) detection and the signal is absent
    # from the SPOC 2-min aperture (best TLS SDE 4), so it cannot test the pixel-level check on SPOC data.
    # TOI-274.01 is a SPOC detection retired by TFOP as NEB (centroid offset one pixel away); it was on the
    # FP shortlist drawn up before any calibration run. Expectation fixed before running it.
    ("calib_TOI274", 281979481, [3, 10, 11], "TOI-274.01: NEB (SPOC detection), centroid offset onto star 1 px away",
     dict(kind="fp_offtarget")),
]


def match(p, periods, tol=0.002):
    return [q for q in periods if any(abs(p / q / r - 1) < tol for r in (1,))]


def evaluate(summary, exp):
    res = summary["results"]
    labels = [(r["signal"]["period"], r["disposition"]["label"], r["tests"]) for r in res]
    if exp["kind"] == "planet":
        ok = True; notes = []
        for q in exp["periods"]:
            hit = [l for p, l, _ in labels if abs(p / q - 1) < 0.002]
            if not hit:
                ok = False; notes.append(f"P={q}: NOT RECOVERED")
            elif not hit[0].startswith(("PLANET CANDIDATE", "LARGE COMPANION")):
                ok = False; notes.append(f"P={q}: wrongly rejected -> {hit[0][:90]}")
            else:
                notes.append(f"P={q}: kept as {hit[0][:60]}")
        for q in exp.get("optional", []):
            hit = [l for p, l, _ in labels if abs(p / q - 1) < 0.002]
            notes.append(f"(optional) P={q}: {'recovered' if hit else 'not recovered'}")
        return ok, notes
    if not labels:
        return False, ["no signal detected at all"]
    p, l, tests = labels[0]
    if exp["kind"] == "fp":
        return l.startswith("FALSE POSITIVE"), [l[:160]]
    if exp["kind"] == "fp_offtarget":
        return "not on target" in l, [l[:160]]
    if exp["kind"] == "fp_or_flagged":
        flagged = l.startswith("FALSE POSITIVE") or "flags" in l or tests["radius"].get("giant_bd_not_excludable")
        return bool(flagged), [l[:160], f"giant/BD-not-excludable note: {tests['radius'].get('giant_bd_not_excludable')}"]


only = sys.argv[1:]  # optional subset of tags
rows = []
for tag, tic, secs, truth, exp in CALIB:
    if only and tag not in only:
        continue
    print(f"\n################ {tag}: {truth}", flush=True)
    try:
        s = run_target(tic, sectors=secs, tag=tag + os.environ.get("CALIB_SUFFIX", ""))
        ok, notes = evaluate(s, exp)
    except Exception as ex:
        traceback.print_exc(); ok, notes = False, [f"CRASH: {ex}"]
    rows.append(dict(tag=tag, tic=tic, truth=truth, passed=ok, notes=notes))
    print(f"CALIBRATION {tag}: {'PASS' if ok else 'FAIL'} :: {notes}", flush=True)
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "calibration_summary.json"), "a") as fh:
        fh.write(json.dumps(rows[-1]) + "\n")
print("\n=== CALIBRATION SUMMARY")
for r in rows:
    print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['tag']:14s} {r['notes']}")
