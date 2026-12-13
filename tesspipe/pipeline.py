"""End-to-end analysis of one TIC target: Tiers 0-5 + disposition + report."""
from __future__ import annotations

import datetime as dt
import json
import os
import time as _time
import traceback

import numpy as np

from . import data, detrend, search, vet, context, pixel, validate, report
from .util import deadline, set_network_timeouts
from .config import DEFAULT
from .data import ROOT

EB_TESTS = ("odd_even", "secondary", "radius")
SYSTEMATIC_TESTS = ("per_transit", "momentum_dumps", "robustness", "variability")


def variability_test(sig, signals, depth):
    """A transiting body gives ONE dip per orbit. If the iterative search, after masking this signal, finds
    further above-threshold dips at the SAME period but at other orbital phases (not ~0.5 = a secondary
    eclipse, which the secondary test handles), the light curve is periodically modulated: pulsation,
    rotational spots, or an eccentric binary. Added 2026-11-28 (TIC 48325908: four equal dips per cycle)."""
    others = []
    for o in signals:
        rel = o.get("related_to")
        if not rel or rel["signal"] != sig["index"] or rel["relation"] != "same" or not o.get("tier1_detected"):
            continue
        ph = rel["phase_offset"] % 1.0
        if min(ph, 1 - ph) < 0.1 or abs(ph - 0.5) < 0.1:
            continue
        if o["depth"] < 0.3 * depth:
            continue
        others.append(dict(index=o["index"], phase=round(ph, 3), depth_ppm=round(o["depth"] * 1e6), sde=round(o["sde"], 1)))
    status = "FAIL" if others else "PASS"
    out = dict(status=status, passed=not others, n_other_phase_dips=len(others), dips=others)
    if others:
        out["note"] = (f"{len(others)} further dip(s) at the same period but phase "
                       + ", ".join(str(d["phase"]) for d in others) + ": periodic stellar variability or eccentric binary")
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()
                if k not in ("periodogram", "lc", "fitobj", "diff_img", "oot_img", "wcs", "aperture_masks", "binned")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def add_context_tests(tests, star, binar, contam, pix, cfg, log=print):
    """Tier-4 flags that depend on the star's surroundings rather than the light curve."""
    # unresolved binarity: dilutes the depth (radius underestimated) and allows hierarchical triples
    if binar:
        bad = binar.get("ruwe_flag") or binar.get("nss_flag")
        tests["binarity"] = dict(ruwe=binar.get("ruwe"), non_single_star=binar.get("non_single_star"), passed=True,
                                 status="FLAG" if bad else "PASS",
                                 note=(f"Gaia RUWE={binar.get('ruwe'):.2f} / NSS={binar.get('non_single_star')}: likely unresolved "
                                       "companion -- depth diluted, radius underestimated, hierarchical-triple EB possible") if bad else "")
    else:
        tests["binarity"] = dict(passed=True, status="N/A", note="no Gaia match for target")
    # neighbours that could cause the signal but are too close for the centroid test to exclude
    r_ex = cfg.centroid_offset_arcsec_floor
    if pix and pix.get("combined") and pix.get("passed") is not None:
        r_ex = max(r_ex, 3 * pix["combined"]["err_arcsec"])
    close = [c for c in contam.get("capable", []) if c["sep"] <= r_ex]
    tests["unresolved_neighbours"] = dict(radius_arcsec=r_ex, sources=close, passed=True,
                                          status="FLAG" if close else "PASS",
                                          note=(f"{len(close)} Gaia star(s) bright enough to cause the signal lie within "
                                                f"{r_ex:.1f}\" -- the centroid test cannot exclude them: "
                                                + ", ".join(f"G={c['phot_g_mean_mag']:.1f}@{c['sep']:.1f}\"" for c in close[:4]))
                                          if close else "")
    # stellar parameters derived from Gaia for a binary / blended source are not trustworthy
    unreliable = ("Gaia" in str(star.get("param_source", ""))) and (
        (binar and binar.get("ruwe_flag")) or any(c["sep"] < 2.0 for c in contam.get("close_capable", [])))
    if unreliable:
        for k in ("radius", "density"):
            if tests[k].get("status") == "PASS":
                tests[k]["status"] = "FLAG"
                tests[k]["note"] = "stellar parameters from Gaia for a likely binary/blended source: unreliable"
    for k in ("binarity", "unresolved_neighbours"):
        log(f"    {k:15s} {tests[k]['status']}  {tests[k].get('note', '')}")


def disposition(tests, pix, tri, known) -> dict:
    status = {k: v["status"] for k, v in tests.items()}
    if pix and pix.get("passed") is not None:
        status["pixel_centroid"] = "PASS" if pix["centroid_passed"] else "FAIL"
        status["pixel_aperture"] = "PASS" if pix["aperture_passed"] else "FAIL"
    elif pix and pix.get("aperture_passed") is not None:      # saturated target: aperture test only
        status["pixel_centroid"] = "N/A"
        status["pixel_aperture"] = "PASS" if pix["aperture_passed"] else "FAIL"
    elif pix is not None:
        status["pixel"] = "N/A"
    fails = [k for k, s in status.items() if s == "FAIL"]
    flags = [k for k, s in status.items() if s == "FLAG"]
    notes = [f"{k}: {v['note']}" for k, v in tests.items() if v.get("note")]
    if "detection" in fails:
        label = "NOT A CANDIDATE: does not pass detection criteria"
    elif any(k in fails for k in EB_TESTS):
        label = "FALSE POSITIVE: eclipsing-binary indicators (" + ", ".join(k for k in fails if k in EB_TESTS) + ")"
    elif any(k.startswith("pixel") for k in fails):
        label = "FALSE POSITIVE: signal not on target star (likely nearby eclipsing binary)"
    elif any(k in fails for k in SYSTEMATIC_TESTS):
        sysf = [k for k in fails if k in SYSTEMATIC_TESTS]
        label = ("UNRELIABLE: likely stellar variability (same-period dips at other phases)" if sysf == ["variability"]
                 else "UNRELIABLE: likely systematic or variability (" + ", ".join(sysf) + ")")
    else:
        base, fl = "PLANET CANDIDATE", (f" with flags ({', '.join(flags)})" if flags else "")
        large = bool(tests.get("radius", {}).get("giant_bd_not_excludable"))
        no_tri = tri is None or not tri.get("complete", True)
        missing = (["TRICERATOPS"] if no_tri else []) + (["stellar radius"] if status.get("radius") == "N/A" else [])
        if not missing and large:
            base = "LARGE COMPANION (planet, brown dwarf or low-mass star; needs RV mass)"
        label = base + fl
        if missing:
            label = f"INCOMPLETE: passes the tests that ran, but missing {' and '.join(missing)}" + fl + \
                    ("; large companion" if large else "")
        if no_tri:
            if tri is not None:
                label += f"; TRICERATOPS not reported ({tri.get('note')})"
        else:
            if tri["meets_statistical_threshold"]:
                label += f"; TRICERATOPS FPP={max(tri['FPP'], 0):.4f} below 1% -- statistically favoured, NOT validated " \
                         "(validation also needs high-resolution imaging / follow-up)"
            elif tri["NFPP"] > 0.1:
                # Giacalone et al. 2021 (AJ 161, 24): NFPP > 0.1 = "likely nearby false positive"
                label = "LIKELY NEARBY FALSE POSITIVE: TRICERATOPS favours a nearby star " \
                        f"(NFPP={tri['NFPP']:.2f} > 0.1, FPP={tri['FPP']:.2f})"
            elif tri["FPP"] > 0.5:
                # not an FP label in Giacalone+2021, but a false-positive scenario is more probable than a planet
                label = "WEAK PLANET CANDIDATE" + fl + ("; large companion" if large else "") + \
                        f"; TRICERATOPS FPP={tri['FPP']:.2f} > 0.5 disfavours a planet"
            else:
                label += f"; TRICERATOPS FPP={tri['FPP']:.3f} (above 1% validation threshold)"
    not_checked = [k for k, s_ in status.items() if s_ == "N/A"]
    if tri is None and not fails:
        not_checked.append("TRICERATOPS")
    if not_checked and not label.startswith(("FALSE POSITIVE", "LIKELY NEARBY FALSE POSITIVE", "NOT A CANDIDATE", "UNRELIABLE")):
        label += "  |  NOT CHECKED: " + ", ".join(not_checked)
    if known and known.get("known_signal"):
        label += "  |  ALREADY KNOWN: " + ", ".join(f"{m['id']} [{m['disposition'] or 'no TFOP disp.'}]" for m in known["matching"])
    elif known is not None:
        label += "  |  not in ExoFOP TOI/CTOI lists (local copy)"
    return dict(label=label, fails=fails, flags=flags, notes=notes, status=status)


def run_target(tic, sectors=None, max_sectors=None, product=None, outdir=None, do_pixel=True,
               do_triceratops=True, triceratops_on_fp=False, pixel_on_fp=False, cfg=DEFAULT, tag=None):
    t_start = _time.time()
    outdir = outdir or os.path.join(ROOT, "results", tag or f"TIC{tic}")
    os.makedirs(outdir, exist_ok=True)
    logf = open(os.path.join(outdir, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"=== TIC {tic}   run {dt.datetime.now().isoformat(timespec='seconds')}")
    # ---- Tier 0
    set_network_timeouts(120)
    with deadline(1800, "light-curve download"):
        lcd = data.fetch(tic, sectors=sectors, product=product, max_sectors=max_sectors, cfg=cfg)
    log(f"[T0] {lcd.author} {int(lcd.exptime_s)}s, sectors {lcd.sectors}, {lcd.time.size} cadences, "
        f"{lcd.dump_times.size} momentum-dump cadences")
    # ---- star + Tier 4 context (needed by vetting)
    with deadline(300, "TIC query"):
        star = context.tic_params(tic)
    neigh = None
    try:
        with deadline(600, "Gaia query"):
          neigh = context.gaia_neighbours(star["ra"], star["dec"], cfg.gaia_search_radius_arcsec,
                                        pmra_t=star.get("pmra", 0.0), pmdec_t=star.get("pmdec", 0.0), log=log)
        log(f"[T4] Gaia DR3 via {neigh.attrs.get('source')}: {len(neigh)} sources within {cfg.gaia_search_radius_arcsec:.0f}\"")
        star = context.fill_missing_star_params(star, neigh, log=log)
    except Exception as ex:
        log(f"  Gaia query failed: {ex}")
    log(f"[star] Teff={star.get('Teff')} R={star.get('R')} M={star.get('M')} rho={star.get('rho')} "
        f"Tmag={star.get('Tmag')} contratio={star.get('contratio')} ({star.get('param_source', 'TIC')})")
    trow = context.target_gaia_row(neigh, star.get("gaia_id")) if neigh is not None else None
    binar = context.binarity_flags(trow) if trow is not None else {}
    if trow is not None:
        # NB: a row Series of a mixed-dtype frame upcasts the 19-digit source_id to float -> take it from the frame
        star["gaia_dr3_id"] = str(neigh.at[trow.name, "source_id"])
    if binar:
        log(f"[T4] Gaia RUWE={binar['ruwe']:.2f} non_single_star={binar['non_single_star']}")
    target_radec = (float(trow["ra_ep"]), float(trow["dec_ep"])) if trow is not None and trow["sep"] < 3 else (star["ra"], star["dec"])
    target_G = float(trow["phot_g_mean_mag"]) if trow is not None else np.nan

    # ---- Tier 1
    flat, _ = detrend.detrend(lcd.time, lcd.flux, window=cfg.detrend_window_days)
    ok = detrend.clean_outliers(lcd.time, flat, lcd.flux_err)
    with deadline(300, "TIC limb-darkening query"):
        tls_star = search.stellar_params(tic)
    if tls_star.get("source") == "default":
        log("  WARNING: TIC stellar parameters unavailable for TLS; using Sun-like defaults for the search grid")
    signals, _ = search.search(lcd.time[ok], flat[ok], lcd.flux_err[ok], lcd.exptime_s / 86400, tic,
                               cfg=cfg, star=tls_star, log=log)
    try:
        with deadline(300, "variable-star catalogues"):
            vsc = context.variable_star_catalogs(star["ra"], star["dec"])
    except Exception as ex:
        vsc = {"error": str(ex)}
    results = []
    for sig in signals:
        rel = sig.get("related_to")
        if rel is not None:
            log(f"[signal {sig['index']}] P={sig['period']:.5f}: same/harmonic period as signal {rel['signal']} "
                f"({rel['relation']}, phase offset {rel['phase_offset']:.3f}) -> recorded as part of signal {rel['signal']}, not vetted separately")
            for r in results:
                if r["signal"]["index"] == rel["signal"]:
                    r.setdefault("related_signals", []).append(dict(index=sig["index"], period=sig["period"],
                                                                    depth_ppm=sig["depth"] * 1e6, sde=sig["sde"], **rel))
            continue
        if not sig["tier1_detected"]:
            log(f"[signal {sig['index']}] P={sig['period']:.5f} below detection thresholds; not vetted")
            continue
        log(f"[signal {sig['index']}] P={sig['period']:.5f} d, SDE={sig['sde']:.1f}, SNR={sig['snr']:.1f}  -> Tier 2 vetting")
        v = vet.vet_signal(lcd, sig, star, cfg, log=log)
        fs = v["fit"]
        depth = fs["depth_model_ppm"] / 1e6
        v["tests"]["variability"] = variability_test(sig, signals, sig["depth"])
        log(f"    variability     {v['tests']['variability']['status']}  {v['tests']['variability'].get('note', '')}")
        P, t0 = v["fitobj"].best[1], v["fitobj"].best[0]
        T14 = fs["T14_h"][1] / 24
        known = context.known_object_check(tic, P)
        ctx = dict(neighbours=neigh, target_G=target_G, binarity=binar, known=known, variable_catalogs=vsc,
                   contam=context.contaminant_analysis(neigh, target_G, depth,
                                                       target_id=neigh.at[trow.name, "source_id"] if trow is not None else None,
                                                       close_arcsec=cfg.centroid_offset_arcsec_floor) if neigh is not None else
                   dict(delta_mag_max=np.nan, n_capable=0, capable=[], n_neighbours=0))
        log(f"[T4] ExoFOP: star has TOI/CTOI={known['star_has_toi_or_ctoi']}, this signal known={known['known_signal']} "
            + ", ".join(f"{m['id']}" for m in known["matching"]))
        log(f"[T4] {ctx['contam']['n_capable']} Gaia neighbours within {cfg.gaia_search_radius_arcsec:.0f}\" bright enough to mimic the depth "
            f"(dmag <= {ctx['contam']['delta_mag_max']:.2f})")
        pix = None
        tier2_fails = [k for k, tv in v["tests"].items() if tv.get("status") == "FAIL"]
        if do_pixel and tier2_fails and not pixel_on_fp:
            log(f"[T3] skipped: already a false positive from Tier 2 ({', '.join(tier2_fails)})")
        elif do_pixel:
            log("[T3] pixel-level vetting")
            try:
                with deadline(2400, "pixel vetting"):
                  pix = pixel.pixel_vet(tic, lcd.sectors, P, t0, T14, target_radec, neigh, cfg=cfg, log=log,
                                      tmag=star.get("Tmag"))
                if pix.get("note"):
                    log(f"[T3] {pix['note']}")
                if pix.get("passed") is not None:
                    cb = pix["combined"]
                    log(f"[T3] combined centroid offset {cb['offset_arcsec']:.1f}\" +- {cb['err_arcsec']:.1f}\" "
                        f"({cb['sigma']:.1f} sigma) -> {'PASS' if pix['centroid_passed'] else 'FAIL'}; aperture test "
                        f"{'PASS' if pix['aperture_passed'] else 'FAIL'}; Gaia sources consistent with centroid: "
                        + ", ".join(f"G={s['G']:.1f}@{s['sep_from_target']:.0f}\"" for s in pix["sources_consistent_with_centroid"][:5]))
            except Exception as ex:
                log(f"[T3] pixel vetting FAILED TO RUN: {ex}")
                pix = dict(passed=None, note=f"pixel vetting did not run: {ex}")
        add_context_tests(v["tests"], star, binar, ctx["contam"], pix, cfg, log)
        pre = disposition(v["tests"], pix, None, None)
        tri = None
        if do_triceratops and (not pre["fails"] or triceratops_on_fp) and pix and pix.get("per_sector"):
            log("[T5] TRICERATOPS")
            try:
                aps, secs = [], []
                for p in pix["per_sector"]:
                    m = p["aperture_masks"]["pipeline"]
                    rr, cc = np.where(m)
                    aps.append(np.array([[p["column"] + c, p["row"] + r] for r, c in zip(rr, cc)]))
                    secs.append(p["sector"])
                lc = v["lc"]
                with deadline(3600, "TRICERATOPS"):
                  tri = validate.run_triceratops(tic, secs, aps, depth, P, t0, T14, lc["t"], lc["f"] / v["fitobj"].best[7],
                                               lc["e"], lcd.exptime_s, cfg=cfg, log=log, star=star,
                                               plx=float(trow["parallax"]) if trow is not None and trow["sep"] < 3 else np.nan)
            except Exception as ex:
                log(f"[T5] TRICERATOPS failed: {ex}")
                log("    " + " | ".join(x.strip() for x in traceback.format_exc().splitlines()[-9:])[:900])
        disp = disposition(v["tests"], pix, tri, known)
        log(f"==> signal {sig['index']}: {disp['label']}")
        for n in disp["notes"]:
            log(f"      note: {n}")
        rec = dict(signal=sig, fit=fs, tests=v["tests"], beta=v["beta"], pixel=pix, triceratops=tri,
                   context={k: ctx[k] for k in ("binarity", "known", "contam", "variable_catalogs")},
                   disposition=disp)
        results.append(rec)
        report.vetting_sheet(os.path.join(outdir, f"sheet_signal{sig['index']}.png"), tic, star, lcd, sig, v,
                             pix=pix, tri=tri, ctx=ctx, disposition=disp["label"])
    summary = dict(tic=int(tic), run=dt.datetime.now().isoformat(timespec="seconds"),
                   data=dict(author=lcd.author, exptime_s=lcd.exptime_s, sectors=lcd.sectors, n=int(lcd.time.size)),
                   star=star, thresholds=cfg.__dict__, n_search_signals=len(signals),
                   search_signals=[{k: s[k] for k in s if k != "periodogram"} for s in signals],
                   results=results, runtime_s=_time.time() - t_start)
    with open(os.path.join(outdir, "result.json"), "w") as fh:
        json.dump(_jsonable(summary), fh, indent=1, default=str)
    log(f"=== done in {summary['runtime_s']:.0f}s -> {outdir}")
    logf.close()
    return summary
