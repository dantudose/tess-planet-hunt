"""Vetting sheet (PNG) for one signal."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from .vet import phase_time, epoch_of


def _st(x):
    return "N/A" if x is None else ("PASS" if x else "FAIL")


def _bin(x, y, nb, lo, hi):
    e = np.linspace(lo, hi, nb + 1); c = 0.5 * (e[1:] + e[:-1])
    i = np.digitize(x, e) - 1
    m = np.array([np.nanmean(y[i == k]) if np.any(i == k) else np.nan for k in range(nb)])
    s = np.array([np.nanstd(y[i == k]) / np.sqrt(max(np.sum(i == k), 1)) if np.sum(i == k) > 1 else np.nan for k in range(nb)])
    return c, m, s


def vetting_sheet(path, tic, star, lcd, sig, vres, pix=None, tri=None, ctx=None, disposition=None):
    fit, tests = vres["fit"], vres["tests"]
    t, f = vres["lc"]["t"], vres["lc"]["f"]
    fo = vres["fitobj"]
    P, t0 = fo.best[1], fo.best[0]
    T14 = fit["T14_h"][1] / 24
    fig = plt.figure(figsize=(17, 20))
    gs = fig.add_gridspec(5, 4, hspace=0.45, wspace=0.3)
    title = f"TIC {tic}  signal {sig['index']}   P = {fit['P'][1]:.5f} d   depth = {fit['depth_model_ppm']:.0f} ppm   " \
            f"Rp = {fit['Rp_earth'][1]:.2f} R⊕   ({lcd.author} {int(lcd.exptime_s)} s, sectors {lcd.sectors})"
    fig.suptitle(title + (f"\n{disposition}" if disposition else ""), fontsize=13, y=0.995)

    # 1 raw light curve
    ax = fig.add_subplot(gs[0, :])
    ax.plot(lcd.time, lcd.flux, ",", color="0.5", rasterized=True)
    ep = np.unique(epoch_of(t, P, t0)[np.abs(phase_time(t, P, t0)) < T14 / 2])
    for k in ep:
        ax.axvline(t0 + k * P, color="C3", alpha=0.3, lw=0.8)
    for d in lcd.dump_times[::max(1, len(lcd.dump_times) // 300)]:
        ax.axvline(d, color="C2", alpha=0.15, lw=0.5)
    ax.set_title("PDCSAP flux (red = transits, green = momentum dumps)"); ax.set_xlabel("BTJD")

    # 2 periodograms
    pg = sig["periodogram"]
    ax = fig.add_subplot(gs[1, 0:2])
    ax.plot(pg["tls_p"], pg["tls_sde"], lw=0.6, label="TLS SDE")
    ax.axvline(sig["period"], color="C3", alpha=0.3, lw=3)
    ax.set_xscale("log"); ax.set_xlabel("Period (d)"); ax.set_ylabel("SDE"); ax.legend(loc="upper left")
    ax2 = ax.twinx(); ax2.plot(pg["bls_p"], pg["bls_sde"], lw=0.4, color="C1", alpha=0.6); ax2.set_ylabel("BLS power", color="C1")
    ax.set_title(f"Search: TLS SDE {sig['sde']:.1f}, SNR {sig['snr']:.1f}; BLS P {sig['bls_period']:.4f} ({sig['bls_relation']})")

    # 3 folded transit with model
    ax = fig.add_subplot(gs[1, 2:4])
    pt = phase_time(t, P, t0) * 24
    sel = np.abs(pt) < 3 * T14 * 24
    ax.plot(pt[sel], (f[sel] / fo.best[7] - 1) * 1e6, ".", ms=1, color="0.7", rasterized=True)
    c, m, s = _bin(pt[sel], (f[sel] / fo.best[7] - 1) * 1e6, 60, -3 * T14 * 24, 3 * T14 * 24)
    ax.errorbar(c, m, s, fmt="o", ms=3, color="k")
    tm = np.linspace(-3 * T14, 3 * T14, 600) + t0
    full = fo.__class__.__new__(fo.__class__); full.__dict__.update(fo.__dict__)
    import batman
    full.m = batman.TransitModel(fo.params, tm)
    ax.plot((tm - t0) * 24, (full.model(fo.best) / fo.best[7] - 1) * 1e6, color="C3")
    lo = np.nanmin(m) if np.isfinite(np.nanmin(m)) else -1000
    ax.set_ylim(1.6 * lo, -0.8 * lo)
    ax.set_xlabel("Hours from mid-transit"); ax.set_ylabel("ppm")
    ax.set_title(f"Fit: Rp/R*={fit['rp_rs'][1]:.4f}, b={fit['b'][1]:.2f}, T14={fit['T14_h'][1]:.2f} h, "
                 f"ρ*={fit['rho_gcc'][1]:.2f} g/cc (TIC {star.get('rho', np.nan):.2f})")

    # 4 odd/even
    ax = fig.add_subplot(gs[2, 0])
    epn = epoch_of(t, P, t0)
    for par, col, lab in [(1, "C0", "odd"), (0, "C1", "even")]:
        ss = sel & (epn % 2 == par)
        c, m, s = _bin(pt[ss], (f[ss] / fo.best[7] - 1) * 1e6, 40, -2 * T14 * 24, 2 * T14 * 24)
        ax.errorbar(c, m, s, fmt="o", ms=3, color=col, label=lab)
    oe = tests["odd_even"]
    ax.set_title(f"Odd/even: {oe['sigma']:.1f}σ  [{'PASS' if oe['passed'] else 'FAIL'}]"); ax.legend(); ax.set_xlabel("hours")

    # 5 secondary
    ax = fig.add_subplot(gs[2, 1])
    ph = ((t - t0) / P) % 1.0
    c, m, s = _bin(ph, (f / fo.best[7] - 1) * 1e6, 100, 0, 1)
    ax.errorbar(c, m, s, fmt=".", color="k", ms=3)
    sec = tests["secondary"]
    ax.set_ylim(np.nanpercentile(m, 2) - 3 * np.nanmedian(s) if sec["max"]["depth_ppm"] < 3 * abs(lo) else 1.4 * lo,
                3 * np.nanmedian(s) * 3 + 0)
    ax.axvline(0.5, color="C3", alpha=0.3)
    ax.set_title(f"Secondary: max {sec['max']['sigma']:.1f}σ @ φ={sec['max']['phase']:.2f}  [{'PASS' if sec['passed'] else 'FAIL'}]")
    ax.set_xlabel("phase")

    # 6 per-transit depths
    ax = fig.add_subplot(gs[2, 2])
    ptt = tests["per_transit"]
    if "depths_ppm" in ptt:
        ax.errorbar(ptt["epochs"], ptt["depths_ppm"], ptt["errs_ppm"], fmt="o", ms=3)
        ax.axhline(fit["depth_model_ppm"], color="C3")
        ax.set_title(f"Per-transit depths: p={ptt['pvalue']:.3g}, max share {ptt['single_event_dominance']:.2f}  "
                     f"[{'PASS' if ptt['passed'] else 'FAIL'}]", fontsize=9)
    ax.set_xlabel("epoch"); ax.set_ylabel("ppm")

    # 7 robustness
    ax = fig.add_subplot(gs[2, 3])
    rb = tests["robustness"]["variants"]
    names = list(rb); vals = [rb[n]["scale"] for n in names]; errs = [rb[n]["err"] for n in names]
    ax.errorbar(range(len(names)), vals, errs, fmt="o"); ax.axhline(1, color="C3")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
    ax.set_title(f"Robustness (depth / fitted)  [{'PASS' if tests['robustness']['passed'] else 'FAIL'}]")

    # 8-9 pixel
    if pix and pix.get("per_sector"):
        p0 = pix["per_sector"][0]
        for j, (img, lab) in enumerate([(p0["diff_img"], "Difference (out − in)"), (p0["oot_img"], "Out of transit")]):
            ax = fig.add_subplot(gs[3, j])
            ax.imshow(img, origin="lower", cmap="viridis")
            ax.plot(*p0["target_px"], "w*", ms=14, mec="k", label="target (Gaia)")
            if j == 0:
                ax.errorbar(*p0["diff_px"], xerr=p0["err_px"][0], yerr=p0["err_px"][1], fmt="rx", ms=10, label="diff centroid")
            if ctx and ctx.get("neighbours") is not None:
                nb = ctx["neighbours"]
                xy = p0["wcs"].world_to_pixel(SkyCoord(nb["ra_ep"].values * u.deg, nb["dec_ep"].values * u.deg))
                ok = nb["phot_g_mean_mag"].values < ctx["target_G"] + ctx["contam"]["delta_mag_max"]
                ax.scatter(xy[0][ok], xy[1][ok], s=30, facecolors="none", edgecolors="r", lw=0.8)
            ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(-0.5, img.shape[0] - 0.5)
            ax.set_title(f"S{p0['sector']} {lab}", fontsize=10)
            if j == 0:
                ax.legend(fontsize=7, loc="lower right")
        ax = fig.add_subplot(gs[3, 2])
        for p in pix["per_sector"]:
            ax.errorbar(p["dra_arcsec"], p["ddec_arcsec"], xerr=p["err_arcsec"], yerr=p["err_arcsec"], fmt="o", label=f"S{p['sector']}")
        cb = pix["combined"]
        ax.errorbar(cb["dra_arcsec"], cb["ddec_arcsec"], xerr=cb["err_arcsec"], yerr=cb["err_arcsec"], fmt="ks", label="combined")
        ax.plot(0, 0, "k*", ms=14)
        ax.axhline(0, color="0.8"); ax.axvline(0, color="0.8"); ax.legend(fontsize=7)
        ax.set_xlabel("ΔRA (\")"); ax.set_ylabel("ΔDec (\")")
        ax.set_title(f"Centroid offset {cb['offset_arcsec']:.1f}\" ({cb['sigma']:.1f}σ)  "
                     f"[{_st(pix['centroid_passed'])}]", fontsize=10)
        ax = fig.add_subplot(gs[3, 3])
        for p in pix["per_sector"]:
            a = p["aperture"]; ks = [k for k in ("small", "pipeline", "large") if k in a]
            ax.errorbar(range(len(ks)), [a[k]["depth_ppm"] for k in ks], [a[k]["err_ppm"] for k in ks], fmt="o-", label=f"S{p['sector']}")
            ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
        ax.set_ylabel("depth (ppm, undiluted SAP)"); ax.legend(fontsize=7)
        ax.set_title(f"Aperture test  [{_st(pix['aperture_passed'])}]" + (f"\n{pix['note']}" if pix.get('note') else ""), fontsize=9)

    # 10 summary text
    ax = fig.add_subplot(gs[4, :]); ax.axis("off")
    lines = []
    for k, v in tests.items():
        lines.append(f"{k:15s} {v.get('status', _st(v['passed']))}")
    if pix:
        lines.append(f"{'pixel':15s} {'PASS' if pix.get('passed') else ('N/A' if pix.get('passed') is None else 'FAIL')}")
    if tri and tri.get("complete", True):
        lines.append(f"{'TRICERATOPS':15s} FPP={tri['FPP']:.4f}±{tri['FPP_std']:.4f}  NFPP={tri['NFPP']:.5f}")
    col2 = []
    if ctx:
        col2.append(f"Star: Teff={star.get('Teff', np.nan):.0f} K  R={star.get('R', np.nan):.2f}  M={star.get('M', np.nan):.2f}  "
                    f"Tmag={star.get('Tmag', np.nan):.2f}")
        b = ctx.get("binarity", {})
        col2.append(f"Gaia RUWE={b.get('ruwe', np.nan):.2f}  NSS={b.get('non_single_star')}  "
                    f"neighbours able to mimic depth: {ctx['contam']['n_capable']} (Δmag ≤ {ctx['contam']['delta_mag_max']:.1f})")
        kn = ctx.get("known", {})
        col2.append(f"ExoFOP: star has TOI/CTOI: {kn.get('star_has_toi_or_ctoi')}   this signal known: {kn.get('known_signal')} "
                    + ", ".join(f"{m['id']}({m['disposition']})" for m in kn.get("matching", [])))
        col2.append(f"Rp = {fit['Rp_earth'][1]:.2f} (+{fit['Rp_earth'][2]-fit['Rp_earth'][1]:.2f}/−{fit['Rp_earth'][1]-fit['Rp_earth'][0]:.2f}) R⊕ "
                    f"= {fit['Rp_jup'][1]:.2f} RJ" + ("   NOTE: brown dwarf / low-mass star cannot be excluded by photometry"
                                                      if tests['radius']['giant_bd_not_excludable'] else ""))
    ax.text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=10, va="top")
    ax.text(0.33, 1.0, "\n".join(col2), family="monospace", fontsize=10, va="top")
    fig.savefig(path, dpi=80)
    plt.close(fig)
