"""Figures for the Signal & Noise article on the S109 search. Reads only cached files and stored results.

  .venv/bin/python -I scripts/article_figures.py <site>/src/assets/tess-s109
"""
import os, sys, json, glob, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import lightkurve as lk
import setuptools  # noqa: F401  (batman imports distutils)
import batman
from tesspipe import detrend

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED, RULE = "#fcfbf8", "#18181b", "#6c6b70", "#dcd8ce"
ACCENT, BLUE, POINTS = "#c2410c", "#257de0", "#b9b6ad"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3, "axes.titleweight": "medium",
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlecolor": INK,
})
MAST = os.path.join(ROOT, "data", "mast", "mastDownload", "TESS")
A, B = 55440696, 55440697


def lc_file(tic, kind="lc"):
    return glob.glob(os.path.join(MAST, f"*s0109-{tic:016d}-*", f"*_{kind}.fits"))[0]


def load(tic):
    lc = lk.read(lc_file(tic), quality_bitmask="hard").remove_nans().normalize()
    return lc.time.value, np.asarray(lc.flux.value, float), np.asarray(lc.flux_err.value, float)


def binned(t, f, width):
    edges = np.arange(t.min(), t.max() + width, width)
    idx = np.digitize(t, edges)
    tb, fb, eb = [], [], []
    for k in np.unique(idx):
        m = idx == k
        if m.sum() >= 3:
            tb.append(t[m].mean()); fb.append(np.mean(f[m])); eb.append(np.std(f[m]) / np.sqrt(m.sum()))
    return np.array(tb), np.array(fb), np.array(eb)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


res = json.load(open(os.path.join(ROOT, "results", "S109_new2min_duo", f"TIC{A}", "result.json")))
sig = res["results"][0]
fit = sig["fit"]
P_half, T0 = fit["P"][1], fit["t0"][1]
T14 = fit["T14_h"][1] / 24
P = 2 * P_half
seen = [T0 - P_half, T0 + P_half]               # the two observed transits (BTJD)
gaps_tc = [T0 - 2 * P_half, T0]                 # the half-period epochs, both in data gaps

# ---------------------------------------------------------------- 1. what a transit is
fig = plt.figure(figsize=(8, 4.3))
ax = fig.add_axes([0.04, 0.47, 0.92, 0.5]); ax.set_xlim(-3.2, 3.2); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Circle((0, 0), 1, color="#f2b36b", zorder=1))
ax.add_patch(Circle((0, 0), 0.82, color="#f7c98b", zorder=1))
xs = [-2.3, -0.55, 0.55, 2.3]
for x in xs:
    ax.add_patch(Circle((x, 0.18), 0.13, color=INK, zorder=3))
ax.annotate("", xy=(2.75, 0.18), xytext=(-2.75, 0.18), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1), zorder=2)
ax.text(-2.3, -0.25, "planet", ha="center", va="top", color=MUTED, fontsize=10)
ax.text(0, -1.15, "star", ha="center", va="top", color=MUTED, fontsize=10)
ax2 = fig.add_axes([0.08, 0.08, 0.86, 0.33])
tt = np.linspace(-3, 3, 600)
pp = batman.TransitParams(); pp.t0, pp.per, pp.rp, pp.a, pp.inc, pp.ecc, pp.w = 0, 40, 0.13, 18, 89.5, 0, 90
pp.limb_dark, pp.u = "quadratic", [0.4, 0.2]
model = batman.TransitModel(pp, tt / 6 * 1.6).light_curve(pp)
ax2.plot(tt, model, color=ACCENT, lw=2)
ax2.set_xlim(-3.2, 3.2); ax2.set_yticks([]); ax2.set_xticks([])
ax2.set_ylabel("brightness", color=MUTED)
ax2.set_xlabel("time", color=MUTED)
ax2.annotate("", xy=(-1.75, model.min()), xytext=(-1.75, 1.0), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8))
ax2.text(-1.9, (1 + model.min()) / 2, "the dip", ha="right", va="center", color=INK, fontsize=10)
save(fig, "transit-explainer.png")

# ---------------------------------------------------------------- 2. the sector-109 light curve
t, f, e = load(A)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(t, f, ".", ms=1.2, color=POINTS, rasterized=True)
tb, fb, _ = binned(t, f, 30 / 1440)
ax.plot(tb, fb, ".", ms=2.4, color=MUTED)
lo, hi = np.percentile(f, 0.2), np.percentile(f, 99.8)
for k, tc in enumerate(seen):
    ax.axvspan(tc - T14 / 2, tc + T14 / 2, color=ACCENT, alpha=0.18, lw=0)
    ax.text(tc, hi + 0.0012, f"transit {k + 1}", color=ACCENT, ha="center", fontsize=10)
for tc in gaps_tc:
    ax.axvline(tc, color=BLUE, lw=1, ls=(0, (3, 3)))
    ax.text(tc + 0.25, lo - 0.0018, "6.1-day\ntransit?", color=BLUE, ha="left", va="top", fontsize=9)
ax.set_ylim(lo - 0.0045, hi + 0.0028)
ax.set_xlim(t.min() - 0.6, t.max() + 0.6)
from astropy.time import Time
ticks = [Time(f"2026-10-{d:02d}T00:00:00", scale="utc").tdb.jd - 2457000 for d in (5, 10, 15, 20, 25, 30)]
ax.set_xticks(ticks, [f"{d} Oct" for d in (5, 10, 15, 20, 25, 30)])
ax.set_xlabel("date (2026)")
ax.set_ylabel("relative brightness")
ax.set_title("TIC 55440696, TESS sector 109 (5 to 31 October 2026)")
save(fig, "light-curve.png")

# ---------------------------------------------------------------- 3. the two transits
win = max(0.75, 3 * T14)
mask = np.zeros_like(t, bool)
for tc in seen:
    mask |= np.abs(t - tc) < 0.75 * T14
flat, _ = detrend.detrend(t, f, window=win, mask=mask)
pp = batman.TransitParams()
pp.t0, pp.per, pp.rp, pp.a, pp.ecc, pp.w = 0.0, P_half, fit["rp_rs"][1], fit["a_rs"][1], 0, 90
pp.inc = fit["inc_deg"][1]; pp.limb_dark, pp.u = "quadratic", [0.45, 0.2]
xm = np.linspace(-0.3, 0.3, 800)
mm = batman.TransitModel(pp, xm).light_curve(pp)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for k, (ax, tc) in enumerate(zip(axs, seen)):
    m = np.abs(t - tc) < 0.35
    x = (t[m] - tc) * 24
    ax.plot(x, (flat[m] - 1) * 1e6, ".", ms=1.6, color=POINTS, rasterized=True)
    xb, yb, eb = binned(x, (flat[m] - 1) * 1e6, 20 / 60)
    ax.errorbar(xb, yb, eb, fmt="o", ms=3.5, color=INK, elinewidth=0.8, capsize=0)
    ax.plot(xm * 24, (mm - 1) * 1e6, color=ACCENT, lw=2)
    ax.axhline(0, color=RULE, lw=0.8, zorder=0)
    ax.set_xlim(-8, 8); ax.set_ylim(-4500, 2500)
    ax.set_xlabel("hours from the middle of the transit")
    ax.set_title(f"transit {k + 1}: {['13', '26'][k]} October 2026")
axs[0].set_ylabel("change in brightness (ppm)")
save(fig, "two-transits.png")

# ---------------------------------------------------------------- 4. which star?
tpf = lk.read(lc_file(A, "tp"), quality_bitmask="hard")
cube = np.asarray(tpf.flux.value, float)
tt_ = tpf.time.value
intr = np.zeros(tt_.size, bool); oot = np.zeros(tt_.size, bool)
for tc in seen:
    intr |= np.abs(tt_ - tc) < 0.35 * T14
    oot |= (np.abs(tt_ - tc) > 0.75 * T14) & (np.abs(tt_ - tc) < 2.0 * T14)
oot_img = np.nanmedian(cube[oot], axis=0)
from astropy.coordinates import SkyCoord
import astropy.units as u
sb = json.load(open(os.path.join(ROOT, "results", "S109_new2min_duo", f"TIC{B}", "result.json")))["star"]
sa = res["star"]
pa = tpf.wcs.world_to_pixel(SkyCoord(sa["ra"] * u.deg, sa["dec"] * u.deg))
pb = tpf.wcs.world_to_pixel(SkyCoord(sb["ra"] * u.deg, sb["dec"] * u.deg))
fig = plt.figure(figsize=(9.2, 4.3))
ax = fig.add_axes([0.02, 0.1, 0.42, 0.8])
ax.imshow(np.log10(np.clip(oot_img, 1, None)), origin="lower", cmap="Greys_r", interpolation="nearest")
ax.plot(*pa, "+", color="w", ms=24, mew=1.4)
ax.plot(*pb, "x", color=BLUE, ms=9, mew=1.6)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("What TESS sees: 11 × 11 pixels")
ax.text(0.03, 0.03, "one pixel = 21 arcseconds", transform=ax.transAxes, color="w", fontsize=9)
ax.text(pa[0] + 1.3, pa[1] + 1.3, "+ TIC 55440696\n× TIC 55440697\n6 arcseconds apart", color="w", fontsize=9.5)
ax = fig.add_axes([0.56, 0.12, 0.4, 0.76])
dra = (sb["ra"] - sa["ra"]) * np.cos(np.radians(sa["dec"])) * 3600
ddec = (sb["dec"] - sa["dec"]) * 3600
cb = sig["pixel"]["combined"]
ax.add_patch(Circle((cb["dra_arcsec"], cb["ddec_arcsec"]), cb["err_arcsec"], color=ACCENT, alpha=0.15, lw=0))
ax.add_patch(Circle((cb["dra_arcsec"], cb["ddec_arcsec"]), 3 * cb["err_arcsec"], fill=False, ec=ACCENT, ls=(0, (3, 3)), lw=1))
ax.plot(cb["dra_arcsec"], cb["ddec_arcsec"], "o", color=ACCENT, ms=6)
ax.text(cb["dra_arcsec"] + 0.6, cb["ddec_arcsec"] + 0.6, "where the light\nwent missing", color=ACCENT, fontsize=9.5)
ax.plot(0, 0, "*", color=INK, ms=16, mec=BG, mew=1)
ax.text(-0.9, -0.6, "TIC 55440696", fontsize=9.5, ha="left", va="top")
ax.plot(dra, ddec, "*", color=BLUE, ms=15, mec=BG, mew=1)
ax.text(dra + 0.9, ddec - 1.0, "TIC 55440697", fontsize=9.5, color=INK, ha="left", va="top")
ax.set_xlim(-13, 13); ax.set_ylim(-13, 13); ax.set_aspect("equal")
ax.invert_xaxis()
ax.set_xlabel("east–west (arcseconds)"); ax.set_ylabel("south–north (arcseconds)")
ax.set_title("Zoomed in, sky positions")
ax.text(12.5, -12.3, "shaded: 1 sigma; dashed: 3 sigma", fontsize=8.5, color=MUTED)
ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True)
save(fig, "which-star.png")

# ---------------------------------------------------------------- 5. what the 81 stars turned out to be
cats = [("Eclipsing binary or other false positive", 37), ("No signal above our threshold", 34),
        ("Star spots, pulsations or instrument noise", 5), ("Already a community candidate", 3),
        ("Probably a binary at twice the period", 1), ("Probably on a neighbouring star", 1)]
fig, ax = plt.subplots(figsize=(8, 3.1))
y = np.arange(len(cats))[::-1]
vals = [c[1] for c in cats]
ax.barh(y, vals, height=0.62, color=[MUTED] * len(cats), lw=0)
for yy, v in zip(y, vals):
    ax.text(v + 0.6, yy, str(v), va="center", fontsize=10, color=INK)
ax.set_yticks(y, [c[0] for c in cats]); ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
ax.set_xlim(0, 42)
ax.set_title("81 stars, 81 verdicts: nothing new")
save(fig, "verdicts.png")

# 6. the eclipsing-binary figure is an animation now: scripts/article_animation.py
