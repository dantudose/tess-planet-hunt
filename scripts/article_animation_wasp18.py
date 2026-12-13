"""Animated WebP for the Signal & Noise article: WASP-18 b orbiting its star, above its real TESS light curve
(sectors 2 and 3), at full scale and zoomed in on the occultation. The orbit is drawn to scale from our own fit.

  .venv/bin/python -I scripts/article_animation_wasp18.py <site>/public/media/tess-s109
"""
import os, sys, io, json, glob, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
from matplotlib.colors import to_rgb
import lightkurve as lk
from PIL import Image
from tesspipe import detrend

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED, RULE, ACCENT, POINTS = "#fcfbf8", "#18181b", "#6c6b70", "#dcd8ce", "#c2410c", "#d6d3cb"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.titlesize": 11, "axes.titlelocation": "left",
})
TIC = 100100827
res = json.load(open(os.path.join(ROOT, "results", "calib_WASP18_v3", "result.json")))["results"][0]
fit = res["fit"]
P, T0, ARS, RP, B = fit["P"][1], fit["t0"][1], fit["a_rs"][1], fit["rp_rs"][1], fit["b"][1]
T14 = fit["T14_h"][1] / 24
occ = res["tests"]["secondary"]["at_phase_half"]
occ = json.loads(occ.replace("'", '"')) if isinstance(occ, str) else occ

ts, fs = [], []
for f in sorted(glob.glob(os.path.join(ROOT, "data", "mast", "mastDownload", "TESS", f"*-{TIC:016d}-*", "*_lc.fits"))):
    lc = lk.read(f, quality_bitmask="hard").remove_nans().normalize()
    t, fl = lc.time.value, np.asarray(lc.flux.value, float)
    phase = ((t - T0) / P) % 1
    mask = (np.minimum(phase, 1 - phase) * P < 0.75 * T14) | (np.abs(phase - 0.5) * P < 0.75 * T14)
    flat, _ = detrend.detrend(t, fl, window=0.75, mask=mask)   # the pipeline's window: flattens the slow phase curve
    ok = np.isfinite(flat)
    ts.append(t[ok]); fs.append(flat[ok])
t, fl = np.concatenate(ts), (np.concatenate(fs) - 1) * 1e6
ph = ((t - T0) / P + 0.25) % 1 - 0.25
edges = np.arange(-0.25, 0.7501, 0.01)
k = np.digitize(ph, edges)
xb = np.array([ph[k == i].mean() for i in np.unique(k) if (k == i).sum() >= 20])
yb = np.array([np.mean(fl[k == i]) for i in np.unique(k) if (k == i).sum() >= 20])

NIGHT, DAY = np.array(to_rgb("#2b211d")), np.array(to_rgb("#f0662a"))
frames, N = [], 120
for n in range(N):
    phase = -0.25 + n / N
    th = 2 * np.pi * phase
    pos = np.array([ARS * np.sin(th), -B * np.cos(th)])
    front = np.cos(th) > 0
    lit = (1 - np.cos(th)) / 2                                  # fraction of the dayside facing us
    fig = plt.figure(figsize=(9, 6.2), dpi=130)
    ax = fig.add_axes([0.02, 0.53, 0.96, 0.44]); ax.set_xlim(-4.3, 4.3); ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Ellipse((0, 0), 2 * ARS, 2 * B, fill=False, ec=RULE, lw=0.8, ls=(0, (2, 3))))
    ax.add_patch(Circle((0, 0), 1, color="#f7e7b4", zorder=2)); ax.add_patch(Circle((0, 0), 0.8, color="#fbf1d0", zorder=2))
    hidden = (not front) and np.hypot(*pos) < 1
    if not hidden:
        ax.add_patch(Circle(pos, max(RP, 0.1), color=tuple(NIGHT + (DAY - NIGHT) * lit), zorder=3 if front else 1))
    ax.text(-4.25, 1.25, "WASP-18 b, seen from Earth", fontsize=10, color=MUTED, va="top")
    ax.text(-4.25, 1.0, "orbit and sizes to scale, from our fit", fontsize=9, color=MUTED, va="top")
    msg = ("transit: the planet blocks 1% of the starlight" if abs(phase) < 0.05 else
           "occultation: the star hides the planet's glowing dayside" if abs(phase - 0.5) < 0.05 else "")
    ax.text(4.25, 1.25, msg, ha="right", fontsize=10.5, color=ACCENT, va="top")
    for j, (rect, lo, hi, title) in enumerate([([0.09, 0.1, 0.38, 0.36], -12500, 2500, "full scale"),
                                               ([0.59, 0.1, 0.38, 0.36], -700, 500, "zoomed in 20 times (averages only)")]):
        a2 = fig.add_axes(rect)
        if j == 0:
            a2.plot(ph, fl, ".", ms=0.8, color=POINTS, rasterized=True)
        a2.plot(xb, yb, ".", ms=3, color=INK)
        a2.axvline(phase, color=ACCENT, lw=1.2)
        y = np.interp(phase, xb, yb)
        if lo < y < hi:
            a2.plot(phase, y, "o", ms=7, color=ACCENT, mec=BG, mew=1.5)
        a2.set_xlim(-0.25, 0.75); a2.set_ylim(lo, hi)
        a2.set_xlabel("orbital phase (one orbit = 22.6 hours)")
        a2.set_title(title, color=INK)
        if j == 0:
            a2.set_ylabel("brightness (ppm)")
        else:
            a2.text(0.5, 250, f"occultation:\n{occ['depth_ppm']:.0f} ± {occ['err_ppm']:.0f} ppm", ha="center", fontsize=9, color=MUTED)
            a2.text(0.07, -620, "the transit goes\noff the chart", ha="left", fontsize=9, color=MUTED)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=BG); plt.close(fig)
    buf.seek(0); frames.append(Image.open(buf).convert("RGB"))
path = os.path.join(OUT, "wasp18b-orbit.webp")
frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0, quality=82, method=6)
print(path, os.path.getsize(path) // 1024, "kB", frames[0].size, "P", P, "occ", occ["depth_ppm"], occ["err_ppm"])
