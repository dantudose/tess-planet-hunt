"""Animated WebP for the Signal & Noise article: an eclipsing binary drawn above its real folded TESS light curve.
The stars are an illustration (sizes and orbit not to scale); the light curve is TIC 3839024's sector-109 data.

  .venv/bin/python -I scripts/article_animation.py <site>/public/media/tess-s109
"""
import os, sys, io, json, glob, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import lightkurve as lk
from PIL import Image

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED, RULE, ACCENT, POINTS = "#fcfbf8", "#18181b", "#6c6b70", "#dcd8ce", "#c2410c", "#d6d3cb"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 3, "ytick.major.size": 3,
})
EB = 3839024
res = json.load(open(os.path.join(ROOT, "results", "S109_new2min", f"TIC{EB}", "result.json")))["results"][0]
P, T0 = res["fit"]["P"][1], res["fit"]["t0"][1]
f = glob.glob(os.path.join(ROOT, "data", "mast", "mastDownload", "TESS", f"*s0109-{EB:016d}-*", "*_lc.fits"))[0]
lc = lk.read(f, quality_bitmask="hard").remove_nans().normalize()
t, fl = lc.time.value, (np.asarray(lc.flux.value, float) - 1) * 100
ph = ((t - T0) / P + 0.25) % 1 - 0.25
edges = np.arange(-0.25, 0.7501, 0.005)
k = np.digitize(ph, edges)
xb = np.array([ph[k == i].mean() for i in np.unique(k) if (k == i).sum() >= 3])
yb = np.array([np.median(fl[k == i]) for i in np.unique(k) if (k == i).sum() >= 3])

A_REL, Q, INC_Y = 3.9, 0.55, 0.25      # orbit size (in primary radii), mass ratio, projected tilt
R1, R2 = 1.0, 0.62
frames = []
N = 120
for n in range(N):
    phase = -0.25 + n / N
    th = 2 * np.pi * phase
    rel = np.array([A_REL * np.sin(th), -INC_Y * np.cos(th)])      # companion relative to primary, on the sky
    front = np.cos(th) > 0                                          # companion between us and the primary
    p1, p2 = -Q / (1 + Q) * rel, rel / (1 + Q)
    fig = plt.figure(figsize=(9, 5.8), dpi=130)
    ax = fig.add_axes([0.02, 0.5, 0.96, 0.46]); ax.set_xlim(-4.9, 4.9); ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Ellipse((0, 0), 2 * A_REL / (1 + Q), 2 * INC_Y / (1 + Q), fill=False, ec=RULE, lw=0.8, ls=(0, (2, 3))))
    big = [Circle(p1, R1, color="#f7e7b4", zorder=2), Circle(p1, 0.8 * R1, color="#fbf1d0", zorder=2)]
    small = [Circle(p2, R2, color="#e0803a", zorder=3 if front else 1), Circle(p2, 0.75 * R2, color="#ec9a5a", zorder=3 if front else 1)]
    for c in big + small:
        ax.add_patch(c)
    ax.text(-4.85, -1.45, "Seen from Earth. An illustration: sizes and distances are not to scale.", fontsize=9, color=MUTED)
    ax.add_patch(Circle((-4.7, 1.3), 0.09, color="#f7e7b4")); ax.text(-4.5, 1.3, "bright, hot star", fontsize=9.5, color=MUTED, va="center")
    ax.add_patch(Circle((-4.7, 1.02), 0.09, color="#e0803a")); ax.text(-4.5, 1.02, "smaller, cooler star", fontsize=9.5, color=MUTED, va="center")
    if abs(phase) < 0.03:
        msg = "the smaller star covers part of the bright one: deep eclipse"
    elif abs(phase - 0.5) < 0.03:
        msg = "the smaller star hides behind the bright one: shallow eclipse"
    else:
        msg = ""
    ax.text(4.85, 1.3, msg.replace(": ", ":\n"), ha="right", fontsize=10.5, color=ACCENT, va="top")
    a2 = fig.add_axes([0.1, 0.1, 0.86, 0.36])
    a2.plot(ph, fl, ".", ms=1, color=POINTS, rasterized=True)
    a2.plot(xb, yb, ".", ms=3, color=INK)
    a2.axvline(phase, color=ACCENT, lw=1.2)
    a2.plot(phase, np.interp(phase, xb, yb), "o", ms=8, color=ACCENT, mec=BG, mew=1.5)
    a2.set_xlim(-0.25, 0.75); a2.set_ylim(-14.5, 4.5)
    a2.set_xlabel(f"orbital phase (one orbit = {P:.2f} days)"); a2.set_ylabel("brightness (%)")
    a2.text(0.05, -12.8, "deep eclipse", fontsize=9.5, color=MUTED)
    a2.text(0.51, -5.5, "shallow eclipse", fontsize=9.5, color=MUTED)
    a2.text(0.745, 3.8, f"TIC {EB}, real TESS data", ha="right", fontsize=9, color=MUTED)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=BG); plt.close(fig)
    buf.seek(0); frames.append(Image.open(buf).convert("RGB"))
path = os.path.join(OUT, "binary-eclipse.webp")
frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0, quality=82, method=6)
frames[N // 4].save(os.path.join(OUT, "binary-eclipse-frame.png"))
print(path, os.path.getsize(path) // 1024, "kB", frames[0].size)
