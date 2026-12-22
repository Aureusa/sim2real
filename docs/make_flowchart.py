"""
Draws docs/flowchart.png: every component, what it needs, its formula, and its effect on the example galaxy.

    python docs/make_flowchart.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))
from two_bands import mock, simulated_galaxy  # noqa: E402

INK, MUTED, LINE = "#1d2430", "#5c6675", "#9aa5b4"
USER, STEP, OPTIONAL = ("#fff4e3", "#e2a13c"), ("#e8f1fc", "#3b7dd8"), ("#eaf6ee", "#3f9b62")
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})

stages, observations, matched = mock()
blue = stages["blue"]
# (title, what it does, formula, function, what the user provides, image)
ROWS = [
    ("Calibrate", "simulation units to image counts", r"$C = I\,a^2\;10^{-0.4\,\mathrm{DM}(z)}\,(1+z)\;10^{\,0.4\,\mathrm{ZP}}$",
     "calibration.py", "Simulated image, pixel area,\nredshift, cosmology, zero point", blue["input"], OPTIONAL),
    ("1  Rebin", "simulation pixels to telescope pixels,\nby exact area weighting", r"$R = \frac{n_y n_x}{n'_y n'_x}\,W_y\,C\,W_x^T, \quad n' = \mathrm{round}\left(\frac{n\,a}{\theta D_A(z)}\right)$",
     "geometry.rebin", "Simulation pixel size,\ntelescope pixel scale", blue["rebinned"], STEP),
    ("2  Convolve with the PSF", "blur by optics and detector;\nlight beyond the frame is kept", r"$L = R * P, \qquad \sum P = 1$",
     "psf.convolve", "PSF, sampled on\ntelescope pixels", blue["convolved"], STEP),
    ("3  Crop or pad", "to the output size, around the\ncentral pixel; no resampling", r"$M = \mathrm{crop}(L)$",
     "geometry.crop_or_pad", "Output size", blue["cropped"], STEP),
    ("4  Photon noise", "of the galaxy itself, correlated between\npixels as in a resampled mosaic",
     r"$N = M + k * \frac{\mathrm{Poisson}(gM)\,-\,gM}{g}, \quad \sum k = 1$",
     "noise.add_photon_noise", "Gain $g$, noise kernel $k$,\nrandom seed", blue["noisy"], STEP),
    ("5  Add the sky", "real sky brings its own noise,\nfaint sources and artefacts", r"$F = N + B$",
     "background.embed", "Patch of real sky $B$,\nin image units", blue["final"], STEP),
    ("Match the PSFs", "several bands only: bring all of them\nto the broadest PSF",
     r"$\hat K = \hat t\,\hat s^{*} / \left(|\hat s|^2 + \mu|\hat d|^2\right), \quad F_{\rm matched} = F * K$",
     "matching.match_psfs", "Mocks and PSFs of\nthe other bands", matched.images["blue"], OPTIONAL),
]

H, GAP, TOP = 1.32, 0.42, 1.5
height = TOP + len(ROWS) * (H + GAP) + 0.55
fig = plt.figure(figsize=(13, height), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 13), ylim=(height, 0))
ax.axis("off")


def box(x, y, w, h, colours, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.09", fc=colours[0], ec=colours[1],
                                lw=1.5, ls=(0, (4, 2)) if dashed else "-"))


def arrow(a, b, colour=LINE, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=1.7, color=colour, shrinkA=0, shrinkB=0,
                                 **kw))


ax.text(0.45, 0.5, "sim2real: from a simulated galaxy to a mock observation", fontsize=18, weight="bold", color=INK,
        va="center")
for x, label in ((0.45, "YOU PROVIDE"), (3.95, "WHAT SIM2REAL DOES"), (11.1, "RESULT")):
    ax.text(x, 1.18, label, fontsize=9.5, weight="bold", color=MUTED, va="center")

for i, (title, text, formula, function, needs, image, colours) in enumerate(ROWS):
    y = TOP + i * (H + GAP)
    mid = y + H / 2
    optional = colours is OPTIONAL
    box(0.45, y + 0.2, 2.85, H - 0.4, USER)
    ax.text(0.45 + 2.85 / 2, mid, needs, fontsize=10, color=INK, ha="center", va="center", linespacing=1.35)
    arrow((3.3, mid), (3.93, mid), USER[1])
    box(3.95, y, 6.7, H, colours, optional)
    ax.text(4.13, y + 0.27, title, fontsize=12.5, weight="bold", color=INK, va="center")
    ax.text(10.47, y + 0.27, function, fontsize=9, family="DejaVu Sans Mono", color=MUTED, ha="right", va="center")
    ax.text(4.13, y + 0.86, text, fontsize=9.8, color=INK, va="center", linespacing=1.3)
    ax.text(10.47, y + 0.86, formula, fontsize=12.5, color=INK, ha="right", va="center")
    arrow((10.65, mid), (11.08, mid))
    if i + 1 < len(ROWS):
        arrow((7.3, y + H), (7.3, y + H + GAP), LINE, ls="-")
    pic = fig.add_axes([11.1 / 13, 1 - (y + H) / height, H / 13, H / height])
    # surface brightness per telescope pixel, so that every panel has the same scale
    scale = (blue["input"].shape[0] / blue["rebinned"].shape[0]) ** 2 if i == 0 else 1.0
    pic.imshow(np.arcsinh(np.asarray(image) * scale / 0.05), cmap="gray", vmin=0, vmax=6.5, origin="lower")
    pic.set_xticks([]), pic.set_yticks([])
    for spine in pic.spines.values():
        spine.set_color(LINE)
    ax.text(11.1 + H / 2, y + H + 0.14, f"{image.shape[0]} px", fontsize=8.5, color=MUTED, ha="center", va="center")

y = height - 0.28
for x, colours, dashed, label in ((3.95, STEP, False, "observe(): the standard chain"),
                                  (7.05, OPTIONAL, True, "called separately, if you need it")):
    box(x, y - 0.1, 0.3, 0.2, colours, dashed)
    ax.text(x + 0.42, y, label, fontsize=9.5, color=INK, va="center")
fig.savefig(HERE / "flowchart.png", dpi=150)
