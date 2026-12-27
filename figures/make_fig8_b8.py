"""Rebuild Figure 8 from same-host budget-matched PyBullet B=8 records.

Uses the exact visual style, typography, colors, axes, and 100,000-bootstrap
helpers of figures/results.py on same-host Passive (B=8) vs
Severe / soft (B=8) runs (zero missing cells, zero extrapolation).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
sys.path.insert(0, str(ANALYSIS))
from paired import S, U, P, ci  # noqa: E402
from contrasts import crossed  # noqa: E402

ink = "#19354D"
teal = "#00796D"
grey = "#546D82"
purple = "#734889"
grid = "#DAE4EB"
white = "#FFFFFF"

office = shutil.which("soffice")
if office and sys.platform == "darwin":
    bundled = Path(office).resolve().parents[1] / "Resources/fonts/truetype"
    if not bundled.exists():
        bundled = Path("/Applications/LibreOffice.app/Contents/Resources/fonts/truetype")
    for path in sorted(bundled.glob("LiberationSans-*.ttf")):
        font_manager.fontManager.addfont(str(path))
font = next(
    t for t in ("Liberation Sans", "Arial", "DejaVu Sans")
    if t in {q.name for q in font_manager.fontManager.ttflist}
)
mpl.rcParams.update({
    "font.family": font,
    "pdf.fonttype": 42,
    "font.size": 8.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.labelcolor": ink,
    "text.color": ink,
    "axes.edgecolor": grey,
    "axes.linewidth": 0.62,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.major.width": 0.56,
    "ytick.major.width": 0.56,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.fontsize": 8.1,
    "legend.frameon": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 9.2,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.3,
    "savefig.dpi": 420,
    "axes.labelpad": 3,
    "pdf.compression": 8,
})


def handle(c, marker, name, hollow=False, ls="None"):
    return Line2D(
        [], [], label=name, c=c, ls=ls, marker=marker,
        mfc=white if hollow else c, mew=0.9 if hollow else 0.35,
        mec=c if hollow else white, ms=5,
    )


def hci(ax, y, vec, c, mark="o", hollow=False):
    m, lo, hi = vec
    assert lo <= m <= hi and lo > ax.get_xlim()[0] and hi < ax.get_xlim()[1], (vec, ax.get_xlim())
    ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle="round")
    ax.plot(
        m, y, marker=mark, color=c,
        mec=c if hollow else white, mew=0.95 if hollow else 0.45,
        ms=4.9, mfc=white if hollow else c,
    )


def forest(ax, names, lim, show=True, xticks=None):
    ax.set_xlim(*lim)
    ax.set_ylim(-0.53, len(names) - 0.47)
    ax.set_yticks(range(len(names)), names[::-1] if show else [""] * len(names))
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, c=grey, lw=0.75, zorder=0)
    for y in np.arange(0.5, len(names) - 1, 1):
        ax.axhline(y, c=grid, lw=0.42, zorder=0)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    sev_all = pd.read_csv(ROOT / "analysis" / "path_b3_pybullet_samehost.csv.gz")
    sev_all = sev_all[sev_all["protocol"] == "severe"].copy()
    pas_all = pd.read_csv(ROOT / "analysis" / "path_b3_pybullet.csv.gz")
    pas_all = pas_all[pas_all["suite"] == "pybullet_passive_b8"].copy()
    pb_ref = json.loads((ROOT / "analysis" / "path_b_summary.json").read_text())["b3"]["pybullet_samehost"]

    f = plt.figure(figsize=(7.12, 1.94))
    design = [
        (0.083, "horizon", "contacts", "a   Horizon", (-2.0, 0.3), [-2, -1, 0], "Contacts"),
        (0.323, "horizon", "wt", "", (-2.3, 3.5), [-2, 0, 2], "Weighted tasks"),
        (0.593, "makespan", "contacts", "b   Return", (-2.0, 0.3), [-2, -1, 0], "Contacts"),
        (0.822, "makespan", "time", "", (-53, 48), [-40, 0, 40], "Capped time (s)"),
    ]

    for i, (left, mode, key, title, lim, ticks, unit) in enumerate(design):
        ax = f.add_axes([left, 0.244, 0.17, 0.49])
        ax.set_axisbelow(True)
        if title:
            ax.set_title(title, loc="left", pad=6.5)
        forest(ax, ["S", "U", "PCFA"], lim, i % 2 == 0, ticks)
        ax.set_xlabel(unit)
        for j, m in enumerate((S, U, P)):
            v = sev_all[(sev_all["model"] == m) & (sev_all["mode"] == mode)]
            p = pas_all[(pas_all["model"] == m) & (pas_all["mode"] == mode)]
            if m == P:
                v_m = v.set_index("mission")[key].sort_index()
                p_m = p.set_index("mission")[key].sort_index()
                assert len(v_m) == 40 and v_m.index.equals(p_m.index)
                d = (v_m - p_m).to_numpy()
                mat = None
            else:
                vp = v.pivot(index="mission", columns="train", values=key).sort_index()
                pp = p.pivot(index="mission", columns="train", values=key).sort_index()
                assert vp.shape == (40, 5) and vp.index.equals(pp.index) and vp.columns.equals(pp.columns)
                mat = (vp - pp).to_numpy()
                d = mat.mean(axis=1)
            vec = ci(d)
            # Cross-check exact mean against path_b_summary.json
            ref = pb_ref[f"{m}_{mode}"]
            ref_key = "contacts_severe_minus_passive_b8" if key == "contacts" else "severe_minus_passive_b8"
            assert abs(vec[0] - ref[ref_key]["mean"]) < 1e-3, (m, mode, key, vec[0], ref[ref_key]["mean"])
            assert abs(vec[1] - ref[ref_key]["mission_ci"][0]) < 2e-2, (m, mode, key, vec, ref[ref_key]["mission_ci"])
            assert abs(vec[2] - ref[ref_key]["mission_ci"][1]) < 2e-2, (m, mode, key, vec, ref[ref_key]["mission_ci"])

            y = 2 - j
            both = (m != P) and (key != "contacts")
            hci(ax, y + (0.138 if both else 0.0), vec, teal)
            if both:
                xlo, xhi = crossed(mat)
                assert abs(xlo - ref[ref_key]["crossed_ci"][0]) < 2e-2
                assert abs(xhi - ref[ref_key]["crossed_ci"][1]) < 2e-2
                hci(ax, y - 0.138, [d.mean(), xlo, xhi], purple, "D", True)
            print(f"{m:18s} {mode:8s} {key:8s}: mean={vec[0]:+.3f} mCI=[{vec[1]:+.3f},{vec[2]:+.3f}]")

    f.legend(
        handles=[
            handle(teal, "o", "Missions"),
            handle(purple, "D", "Missions and training seeds", True),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2,
        columnspacing=1.5, handletextpad=0.45, handlelength=1.55,
        borderaxespad=0, labelspacing=0.35,
    )

    f.canvas.draw()
    limits = f.get_tightbbox(f.canvas.get_renderer()).extents
    W, D = f.get_size_inches()
    margins = (72 * (np.array([0, 0, W, D]) - limits) * [-1, -1, 1, 1]).round(2)
    print("fig8 inches", W, D, "margins (pt)", margins, "font", font)
    assert limits[0] >= 0 and limits[1] >= 0 and limits[2] <= W and limits[3] <= D, (limits, W, D)

    out_pdf = output / "fig8.pdf"
    out_png = output / "fig8.png"
    f.savefig(out_pdf, metadata={"CreationDate": None, "ModDate": None})
    f.savefig(out_png)
    plt.close(f)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "plots")
