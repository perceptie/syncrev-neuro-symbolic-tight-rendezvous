"""Unified manuscript-wide visual style tokens for SyncRev-V3 (Neurocomputing, Elsevier 5p).

Every Matplotlib data figure imports this module so typography, double-column width
(183.5 mm / 522 pt), spine hierarchy, and semantic controller/protocol identities stay
100% consistent across the entire manuscript.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_MM = 183.5
SINGLE_COL_MM = 88.6
DOUBLE_COL_IN = DOUBLE_COL_MM * MM_TO_IN
SINGLE_COL_IN = SINGLE_COL_MM * MM_TO_IN

INK = "#222A35"
MUTED = "#5A6577"
GRID = "#E5E7EB"
ZERO_LINE = "#64748B"

# Fixed semantic identity map (colorblind-safe Okabe-Ito / Nature-derived, sRGB contrast >= 4.19:1)
STYLE = {
    # Unified & specialist policies
    "tgsr_mixed":        dict(label="TGSR-Mixed (U)",        color="#0072B2", marker="o", ls="-",                  dashes=(),                hatch="//",  mfc="#0072B2"),
    "tgsr_mixed_strict": dict(label="TGSR-Mixed-Strict (S)", color="#007F61", marker="s", ls="--",                 dashes=(5, 2),            hatch="xx",  mfc="#007F61"),
    "tgsr_strict_h":     dict(label="TGSR-Strict-H (H*)",    color="#55418C", marker="^", ls="-.",                 dashes=(5, 1.5, 1, 1.5),  hatch="..",  mfc="#55418C"),
    # Reserve & soft-penalty variants
    "softpen_02_h":      dict(label=r"Soft-Pen ($\lambda=0.2$)", color="#A26700", marker="D", ls="--",             dashes=(3, 1.5),          hatch="++",  mfc="white"),
    "softpen_10_h":      dict(label=r"Soft-Pen ($\lambda=1.0$)", color="#A26700", marker="D", ls="--",             dashes=(3, 1.5),          hatch="++",  mfc="#D9A84E"),
    "softpen_50_h":      dict(label=r"Soft-Pen ($\lambda=5.0$)", color="#A26700", marker="D", ls="-",              dashes=(),                hatch="++",  mfc="#A26700"),
    "vsr_masked_h":      dict(label="VSR-Masked",            color="#A54075", marker="v", ls=":",                  dashes=(1, 1.5),          hatch="oo",  mfc="#A54075"),
    "vsr_obs_h":         dict(label="VSR-Observed",          color="#A54075", marker="v", ls="--",                 dashes=(3, 1.5),          hatch="oo",  mfc="white"),
    # Classical & prior neural controllers
    "pcfa":              dict(label="PCFA-Rev",              color="#3D4756", marker="P", ls="--",                 dashes=(7, 2),            hatch="--",  mfc="#3D4756"),
    "syncrev_m":         dict(label="SyncRev-M",             color="#3F6088", marker="8", ls="-.",                 dashes=(3, 2, 1, 2),      hatch="o/",  mfc="#3F6088"),
    "h1_cosy_m":         dict(label="H1-CoSy-M",             color="#8B5261", marker="*", ls="-.",                 dashes=(6, 2, 1, 2, 1, 2), hatch="x.", mfc="#8B5261"),
    # Communication protocols
    "severe":            dict(label="Severe + SoftBayes",    color="#00635D", marker="h", ls="-",                  dashes=(),                hatch="///", mfc="#00635D"),
    "generic":           dict(label="Generic + Severe",      color="#2B84AD", marker="p", ls="--",                 dashes=(4, 2),            hatch="xxx", mfc="#2B84AD"),
    "critical":          dict(label="Hard-Critical",         color="#C75200", marker="X", ls="-.",                 dashes=(7, 2, 1, 2),      hatch="+++", mfc="#C75200"),
    "learned_soft":      dict(label="Learned-Push (Soft)",   color="#81479B", marker=">", ls="-.",                 dashes=(6, 1.5, 2, 1.5),  hatch="OO",  mfc="white"),
    "learned_hard":      dict(label="Learned-Push (Hard)",   color="#81479B", marker=">", ls="-",                  dashes=(),                hatch="OO",  mfc="#81479B"),
    "passive":           dict(label="Passive / Silence",     color="#6B7075", marker="_", ls=":",                  dashes=(1, 2),            hatch="...", mfc="#6B7075"),
    "pribi":             dict(label="Hard-PriBi",            color="#53662D", marker="<", ls=":",                  dashes=(2, 2),            hatch="**",  mfc="#53662D"),
    "voi":               dict(label="VoI + SoftBayes",       color="#875135", marker="d", ls="-.",                 dashes=(4, 1, 1, 1),      hatch="oo.", mfc="#875135"),
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.55,
        "axes.labelcolor": INK,
        "axes.titlesize": 8.5,
        "axes.titlecolor": INK,
        "axes.labelsize": 8.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
    })


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.35, zorder=0)
        ax.set_axisbelow(True)


def add_panel_label(ax, label, x=-0.12, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            color=INK, va="bottom", ha="left")
