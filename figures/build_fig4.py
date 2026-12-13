"""Build Fig. 4 (Option A): From-Scratch 240-Update Learning & Procrastination Dynamics.

2x2 faceted data-bound Matplotlib figure using unified Okabe-Ito/Nature style tokens:
  (a) Full-scale complete-ready STAY (%) across 10 x 24-update blocks (VSR procrastination vs. TGSR 0.00%)
  (b) Zoomed complete-ready STAY (%) showing Soft-Penalty schedules still leaking 0.32%-5.48% vs. TGSR 0.00%
  (c) rooms12 Horizon specialist validation score (mean +/- SD across seeds)
  (d) mixed20 unified dual-objective validation score for TGSR-Mixed (U) and TGSR-Mixed-Strict (S)
"""
import json
import gzip

def _load_json(path):
    if path.exists():
        return json.loads(path.read_text())
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"Neither {path} nor {gz} found")

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from style_v3 import apply_style, style_axes, STYLE, DOUBLE_COL_IN, MM_TO_IN, INK, MUTED, ZERO_LINE

ROOT = Path(__file__).resolve().parent
EVID = ROOT.parent / "data" / "analysis"


def block_compstay_series(blocks_data, model_name):
    """Return (x_updates, mean_pct, sd_pct, pooled_last24_pct) across seeds."""
    rows = [r for r in blocks_data if r["model"] == model_name]
    # Aggregate by last_update (handles both single-mode 10 blocks and mixed-mode 20 blocks)
    step_list = sorted(set(b["last_update"] for b in rows[0]["blocks"]))
    mat = []
    for r in rows:
        vals = []
        for s in step_list:
            bs = [b for b in r["blocks"] if b["last_update"] == s]
            rs = sum(b["ready_stay"] for b in bs)
            rt = sum(b["ready_turns"] for b in bs)
            vals.append(100.0 * rs / rt if rt else 0.0)
        mat.append(vals)
    arr = np.asarray(mat, dtype=float)
    mean = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    # Exact pooled final 24-update rate across seeds
    rs_all = sum(b["ready_stay"] for r in rows for b in r["blocks"] if b["last_update"] == 240)
    rt_all = sum(b["ready_turns"] for r in rows for b in r["blocks"] if b["last_update"] == 240)
    pooled_last = 100.0 * rs_all / rt_all if rt_all else 0.0
    return np.asarray(step_list, dtype=float), mean, sd, pooled_last


def val_curve_series(curves_data, model_name):
    rows = [r for r in curves_data if r["model"] == model_name]
    steps = [v["step"] for v in rows[0]["validation"]]
    mat = np.asarray([[v["score"] for v in r["validation"]] for r in rows], dtype=float)
    mean = mat.mean(axis=0)
    sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
    return np.asarray(steps, dtype=float), mean, sd


def plot_band(ax, x, y, sd, key, lw=1.25, ms=3.4, alpha_fill=0.14, zorder=4, label_override=None, clip_zero=True):
    st = STYLE[key]
    lbl = label_override if label_override is not None else st["label"]
    if np.any(sd > 0):
        lo = np.maximum(0.0, y - sd) if clip_zero else (y - sd)
        ax.fill_between(x, lo, y + sd,
                        color=st["color"], alpha=alpha_fill, lw=0, zorder=zorder - 1)
    ax.plot(x, y, color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=ms, markerfacecolor=st["mfc"], markeredgecolor=st["color"],
            markeredgewidth=0.75, linewidth=lw, label=lbl, zorder=zorder)


def main():
    apply_style()
    blocks_data = _load_json(EVID / "training_block_summary.json")
    curves_data = _load_json(EVID / "training_curves.json")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 82.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(2, 2, figure=fig, left=0.072, right=0.985, top=0.820, bottom=0.110,
                  wspace=0.22, hspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_c)

    # ==================== (a) Full-Scale compSTAY (%) ====================
    style_axes(ax_a, grid_axis="y")
    for k in ("vsr_masked_h", "vsr_obs_h", "tgsr_strict_h"):
        x, y, sd, _ = block_compstay_series(blocks_data, k)
        plot_band(ax_a, x, y, sd, k, lw=1.3 if k != "tgsr_strict_h" else 1.5, ms=3.3)
    ax_a.set_ylim(-2.5, 72.0)
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.set_ylabel("Complete-Ready STAY (%)")
    ax_a.set_title("(a) Unconstrained Procrastination vs. TGSR", fontsize=8.0, fontweight="bold", loc="left", pad=3)
    plt.setp(ax_a.get_xticklabels(), visible=False)
    # Direct terminal callouts (exact seed-mean matching plotted curves; pooled rates noted in caption)
    _, y_vm, _, _ = block_compstay_series(blocks_data, "vsr_masked_h")
    _, y_vo, _, _ = block_compstay_series(blocks_data, "vsr_obs_h")
    ax_a.text(244, y_vm[-1] + 1.0, f"{y_vm[-1]:.1f}%", fontsize=6.6, color=STYLE["vsr_masked_h"]["color"], va="center", fontweight="bold")
    ax_a.text(244, y_vo[-1] - 0.5, f"{y_vo[-1]:.1f}%", fontsize=6.6, color=STYLE["vsr_obs_h"]["color"], va="center")
    ax_a.text(122, 4.5, "All TGSR variants (U, S, H*): 0.00% exactly", fontsize=6.4,
              color=STYLE["tgsr_strict_h"]["color"], ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.16", fc="#F5F3FF", ec=STYLE["tgsr_strict_h"]["color"], lw=0.45))

    # ==================== (b) Zoomed Soft-Penalty Leakage vs. TGSR ====================
    style_axes(ax_b, grid_axis="y")
    mean_soft = {}
    for k in ("softpen_02_h", "softpen_10_h", "softpen_50_h"):
        x, y, sd, _ = block_compstay_series(blocks_data, k)
        mean_soft[k] = y[-1]
        plot_band(ax_b, x, y, sd, k, lw=1.2, ms=3.3, alpha_fill=0.11)
    # TGSR 0.00% flat invariant track across U, S, H*
    x0, y0, sd0, _ = block_compstay_series(blocks_data, "tgsr_mixed")
    ax_b.plot(x0, y0, color=STYLE["tgsr_mixed"]["color"], lw=1.6, ls="-", zorder=6)
    ax_b.scatter(x0, y0, s=11, color=STYLE["tgsr_mixed"]["color"], marker="o", zorder=7)
    ax_b.set_ylim(-1.6, 36.0)
    ax_b.set_yticks([0, 10, 20, 30])
    ax_b.set_xlim(18, 266)
    ax_b.set_xticks([24, 72, 120, 168, 216, 240])
    ax_b.set_ylabel("Complete-Ready STAY (%)")
    ax_b.set_xlabel("PPO Training Updates (24-Update Seed Mean ± SD)")
    ax_b.set_title("(b) Zoom: Soft-Penalty Leakage vs. Hard TGSR Invariant", fontsize=8.0, fontweight="bold", loc="left", pad=3)
    # Non-overlapping final-block annotations (staggered so arrows never cross text)
    ax_b.annotate(f"λ=0.2: {mean_soft['softpen_02_h']:.2f}%",
                  xy=(240, mean_soft["softpen_02_h"]), xytext=(234, 29.0), ha="center",
                  fontsize=6.3, color=STYLE["softpen_02_h"]["color"], fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=STYLE["softpen_02_h"]["color"], lw=0.55, shrinkB=2))
    ax_b.annotate(f"λ=1.0: {mean_soft['softpen_10_h']:.2f}%",
                  xy=(240, mean_soft["softpen_10_h"]), xytext=(202, 20.5), ha="center",
                  fontsize=6.3, color=STYLE["softpen_10_h"]["color"],
                  arrowprops=dict(arrowstyle="-|>", color=STYLE["softpen_10_h"]["color"], lw=0.55, shrinkB=2))
    ax_b.annotate(f"λ=5.0: {mean_soft['softpen_50_h']:.2f}%",
                  xy=(240, mean_soft["softpen_50_h"]), xytext=(186, 11.8), ha="center",
                  fontsize=6.3, color=STYLE["softpen_50_h"]["color"],
                  arrowprops=dict(arrowstyle="-|>", color=STYLE["softpen_50_h"]["color"], lw=0.55, shrinkB=2))
    ax_b.annotate("TGSR (U, S, H*): 0 / 2.77M train\n& 0 / 46,962 blind STAY (0.00%)",
                  xy=(120, 0.2), xytext=(116, 23.5), ha="center", va="center",
                  fontsize=6.0, color=STYLE["tgsr_mixed"]["color"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec=STYLE["tgsr_mixed"]["color"], lw=0.45),
                  arrowprops=dict(arrowstyle="-|>", color=STYLE["tgsr_mixed"]["color"], lw=0.6, shrinkB=2))

    # ==================== (c) rooms12 Horizon Specialist Validation ====================
    style_axes(ax_c, grid_axis="y")
    for k in ("vsr_masked_h", "vsr_obs_h", "softpen_02_h", "softpen_10_h", "softpen_50_h", "tgsr_strict_h"):
        x, y, sd = val_curve_series(curves_data, k)
        lw = 1.45 if k in ("tgsr_strict_h", "softpen_10_h") else 1.1
        plot_band(ax_c, x, y, sd, k, lw=lw, ms=3.0, alpha_fill=0.10)
    ax_c.set_ylim(0.0, 25.5)
    ax_c.set_yticks([0, 5, 10, 15, 20, 25])
    ax_c.set_ylabel("Validation WT (rooms12)")
    ax_c.set_title("(c) Horizon Specialist Validation Curves (From Scratch)", fontsize=8.0, fontweight="bold", loc="left", pad=3)
    plt.setp(ax_c.get_xticklabels(), visible=False)
    # Note end points cleanly
    _, yh, _ = val_curve_series(curves_data, "tgsr_strict_h")
    _, yvm, _ = val_curve_series(curves_data, "vsr_masked_h")
    ax_c.text(244, yh[-1] + 0.5, f"{yh[-1]:.1f}", fontsize=6.4, color=STYLE["tgsr_strict_h"]["color"], fontweight="bold", va="center")
    ax_c.text(244, yvm[-1] - 0.3, f"{yvm[-1]:.1f}", fontsize=6.4, color=STYLE["vsr_masked_h"]["color"], va="center")

    # ==================== (d) mixed20 Unified Dual-Objective Validation ====================
    style_axes(ax_d, grid_axis="y")
    ax_d.axhline(0.0, color=ZERO_LINE, lw=0.6, ls=":", zorder=1)
    for k in ("tgsr_mixed", "tgsr_mixed_strict"):
        x, y, sd = val_curve_series(curves_data, k)
        plot_band(ax_d, x, y, sd, k, lw=1.45, ms=3.5, alpha_fill=0.16, clip_zero=False)
        # Highlight peak validation step across mean curve
        idx = int(np.argmax(y))
        ax_d.scatter([x[idx]], [y[idx]], s=34, fc="none", ec=STYLE[k]["color"], lw=1.0, zorder=8)
    ax_d.set_xlim(-6, 266)
    ax_d.set_xticks([0, 48, 96, 144, 192, 240])
    ax_d.set_ylim(-0.32, 0.34)
    ax_d.set_yticks([-0.2, 0.0, 0.2])
    ax_d.set_ylabel("Unified Score (mixed20)")
    ax_d.set_xlabel("PPO Training Updates (Validation Every 24 Updates)")
    ax_d.set_title("(d) Unified Dual-Objective Validation (5 Seeds Each)", fontsize=8.0, fontweight="bold", loc="left", pad=3)
    _, yu, _ = val_curve_series(curves_data, "tgsr_mixed")
    _, ys, _ = val_curve_series(curves_data, "tgsr_mixed_strict")
    ax_d.annotate(f"S: {ys[-1]:+.2f}", xy=(240, ys[-1]), xytext=(236, 0.295), ha="right",
                  fontsize=6.3, color=STYLE["tgsr_mixed_strict"]["color"], fontweight="bold", va="center",
                  arrowprops=dict(arrowstyle="-", color=STYLE["tgsr_mixed_strict"]["color"], lw=0.55))
    ax_d.annotate(f"U: {yu[-1]:+.2f}", xy=(240, yu[-1]), xytext=(236, 0.115), ha="right",
                  fontsize=6.3, color=STYLE["tgsr_mixed"]["color"], fontweight="bold", va="center",
                  arrowprops=dict(arrowstyle="-", color=STYLE["tgsr_mixed"]["color"], lw=0.55))

    # ==================== UNIFIED TOP LEGEND ====================
    legend_keys = [
        "tgsr_mixed", "tgsr_mixed_strict", "tgsr_strict_h",
        "softpen_02_h", "softpen_10_h", "softpen_50_h",
        "vsr_masked_h", "vsr_obs_h",
    ]
    handles = [
        plt.Line2D([0], [0], color=STYLE[k]["color"], ls=STYLE[k]["ls"], marker=STYLE[k]["marker"],
                   ms=4.0, mfc=STYLE[k]["mfc"], mec=STYLE[k]["color"], mew=0.75, lw=1.25,
                   label=STYLE[k]["label"])
        for k in legend_keys
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.515, 0.992),
               fontsize=6.6, handlelength=1.8, columnspacing=1.05, handletextpad=0.4, labelspacing=0.35, frameon=False)

    out_pdf = ROOT / "fig4_training_reserve.pdf"
    out_png = ROOT / "fig4_training_reserve.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
