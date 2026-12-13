"""Build Fig. 5 (Option B): Mechanistic Attention Dilution (Prop. 1) & Zero-Leakage Sparse Scale Transfer.

Row-aligned 3-zone double-column composite:
  (a1-a3) Five-scale row-aligned Full vs. Top-16 (ETA) dumbbells on TGSR-Mixed (U, 5 seeds, Layer 2):
          Illegal-Task Attention Leakage (%), Peak Legal Attention (%), Selected Action Rank
  (b)     Dedicated Validation-Only Sparse Selection Curve (150001..150010, K=16..64, locking ETA K=16)
  (c)     Row-aligned Blind Large-Scale Paired Delta-WT Forest (Top-16 ETA - Full, 95% CI, U / S / H*)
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
EVID = ROOT.parent / "data"

SCALES = [(10, 20), (25, 50), (50, 150), (100, 300), (150, 500)]
SCALE_LABELS = ["10×20", "25×50", "50×150", "100×300", "150×500"]


def load_probe_u(probe_data):
    """Aggregate Layer-2 probe metrics for tgsr_mixed (5 seeds) across 5 scales."""
    out = {}
    for sc in SCALES:
        for iface in ("Full", "Top-K (eta)"):
            recs = [
                r for c in probe_data
                if c["spec"]["model"] == "tgsr_mixed" and (c["spec"]["n"], c["spec"]["m"]) == sc
                for r in c["result"]
                if r["layer"] == 1 and r["interface"] == iface
            ]
            out[(sc, iface)] = dict(
                illegal=100.0 * float(np.mean([r["illegal_mass"] for r in recs])),
                peak=100.0 * float(np.mean([r["max_legal_prob"] for r in recs])),
                rank=float(np.mean([r["selected_action_rank_in_attn"] for r in recs])),
            )
    return out


def load_blind_deltas(stats_data):
    """Extract paired Top-16 (eta) - Full weighted_throughput deltas & 95% CIs."""
    deltas = {}
    for p in stats_data["paired"]:
        if '"blind_scale"' not in p["group"] or p["metric"] != "weighted_throughput":
            continue
        left = json.loads(p["left"])
        right = json.loads(p["right"])
        if left[0] != right[0] or left[0] not in ("tgsr_mixed", "tgsr_mixed_strict", "tgsr_strict_h"):
            continue
        if left[2] == 16 and left[3] == "eta" and right[2] is None and right[3] is None:
            g = json.loads(p["group"])[1]["settings"]
            sc = (g["n_agents"], g["n_tasks"])
            deltas[(left[0], sc)] = (p["mean_delta"], p["ci95"][0], p["ci95"][1], p["wilcoxon"]["p"])
        elif right[2] == 16 and right[3] == "eta" and left[2] is None and left[3] is None:
            g = json.loads(p["group"])[1]["settings"]
            sc = (g["n_agents"], g["n_tasks"])
            deltas[(left[0], sc)] = (-p["mean_delta"], -p["ci95"][1], -p["ci95"][0], p["wilcoxon"]["p"])
    return deltas


def main():
    apply_style()
    probe_data = _load_json(EVID / "analysis/probe_summary.json")
    sel_data = _load_json(EVID / "selected_sparse.json")
    stats_data = _load_json(EVID / "analysis/statistics.json")

    pr = load_probe_u(probe_data)
    deltas = load_blind_deltas(stats_data)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 80.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.56, 1.02, 1.18],
                  left=0.088, right=0.988, top=0.805, bottom=0.130, wspace=0.22)

    gs_a = gs[0, 0].subgridspec(1, 3, wspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)
    ax_a3 = fig.add_subplot(gs_a[0, 2], sharey=ax_a1)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_a1)

    y_pos = np.arange(len(SCALES))  # 0=10x20 (top) .. 4=150x500 (bottom)

    c_full = "#64748B"
    c_topk = STYLE["tgsr_mixed"]["color"]

    # ==================== (a1-a3) 5-Scale Attention Dilution Dumbbells ====================
    panel_specs = [
        (ax_a1, "illegal", "Illegal Leakage (%)", (-2.5, 31.5), [0, 10, 20, 30]),
        (ax_a2, "peak",    "Peak Legal (%)",      (-1.0, 31.5), [0, 10, 20, 30]),
        (ax_a3, "rank",    "Action Rank",         (-4.0, 86.0), [0, 25, 50, 75]),
    ]
    for idx, (ax, key, xlabel, xlim, xticks) in enumerate(panel_specs):
        style_axes(ax, grid_axis="x")
        # Shade pass-through small scales (10x20, 25x50)
        ax.axhspan(-0.45, 1.45, color="#F1F5F9", zorder=0)
        for yi, sc in enumerate(SCALES):
            vf = pr[(sc, "Full")][key]
            vt = pr[(sc, "Top-K (eta)")][key]
            if abs(vt - vf) > 1e-6:
                ax.plot([vf, vt], [yi, yi], color=c_topk, lw=1.35, alpha=0.85, zorder=3)
            ax.scatter([vf], [yi], s=26, fc="white", ec=c_full, lw=1.0, marker="o", zorder=4)
            ax.scatter([vt], [yi], s=28, fc=c_topk, ec=c_topk, lw=0.7, marker="o", zorder=5)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=6.8)
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels(SCALE_LABELS, fontsize=7.0)
            ax.set_ylabel("Problem Scale (N × M)")
            ax.text(0.05, 0.96, "uncropped\n(|legal| ≤ 16)", transform=ax.transAxes,
                    fontsize=5.4, color=MUTED, ha="left", va="top", style="italic")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        # Annotate 150x500 key shift cleanly
        v_f = pr[((150, 500), "Full")][key]
        v_t = pr[((150, 500), "Top-K (eta)")][key]
        if key == "illegal":
            ax.text(v_f, 4.38, f"{v_f:.1f}%", fontsize=5.8, color=c_full, ha="center")
            ax.text(v_t + 1.5, 4.38, "0.0%", fontsize=6.0, color=c_topk, ha="left", fontweight="bold")
        elif key == "peak":
            ax.text(v_t + 1.8, 4.0, f"{v_t:.1f}%", fontsize=6.0, color=c_topk, ha="left", va="center", fontweight="bold")
            ax.text(v_f + 1.0, 4.38, f"{v_f:.1f}%", fontsize=5.8, color=c_full, ha="left")
        elif key == "rank":
            ax.text(v_t, 4.38, f"{v_t:.1f}", fontsize=6.0, color=c_topk, ha="center", fontweight="bold")
            ax.text(v_f, 4.38, f"{v_f:.1f}", fontsize=5.8, color=c_full, ha="center")

    ax_a1.invert_yaxis()
    ax_a1.set_ylim(4.68, -0.55)
    fig.text(0.088, 0.915, "(a) Last-Layer Attention Probe (U, Mission 200201)",
             fontsize=7.8, fontweight="bold", color=INK)

    # Legend for (a) neatly below title (a) and above panels (a1-a3)
    h_a = [
        plt.Line2D([0], [0], color=c_full, marker="o", ms=4.5, mfc="white", mec=c_full, mew=1.0, lw=0, label="Full Interface"),
        plt.Line2D([0], [0], color=c_topk, marker="o", ms=4.5, mfc=c_topk, mec=c_topk, lw=1.2, label="Top-16 (ETA)"),
    ]
    fig.legend(handles=h_a, loc="upper center", bbox_to_anchor=(0.255, 0.895), ncol=2,
               fontsize=6.4, handletextpad=0.3, columnspacing=0.9, frameon=False)

    # ==================== (b) Validation-Only K-Sweep ====================
    style_axes(ax_b, grid_axis="y")
    rank_styles = [
        ("eta",       "ETA (winner)", "#0072B2", "o", "-"),
        ("cosy_gain", "CoSy-gain",    "#007F61", "s", "--"),
        ("cosy_rate", "CoSy-rate",    "#A26700", "D", "-."),
    ]
    ks = [16, 24, 32, 48, 64]
    for rkey, lbl, col, mk, ls in rank_styles:
        vals = [next(c["mean_wt_per_task"] for c in sel_data["candidates"] if c["rank"] == rkey and c["k"] == k) for k in ks]
        ax_b.plot(ks, vals, color=col, ls=ls, marker=mk, ms=4.0, lw=1.35, label=lbl, zorder=4)
    # Star highlight on locked winner K=16, ETA
    w = sel_data["winner"]
    ax_b.scatter([w["k"]], [w["mean_wt_per_task"]], s=70, fc="none", ec="#C75200", lw=1.2, zorder=6)
    ax_b.annotate(f"Locked: K=16 (ETA)\n{w['mean_wt_per_task']:.4f} WT/task",
                  xy=(w["k"], w["mean_wt_per_task"]), xytext=(29, 0.6255),
                  fontsize=6.3, color="#C75200", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#FFF7ED", ec="#C75200", lw=0.5),
                  arrowprops=dict(arrowstyle="-|>", color="#C75200", lw=0.7, shrinkB=4))
    ax_b.set_xticks(ks)
    ax_b.set_xlim(12, 68)
    ax_b.set_ylim(0.570, 0.638)
    ax_b.set_yticks([0.58, 0.60, 0.62])
    ax_b.set_xlabel("Candidate Budget K")
    ax_b.set_ylabel("Validation WT / Task")
    ax_b.set_title("(b) Val. Sparse Selection (n=10)", fontsize=7.8, fontweight="bold", loc="left", pad=22)
    ax_b.legend(loc="lower left", fontsize=6.4, handlelength=1.7, frameon=False)

    # ==================== (c) Row-Aligned Blind Delta-WT Forest ====================
    style_axes(ax_c, grid_axis="x")
    ax_c.axhspan(-0.45, 1.45, color="#F1F5F9", zorder=0)
    ax_c.axvline(0.0, color=ZERO_LINE, lw=0.75, ls="--", zorder=2)

    models_c = [("tgsr_mixed", -0.20), ("tgsr_mixed_strict", 0.0), ("tgsr_strict_h", 0.20)]
    for mkey, off in models_c:
        st = STYLE[mkey]
        for yi, sc in enumerate(SCALES):
            if (mkey, sc) not in deltas:
                continue
            d, lo, hi, pv = deltas[(mkey, sc)]
            ax_c.plot([lo, hi], [yi + off, yi + off], color=st["color"], lw=1.25, zorder=4)
            ax_c.scatter([d], [yi + off], s=24, fc=st["mfc"], ec=st["color"], marker=st["marker"], lw=0.8, zorder=5)
            # Annotate 150x500 huge gains cleanly
            if sc == (150, 500):
                ax_c.text(hi + 1.5, yi + off, f"+{d:.1f}", fontsize=6.0, color=st["color"],
                          va="center", ha="left", fontweight="bold")

    ax_c.set_xlim(-6.5, 56.0)
    ax_c.set_xticks([0, 15, 30, 45])
    ax_c.set_xlabel(r"Blind $\Delta\mathrm{WT}$ (Top-16 ETA $-$ Full, 95% CI)")
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_c.set_title("(c) Blind Scale Transfer (n=30/20)", fontsize=7.8, fontweight="bold", loc="left", pad=22)
    h_c = [
        plt.Line2D([0], [0], color=STYLE[k]["color"], marker=STYLE[k]["marker"], ms=4.2,
                   mfc=STYLE[k]["mfc"], mec=STYLE[k]["color"], lw=1.2,
                   label=k.replace("tgsr_mixed_strict", "S").replace("tgsr_mixed", "U").replace("tgsr_strict_h", "H*"))
        for k, _ in models_c
    ]
    ax_c.legend(handles=h_c, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3,
                fontsize=6.4, handlelength=1.2, columnspacing=0.8, handletextpad=0.3, frameon=False)

    out_pdf = ROOT / "fig5_attention_scale.pdf"
    out_png = ROOT / "fig5_attention_scale.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
