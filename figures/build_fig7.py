"""Build Fig. 7 (Option A): Topological Payload Asymmetry & Perception/Channel Robustness (n=100 Blind).

Left forest + Right 2x2 paired robustness grid:
  (a) 5-controller paired payload forest under Severe+SoftBayes: Gate-ID-only - Full vs. ETA-only - Full (95% CI)
  (b1, b2) Imperfect severity sensing (eps_sev = 0-30%): paired Delta-Time & Delta-Contacts vs. 0% (U & S)
  (c1, c2) Packet-loss degradation (p_loss = 0-40%): paired Delta-Time & Delta-Contacts vs. 0% (U & S)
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


def find_pair(paired, variable, model, proto, val, metric):
    for r in paired:
        if (r["stage"] == "comm" and r["variable"] == variable and r["model"] == model
                and r["protocol"] == proto and r["value"] == val and r["metric"] == metric):
            return r["mean_delta"], r["ci95"][0], r["ci95"][1]
    return None


def main():
    apply_style()
    paired = _load_json(EVID / "sweep_summary.json")["paired"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 78.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.06, 1.52],
                  left=0.128, right=0.988, top=0.840, bottom=0.120, wspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0])
    gs_r = gs[0, 1].subgridspec(2, 2, wspace=0.26, hspace=0.40)
    ax_b1 = fig.add_subplot(gs_r[0, 0])
    ax_b2 = fig.add_subplot(gs_r[0, 1])
    ax_c1 = fig.add_subplot(gs_r[1, 0])
    ax_c2 = fig.add_subplot(gs_r[1, 1])

    # ==================== (a) 5-Controller Paired Payload Forest ====================
    style_axes(ax_a, grid_axis="x")
    ax_a.axvline(0.0, color=ZERO_LINE, lw=0.75, ls="--", zorder=2)

    ctrls = [
        ("tgsr_mixed_strict", "TGSR-Strict (S)"),
        ("tgsr_mixed",        "TGSR-Mixed (U)"),
        ("syncrev_m",         "SyncRev-M"),
        ("h1_cosy_m",         "H1-CoSy-M"),
        ("pcfa",              "PCFA-Rev"),
    ]
    y_pos = np.arange(len(ctrls))
    c_gate = STYLE["severe"]["color"]
    c_eta = STYLE["critical"]["color"]

    for yi, (mkey, _) in enumerate(ctrls):
        dg, log, hig = find_pair(paired, "payload", mkey, "severe", "gate", "time")
        de, loe, hie = find_pair(paired, "payload", mkey, "severe", "eta", "time")
        ax_a.plot([log, hig], [yi - 0.14, yi - 0.14], color=c_gate, lw=1.45, zorder=4)
        ax_a.scatter([dg], [yi - 0.14], s=30, fc=c_gate, ec=c_gate, marker="o", zorder=5)
        ax_a.plot([loe, hie], [yi + 0.14, yi + 0.14], color=c_eta, lw=1.45, zorder=4)
        ax_a.scatter([de], [yi + 0.14], s=30, fc=c_eta, ec=c_eta, marker="D", zorder=5)
        ax_a.text(hie + 1.0, yi + 0.14, f"+{de:.1f}", fontsize=6.0, color=c_eta, va="center", ha="left", fontweight="bold")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([c[1] for c in ctrls], fontsize=6.9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-11.5, 47.0)
    ax_a.set_xticks([-10, 0, 10, 20, 30, 40])
    ax_a.set_xlabel(r"Paired $\Delta$Time vs. Full Payload (s, 95% CI)")
    ax_a.set_title("(a) Payload Asymmetry (Severe+SoftBayes)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    ax_a.text(0.0, 4.55, "Gate-ID ≈ Full", fontsize=6.0, color=c_gate, ha="center", fontweight="bold")
    ax_a.text(28.0, 4.55, "ETA-only collapses", fontsize=6.0, color=c_eta, ha="center", fontweight="bold")
    ax_a.set_ylim(4.85, -0.55)

    # ==================== (b1-b2) Severity Noise 0-30% ====================
    eps_vals = [0.0, 0.1, 0.2, 0.3]
    eps_pct = [0, 10, 20, 30]
    series_spec = [
        ("tgsr_mixed",        "severe",  "U · Severe",  STYLE["tgsr_mixed"]["color"],        "o", "-",  STYLE["tgsr_mixed"]["color"]),
        ("tgsr_mixed_strict", "severe",  "S · Severe",  STYLE["tgsr_mixed_strict"]["color"], "s", "--", STYLE["tgsr_mixed_strict"]["color"]),
        ("tgsr_mixed",        "generic", "U · Generic", STYLE["generic"]["color"],           "p", ":",  "white"),
    ]

    for ax, metric, ylabel, ylim, yticks, title in [
        (ax_b1, "time",       r"$\Delta$Time vs. 0% (s)", (-2.0, 18.5), [0, 5, 10, 15], "(b1) Severity Noise: Time"),
        (ax_b2, "collisions", r"$\Delta$Contacts vs. 0%", (-0.7, 2.5),  [0, 1, 2],      "(b2) Severity Noise: Contacts"),
    ]:
        style_axes(ax, grid_axis="y")
        ax.axhline(0.0, color=ZERO_LINE, lw=0.65, ls="--", zorder=1)
        for idx, (mkey, pkey, lbl, col, mk, ls, mfc) in enumerate(series_spec):
            xs = [x + (idx - 1) * 0.6 for x in eps_pct]
            ys, los, his = [0.0], [0.0], [0.0]
            for ev in eps_vals[1:]:
                d, lo, hi = find_pair(paired, "severity_noise", mkey, pkey, ev, metric)
                ys.append(d); los.append(d - lo); his.append(hi - d)
            ax.errorbar(xs, ys, yerr=[los, his], color=col, ls=ls, marker=mk, ms=3.5,
                        mfc=mfc, mec=col, mew=0.75, lw=1.2, elinewidth=0.7, capsize=1.6, zorder=4 + (idx == 0))
        ax.set_xlim(-2.5, 33.5)
        ax.set_xticks(eps_pct)
        ax.set_xticklabels(["0%", "10%", "20%", "30%"], fontsize=6.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.9)
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left", pad=3)
    ax_b1.text(0.5, 17.5, "Still −14.8 s\nvs. Passive", fontsize=5.8, color=STYLE["tgsr_mixed_strict"]["color"],
               ha="left", va="top", bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDF4", ec="#86EFAC", lw=0.45))

    # ==================== (c1-c2) Packet Loss 0-40% ====================
    loss_vals = [0.0, 0.1, 0.2, 0.3, 0.4]
    loss_pct = [0, 10, 20, 30, 40]
    for ax, metric, ylabel, ylim, yticks, title in [
        (ax_c1, "time",       r"$\Delta$Time vs. 0% (s)", (-2.6, 18.5), [0, 5, 10, 15], "(c1) Packet Loss: Time"),
        (ax_c2, "collisions", r"$\Delta$Contacts vs. 0%", (-0.6, 7.6),  [0, 2, 4, 6],   "(c2) Packet Loss: Contacts"),
    ]:
        style_axes(ax, grid_axis="y")
        ax.axhline(0.0, color=ZERO_LINE, lw=0.65, ls="--", zorder=1)
        for idx, (mkey, pkey, lbl, col, mk, ls, mfc) in enumerate(series_spec):
            xs = [x + (idx - 1) * 0.8 for x in loss_pct]
            ys, los, his = [0.0], [0.0], [0.0]
            for lv in loss_vals[1:]:
                d, lo, hi = find_pair(paired, "packet_loss", mkey, pkey, lv, metric)
                ys.append(d); los.append(d - lo); his.append(hi - d)
            ax.errorbar(xs, ys, yerr=[los, his], color=col, ls=ls, marker=mk, ms=3.5,
                        mfc=mfc, mec=col, mew=0.75, lw=1.2, elinewidth=0.7, capsize=1.6, zorder=4 + (idx == 0))
        ax.set_xlim(-3.0, 44.0)
        ax.set_xticks(loss_pct)
        ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%"], fontsize=6.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.9)
        ax.set_xlabel("Impairment Rate (%)", fontsize=6.9)
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left", pad=3)
    ax_c1.text(0.5, 17.5, "Still −14.5 s\nvs. Passive", fontsize=5.8, color=STYLE["tgsr_mixed_strict"]["color"],
               ha="left", va="top", bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDF4", ec="#86EFAC", lw=0.45))

    # ==================== UNIFIED TOP LEGEND ====================
    handles = [
        plt.Line2D([0], [0], color=c_gate, marker="o", ms=4.5, lw=1.4, label="Gate-ID only − Full"),
        plt.Line2D([0], [0], color=c_eta,  marker="D", ms=4.5, lw=1.4, label="ETA only − Full"),
        plt.Line2D([0], [0], color=STYLE["tgsr_mixed"]["color"],        marker="o", ms=4.0, ls="-",  lw=1.2, label="U · Severe+SoftBayes"),
        plt.Line2D([0], [0], color=STYLE["tgsr_mixed_strict"]["color"], marker="s", ms=4.0, ls="--", lw=1.2, label="S · Severe+SoftBayes"),
        plt.Line2D([0], [0], color=STYLE["generic"]["color"],           marker="p", ms=4.0, ls=":",  mfc="white", lw=1.2, label="U · Generic+Severe"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.992),
               fontsize=6.4, handlelength=1.6, columnspacing=0.9, handletextpad=0.35, frameon=False)

    out_pdf = ROOT / "fig7_payload_robustness.pdf"
    out_png = ROOT / "fig7_payload_robustness.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
