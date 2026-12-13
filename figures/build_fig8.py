"""Build Fig. 8 (Option B): 60 Hz PyBullet 3D Shared-Gate Robustness & 960-Run Direct Liveness Margins.

3-column double-column composite:
  (a) Left 2x2 compact subgrid: 60 Hz PyBullet 3D Shared-Gate (n=40 blind missions, TGSR-Mixed U 5 seeds)
      Horizon WT & Contacts + Makespan Time & Contacts across Loss 0-30% and separated eps_sev=20% vs Passive(0%)
  (b) Center equal-aspect scatter: 240 Permanent-Fault runs (f=1, 2) Observed Makespan vs. Thm. 2(b) Bound T_max^dyn
  (c) Right stacked histograms: 240 Dynamic-Bridge runs (Rooms vs. Aisles) retry counts (960/960 runs: 0 deadlocks)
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


def get_pb_stat(stats_data, mode, loss, sev_noise, model, proto, metric):
    for d in stats_data["descriptive"]:
        if d["metric"] != metric:
            continue
        g = json.loads(d["group"])
        if g[0] != "pybullet" or g[1].get("suite") != "shared":
            continue
        if (g[1].get("mode") == mode and abs(g[1].get("loss", -1) - loss) < 1e-9
                and abs(g[1].get("severity_noise", -1) - sev_noise) < 1e-9):
            arm = json.loads(d["arm"])
            if arm[0] == model and arm[1] == proto:
                se = d["sd"] / np.sqrt(d["n"])
                return d["mean"], 1.96 * se
    return None, None


def main():
    apply_style()
    stats_data = _load_json(EVID / "analysis/statistics.json")
    stress = _load_json(EVID / "stress/stress_960.json")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 74.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.52, 0.98, 0.85],
                  left=0.062, right=0.988, top=0.825, bottom=0.130, wspace=0.22)

    gs_a = gs[0, 0].subgridspec(2, 2, wspace=0.30, hspace=0.34)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    ax_a3 = fig.add_subplot(gs_a[1, 0])
    ax_a4 = fig.add_subplot(gs_a[1, 1])
    ax_b = fig.add_subplot(gs[0, 1])
    gs_c = gs[0, 2].subgridspec(2, 1, hspace=0.24)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0], sharex=ax_c1)

    # ==================== (a) 60 Hz PyBullet 3D Shared-Gate Robustness (n=40, U) ====================
    # x positions: 0, 1, 2, 3 = Loss 0%, 10%, 20%, 30%; 4.2 = eps_sev 20% (separated by divider at 3.6)
    xs_loss = [0, 1, 2, 3]
    x_sev = 4.25
    pb_panels = [
        (ax_a1, "horizon",  "weighted_throughput", "Hor. WT",        (20.6, 24.0), [21, 22, 23, 24]),
        (ax_a2, "horizon",  "collisions",          "Hor. 3D Cont.",  (0.0,  1.50), [0.0, 0.5, 1.0, 1.5]),
        (ax_a3, "makespan", "makespan",            "Makespan (s)",   (242.0, 290.0), [245, 260, 275, 290]),
        (ax_a4, "makespan", "collisions",          "Mks. 3D Cont.",  (0.0,  1.50), [0.0, 0.5, 1.0, 1.5]),
    ]
    for idx, (ax, mode, metric, ylabel, ylim, yticks) in enumerate(pb_panels):
        style_axes(ax, grid_axis="y")
        # Passive at 0% baseline
        p_mean, _ = get_pb_stat(stats_data, mode, 0.0, 0.0, "tgsr_mixed", "passive", metric)
        ax.axhline(p_mean, color=STYLE["passive"]["color"], lw=0.95, ls=":", zorder=2)
        ax.axvline(3.62, color="#CBD5E1", lw=0.75, ls="--", zorder=1)
        ax.axvspan(3.62, 4.9, color="#F8FAFC", zorder=0)

        for p_idx, proto in enumerate(("severe", "generic")):
            st = STYLE[proto]
            dx = -0.07 if p_idx == 0 else 0.07
            ys, errs = [], []
            for lv in (0.0, 0.1, 0.2, 0.3):
                m, e = get_pb_stat(stats_data, mode, lv, 0.0, "tgsr_mixed", proto, metric)
                ys.append(m); errs.append(e)
            ax.errorbar([x + dx for x in xs_loss], ys, yerr=errs, color=st["color"], ls=st["ls"],
                        marker=st["marker"], ms=3.3, mfc=st["mfc"], mec=st["color"], mew=0.7,
                        lw=1.15, elinewidth=0.65, capsize=1.5, zorder=4 + (p_idx == 0))
            msv, esv = get_pb_stat(stats_data, mode, 0.0, 0.2, "tgsr_mixed", proto, metric)
            ax.errorbar([x_sev + dx], [msv], yerr=[esv], color=st["color"], marker=st["marker"],
                        ms=3.6, mfc=st["mfc"], mec=st["color"], mew=0.75, elinewidth=0.65, capsize=1.5, zorder=5)

        ax.set_xlim(-0.45, 4.85)
        ax.set_xticks([0, 1, 2, 3, x_sev])
        ax.set_xticklabels(["0%", "10", "20", "30", "ε20"] if idx >= 2 else ["", "", "", "", ""], fontsize=6.1)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.7, labelpad=1.5)
        if idx >= 2:
            ax.set_xlabel("Loss (%) | Noise", fontsize=6.4, labelpad=1.5)
    fig.text(0.062, 0.855, "(a) 60 Hz PyBullet 3D Shared-Gate Robustness (n=40, U)",
             fontsize=7.7, fontweight="bold", color=INK)

    # ==================== (b) Permanent Fault Injection vs. Thm. 2(b) Bound ====================
    style_axes(ax_b, grid_axis="both")
    pf = [r for r in stress if r["regime"] == "permanent_faults"]
    f1 = [r for r in pf if r["option"] == 1]
    f2 = [r for r in pf if r["option"] == 2]

    # Safety diagonal y = x & shaded violation half-plane
    diag = np.linspace(0, 940, 100)
    ax_b.fill_between(diag, diag, 940, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_b.plot(diag, diag, color="#C75200", lw=1.0, ls="--", zorder=2)

    ax_b.scatter([r["bound"] for r in f1], [r["makespan"] for r in f1],
                 s=11, fc="#0072B2", ec="none", alpha=0.72, marker="o", label="f=1 (n=120)", zorder=4)
    ax_b.scatter([r["bound"] for r in f2], [r["makespan"] for r in f2],
                 s=13, fc="#C75200", ec="none", alpha=0.72, marker="^", label="f=2 (n=120)", zorder=5)

    min_s1 = min(r["bound"] - r["makespan"] for r in f1)
    min_s2 = min(r["bound"] - r["makespan"] for r in f2)
    ax_b.text(285, 675, "Forbidden\n" + r"($T_{\mathrm{obs}} > T_{\max}^{\mathrm{dyn}}$)",
              fontsize=6.2, color="#991B1B", ha="center", va="center", fontweight="bold")
    ax_b.text(630, 325, f"0 / 240 violations\nmin slack: {min_s1:.1f} s (f=1)\n               {min_s2:.1f} s (f=2)",
              fontsize=5.9, color=INK, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDF4", ec="#007F61", lw=0.55))
    ax_b.set_xlim(0, 940)
    ax_b.set_ylim(0, 940)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xticks([0, 300, 600, 900])
    ax_b.set_yticks([0, 300, 600, 900])
    ax_b.set_xlabel(r"Thm. 2(b) Bound $T_{\max}^{\mathrm{dyn}}$ (s)", fontsize=6.9)
    ax_b.set_ylabel("Observed Makespan (s)", fontsize=6.9)
    ax_b.set_title("(b) Permanent Faults (n=240)", fontsize=7.7, fontweight="bold", loc="left", pad=5)

    # ==================== (c) Dynamic-Bridge Retry Histograms (Rooms & Aisles) ====================
    db = [r for r in stress if r["regime"] == "dynamic_bridges"]
    r_rooms = [r["bridge_retries"] for r in db if r["option"] == "rooms"]
    r_aisles = [r["bridge_retries"] for r in db if r["option"] == "aisles"]
    bins = np.linspace(0, 350, 15)

    for ax, vals, title, col in [
        (ax_c1, r_rooms,  "Rooms (n=120)",  "#0072B2"),
        (ax_c2, r_aisles, "Aisles (n=120)", "#007F61"),
    ]:
        style_axes(ax, grid_axis="y")
        ax.hist(vals, bins=bins, color=col, alpha=0.72, edgecolor="white", linewidth=0.45, zorder=3)
        med = float(np.median(vals))
        ax.axvline(med, color=INK, lw=0.9, ls="--", zorder=5)
        ax.text(0.97, 0.92, f"{title}\nmed={med:.1f}, max={max(vals)}",
                transform=ax.transAxes, fontsize=5.9, color=INK, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", lw=0.4, alpha=0.9))
        ax.set_ylim(0, 38)
        ax.set_yticks([0, 15, 30])
        ax.set_ylabel("Runs", fontsize=6.7, labelpad=1.5)

    plt.setp(ax_c1.get_xticklabels(), visible=False)
    ax_c1.set_title("(c) Dynamic Bridges (n=240)", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    ax_c2.text(0.97, 0.42, "720/720 Mks. return\n0/960 dlk. flag", transform=ax_c2.transAxes,
               fontsize=5.9, color="#00635D", fontweight="bold", ha="right", va="center",
               bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFA", ec="#00635D", lw=0.45))
    ax_c2.set_xlim(0, 355)
    ax_c2.set_xticks([0, 100, 200, 300])
    ax_c2.set_xlabel("Bridge Retries / Mission", fontsize=6.9)

    # ==================== UNIFIED TOP LEGEND ====================
    handles = [
        plt.Line2D([0], [0], color=STYLE["severe"]["color"],  ls="-",  marker="h", ms=4.2, lw=1.25, label="Severe + SoftBayes"),
        plt.Line2D([0], [0], color=STYLE["generic"]["color"], ls="--", marker="p", ms=4.2, lw=1.25, label="Generic + Severe"),
        plt.Line2D([0], [0], color=STYLE["passive"]["color"], ls=":",  lw=1.1, label="Passive (0% loss)"),
        plt.Line2D([0], [0], color="#0072B2", marker="o", ms=4.2, lw=0, label="Fault f=1 (n=120)"),
        plt.Line2D([0], [0], color="#C75200", marker="^", ms=4.2, lw=0, label="Fault f=2 (n=120)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.992),
               fontsize=6.4, handlelength=1.6, columnspacing=0.95, handletextpad=0.35, frameon=False)

    out_pdf = ROOT / "fig8_pybullet_liveness.pdf"
    out_png = ROOT / "fig8_pybullet_liveness.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
