"""Build Fig. 6 (Option A): Theorem 3 Soft-Cost Decision Map & Blind 100-Mission Budget/Silence Scaling.

3-panel double-column composite:
  (a) Analytical Theorem 3 detour-wait decision map w_soft^sev(u), w_gen(u), w_soft^short(u)
      separating Detour-Beneficial vs. Hard-Block Backfire regions
  (b) Blind 100-mission Budget Sweep (B in {0, 4, 8, 12, 20}, TGSR-Mixed U 5 seeds, p_sil=0.30)
      comparing symbolic Severe/Generic/VoI/Hard-Critical/PriBi against Learned-Push (Soft & Hard)
  (c) Shared-y Blind 100-mission Silence Sweep (p_sil in {0.0, 0.3, 0.6}, B=8, U 5 seeds)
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


def w_soft_sev(u, age=0.0):
    d = max(0.0, 25.0 - age)
    return np.maximum(d - u, 0.0) + 33.5 * np.exp(-np.maximum(u - d, 0.0) / 20.0)


def w_gen(u):
    return 28.0 * np.exp(-u / 25.0)


def w_soft_short(u):
    return 3.25 * np.exp(-u / 2.5)


def get_desc(stats_data, suite, key_name, key_val, model, proto, metric="time"):
    for d in stats_data["descriptive"]:
        if d["metric"] != metric:
            continue
        g = json.loads(d["group"])
        if g[0] != "comm" or g[1].get("suite") != suite:
            continue
        if key_name is not None and g[1].get(key_name) != key_val:
            continue
        arm = json.loads(d["arm"])
        if arm[0] == model and arm[1] == proto:
            # 1.96 * SE across n=100 blind missions
            se = d["sd"] / np.sqrt(d["n"])
            return d["mean"], 1.96 * se
    return None, None


def main():
    apply_style()
    stats_data = _load_json(EVID / "statistics.json")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 75.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 1.24, 0.90],
                  left=0.064, right=0.988, top=0.810, bottom=0.135, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_b)

    # ==================== (a) Theorem 3 Analytical Decision Map ====================
    style_axes(ax_a, grid_axis="y")
    u = np.linspace(0.0, 62.0, 400)
    y_sev = w_soft_sev(u, age=0.0)
    y_gen = w_gen(u)
    y_shr = w_soft_short(u)

    # Shade beneficial detour below w_soft^sev and Hard-Block backfire above w_soft^sev for u <= 45s (TTL)
    ax_a.fill_between(u, 0.0, y_sev, color="#00635D", alpha=0.10, zorder=1)
    mask_ttl = u <= 45.0
    ax_a.fill_between(u[mask_ttl], y_sev[mask_ttl], 64.0, color="#C75200", alpha=0.11, zorder=1)
    ax_a.axvline(45.0, color="#C75200", lw=0.85, ls=":", zorder=2)

    ax_a.plot(u, y_sev, color=STYLE["severe"]["color"], lw=1.55, ls="-", label=r"$w_{\mathrm{soft}}^{\mathrm{sev}}(u)$ (age 0)", zorder=5)
    ax_a.plot(u, y_gen, color=STYLE["generic"]["color"], lw=1.35, ls="--", label=r"$w_{\mathrm{gen}}(u)$ (dist.-free)", zorder=4)
    ax_a.plot(u, y_shr, color="#0072B2", lw=1.20, ls=":", label=r"$w_{\mathrm{soft}}^{\mathrm{short}}(u)$", zorder=4)

    ax_a.text(21.5, 54.0, "Hard-Block Backfire\n(detours when wait < ΔT)", fontsize=6.1,
              color="#9A3412", ha="center", va="center", fontweight="bold")
    ax_a.text(11.5, 7.2, "Detour Beneficial\n" + r"($\Delta T_{\mathrm{det}} < w_{\mathrm{soft}}$)",
              fontsize=5.8, color="#00635D", ha="center", va="center", fontweight="bold")
    ax_a.text(46.2, 57.5, "TTL 45 s\n(prox.=0)", fontsize=5.6, color="#C75200", ha="left", va="top")

    ax_a.set_xlim(0, 62)
    ax_a.set_ylim(0, 64)
    ax_a.set_xticks([0, 15, 30, 45, 60])
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.set_xlabel(r"Arrival Lag $u = t_{\mathrm{arr}} - t_{\mathrm{obs}}$ (s)")
    ax_a.set_ylabel(r"Detour Margin $\Delta T_{\mathrm{det}}$ / Cost $w(u)$ (s)")
    ax_a.set_title("(a) Thm. 3 Soft-Cost Decision Map", fontsize=7.9, fontweight="bold", loc="left", pad=5)
    ax_a.legend(loc="upper right", bbox_to_anchor=(1.00, 0.72), fontsize=5.9, handlelength=1.6, frameon=True,
                facecolor="white", edgecolor="#E2E8F0", framealpha=0.92)

    # ==================== (b) Blind 100-Mission Budget Sweep (U, 5 seeds) ====================
    style_axes(ax_b, grid_axis="y")
    budgets = [0, 4, 8, 12, 20]
    protos_bc = ["severe", "generic", "voi", "critical", "pribi", "learned_soft", "learned_hard"]

    for proto in protos_bc:
        st = STYLE[proto]
        ys, ses = [], []
        for b in budgets:
            m, ci = get_desc(stats_data, "budget", "budget", b, "tgsr_mixed", proto, "time")
            ys.append(m)
            ses.append(ci / 1.96)
        ys_arr, se_arr = np.asarray(ys), np.asarray(ses)
        lw = 1.65 if proto in ("severe", "learned_hard") else 1.15
        if proto == "severe":
            ax_b.fill_between(budgets, ys_arr - se_arr, ys_arr + se_arr, color=st["color"], alpha=0.14, lw=0, zorder=2)
        ax_b.plot(budgets, ys_arr, color=st["color"], ls=st["ls"], marker=st["marker"],
                  ms=4.0 if proto in ("severe", "learned_hard") else 3.5,
                  mfc=st["mfc"], mec=st["color"], mew=0.75, lw=lw,
                  label=st["label"], zorder=6 if proto == "severe" else (5 if proto == "learned_hard" else 4))

    # Annotate high-budget Learned-Hard crossover transparently
    y_lh20, _ = get_desc(stats_data, "budget", "budget", 20, "tgsr_mixed", "learned_hard", "time")
    ax_b.annotate("B=20 crossover:\n−4.65 s (+6.22 msgs)",
                  xy=(20, y_lh20), xytext=(8.2, 291.0),
                  fontsize=6.0, color=STYLE["learned_hard"]["color"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", fc="#FAF5FF", ec=STYLE["learned_hard"]["color"], lw=0.45),
                  arrowprops=dict(arrowstyle="-|>", color=STYLE["learned_hard"]["color"], lw=0.65, shrinkB=3))

    ax_b.set_xlim(-1.0, 21.5)
    ax_b.set_xticks(budgets)
    ax_b.set_ylim(287.5, 336.0)
    ax_b.set_yticks([290, 300, 310, 320, 330])
    ax_b.set_xlabel(r"Broadcast Budget $B$ (msgs / mission)")
    ax_b.set_ylabel("Blind Makespan (s; band = ±1 SE)")
    ax_b.set_title(r"(b) Budget Scaling ($p_{\mathrm{sil}}=0.30$, U)", fontsize=7.9, fontweight="bold", loc="left", pad=5)

    # ==================== (c) Shared-y Blind 100-Mission Silence Sweep ====================
    style_axes(ax_c, grid_axis="y")
    psils = [0.0, 0.3, 0.6]
    for proto in protos_bc:
        st = STYLE[proto]
        ys, ses = [], []
        for ps in psils:
            m, ci = get_desc(stats_data, "silence", "p_silent", ps, "tgsr_mixed", proto, "time")
            ys.append(m)
            ses.append(ci / 1.96)
        ys_arr, se_arr = np.asarray(ys), np.asarray(ses)
        lw = 1.65 if proto == "severe" else 1.15
        if proto == "severe":
            ax_c.fill_between(psils, ys_arr - se_arr, ys_arr + se_arr, color=st["color"], alpha=0.14, lw=0, zorder=2)
        ax_c.plot(psils, ys_arr, color=st["color"], ls=st["ls"], marker=st["marker"],
                  ms=4.0 if proto == "severe" else 3.5,
                  mfc=st["mfc"], mec=st["color"], mew=0.75, lw=lw, zorder=6 if proto == "severe" else 4)

    ax_c.set_xlim(-0.06, 0.66)
    ax_c.set_xticks(psils)
    ax_c.set_xticklabels(["0.0", "0.3", "0.6"])
    ax_c.set_xlabel(r"Silent-Fault Fraction $p_{\mathrm{sil}}$")
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_c.set_title("(c) Silence Sweep ($B=8$, U)", fontsize=7.9, fontweight="bold", loc="left", pad=5)

    # ==================== UNIFIED TOP LEGEND FOR (b)-(c) ====================
    handles = [
        plt.Line2D([0], [0], color=STYLE[p]["color"], ls=STYLE[p]["ls"], marker=STYLE[p]["marker"],
                   ms=4.2, mfc=STYLE[p]["mfc"], mec=STYLE[p]["color"], mew=0.75, lw=1.3,
                   label=STYLE[p]["label"])
        for p in protos_bc
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.56, 0.995),
               fontsize=6.5, handlelength=1.8, columnspacing=1.0, handletextpad=0.4, frameon=False)

    out_pdf = ROOT / "fig6_softbayes_budget.pdf"
    out_png = ROOT / "fig6_softbayes_budget.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
