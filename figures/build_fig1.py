"""Build Fig. 1 (Option B): 3D Multi-Robot Tight Rendezvous & Corridor Hazard Scenario.

Composes pixel-accurate vector trajectories, skill callouts, wireless Severe-Only Push
ripples, and Hard-Block vs. SoftBayes same-camera doorway contrasts directly onto our
local Blender 5.2 orthographic isometric renders.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image

from style_v3 import apply_style, DOUBLE_COL_IN, MM_TO_IN, INK, MUTED

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets_blender"


def load_rgba_on_white(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))


def to_px(uv, w, h):
    # Blender world_to_camera_view returns (u in [0,1] left->right, v in [0,1] bottom->top)
    return uv[0] * w, (1.0 - uv[1]) * h


def draw_path(ax, pts, color, lw=1.25, ls="-", alpha=0.95, arrow=True, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder, solid_capstyle="round")
    if arrow and len(pts) >= 2:
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                            color=color, lw=lw, alpha=alpha, shrinkA=0, shrinkB=2),
            zorder=zorder + 1,
        )


def add_tag(ax, xy, text, xytext_px=None, dx=0, dy=0, color=INK, bg="white", edge="#CBD5E1", fs=6.4, ha="center", va="center"):
    target_xy = xytext_px if xytext_px is not None else (xy[0] + dx, xy[1] + dy)
    ax.annotate(
        text, xy=xy, xytext=target_xy,
        fontsize=fs, color=color, fontweight="normal", ha=ha, va=va,
        bbox=dict(boxstyle="round,pad=0.20", fc=bg, ec=edge, lw=0.55, alpha=0.96),
        arrowprops=dict(arrowstyle="-", color=edge, lw=0.55, shrinkA=1, shrinkB=2) if (xytext_px is not None or dx or dy) else None,
        zorder=10,
    )


def add_ripples(ax, center, color="#00635D", radii=(38, 66, 94)):
    for idx, r in enumerate(radii):
        arc = mpatches.Arc(
            center, 2 * r, 1.35 * r, angle=0, theta1=125, theta2=235,
            color=color, lw=1.1 - 0.15 * idx, ls="-", alpha=0.90 - 0.18 * idx, zorder=7,
        )
        ax.add_patch(arc)


def main():
    apply_style()
    cams = json.loads((ASSETS / "blender_cameras.json").read_text())
    im_rooms = load_rgba_on_white(ASSETS / "blender_rooms_main.png")
    im_aisles = load_rgba_on_white(ASSETS / "blender_aisles_inset.png")
    im_door = load_rgba_on_white(ASSETS / "blender_doorway_closeup.png")

    # Double-column 183.5 mm x 82.0 mm (generous bottom breathing room above shared legend)
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 82.0 * MM_TO_IN), dpi=600)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.62, 1.0], height_ratios=[1.0, 1.0],
                  left=0.010, right=0.992, top=0.948, bottom=0.140, wspace=0.035, hspace=0.095)

    # Left spans top ~72% (Rooms) + bottom ~28% (Aisles + gamma=0 bimodal glyph)
    gs_left = gs[:, 0].subgridspec(2, 1, height_ratios=[2.45, 1.0], hspace=0.09)
    ax_main = fig.add_subplot(gs_left[0, 0])
    gs_bot = gs_left[1, 0].subgridspec(1, 2, width_ratios=[1.20, 1.05], wspace=0.08)
    ax_aisles = fig.add_subplot(gs_bot[0, 0])
    ax_bimodal = fig.add_subplot(gs_bot[0, 1])

    ax_hb = fig.add_subplot(gs[0, 1])
    ax_sb = fig.add_subplot(gs[1, 1])

    # ==================== (a) MAIN ROOMS 3D CUTAWAY ====================
    H, W = im_rooms.shape[:2]
    ax_main.imshow(im_rooms)
    # Full white perimeter margins for zero-overlap callout placement
    ax_main.set_xlim(W * 0.01, W * 0.99)
    ax_main.set_ylim(H * 0.97, H * 0.01)
    ax_main.axis("off")
    ax_main.set_title("(a) Multi-Room Tight Rendezvous & Dual Hazards (Conceptual Schematic)",
                      fontsize=8.2, fontweight="bold", loc="left", pad=3, color=INK)

    p = {k: to_px(v, W, H) for k, v in cams["rooms_main"].items()}
    # Draw R3 -> T1 arrival & R4 -> T2 private delay leg
    draw_path(ax_main, [p["R3_0"], p["R3_1"]], color="#007F61", lw=1.15, ls="-", arrow=True)
    draw_path(ax_main, [p["R4_0"], p["R4_1"]], color="#A26700", lw=1.15, ls=":", arrow=True)
    # Wireless Severe-Only Push ripples from R1 toward approaching teammate R2
    add_ripples(ax_main, p["R1"], color="#00635D", radii=(55, 95, 135))

    # Place every callout cleanly in open perimeter whitespace (zero box/robot overlap)
    add_tag(ax_main, p["R1"], "R1 (Skill A)\nHits gate, Push",
            xytext_px=to_px((0.26, 0.90), W, H), color="#0072B2", edge="#0072B2", fs=6.3)
    add_tag(ax_main, p["R2"], "R2 (Skill B)\nReceives alert",
            xytext_px=to_px((0.11, 0.72), W, H), color="#007F61", edge="#007F61", fs=6.3)
    add_tag(ax_main, p["R5"], "R5 (Skill A)\nTGSR reserve",
            xytext_px=to_px((0.13, 0.25), W, H), color="#0072B2", edge="#0072B2", fs=6.3)
    add_tag(ax_main, p["Gate1"], r"Jammed Gate $g$" + "\n" + r"($\gamma=1$, severe)",
            xytext_px=to_px((0.58, 0.90), W, H), color="#B45309", bg="#FFFBEB", edge="#D97706", fs=6.3)
    add_tag(ax_main, p["T1"], "Task T1\nNeeds A+B",
            xytext_px=to_px((0.79, 0.76), W, H), color=INK, edge="#475569", fs=6.3)
    add_tag(ax_main, p["R4"], "R4 (Skill C)\n" + r"Private delay ($\gamma=0$)",
            xytext_px=to_px((0.905, 0.43), W, H), color="#A26700", bg="#FEFCE8", edge="#A26700", fs=6.1)
    add_tag(ax_main, p["T2"], "Task T2\nNeeds B+C",
            xytext_px=to_px((0.43, 0.14), W, H), color=INK, edge="#475569", fs=6.3)
    for sp in ("top", "right", "bottom", "left"):
        ax_main.spines[sp].set_visible(True)
        ax_main.spines[sp].set_edgecolor("#CBD5E1")
        ax_main.spines[sp].set_linewidth(0.5)

    # ==================== (b1) AISLES LAYOUT INSET ====================
    Ha, Wa = im_aisles.shape[:2]
    ax_aisles.imshow(im_aisles)
    ax_aisles.set_xlim(Wa * 0.10, Wa * 0.90)
    ax_aisles.set_ylim(Ha * 0.95, Ha * 0.12)
    ax_aisles.axis("off")
    ax_aisles.text(0.02, 0.96, "(b) Low-Redundancy Aisles", transform=ax_aisles.transAxes,
                   fontsize=7.0, fontweight="bold", color=INK, va="top",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    pa = {k: to_px(v, Wa, Ha) for k, v in cams["aisles_inset"].items()}
    add_tag(ax_aisles, pa["AisleGate"], "Bottleneck gate",
            xytext_px=to_px((0.73, 0.56), Wa, Ha), color="#B45309", bg="#FFFBEB", edge="#D97706", fs=5.9)

    # ==================== (b2) BIMODAL DELAY LAW (gamma=0 / gamma=1) ====================
    ax_bimodal.set_facecolor("#FAFBFD")
    x = np.linspace(0, 62, 300)
    # Shifted bimodal exponential density (short Exp(1/2.5) + severe 25 + Exp(1/20))
    y_s = 0.65 * (1.0 / 2.5) * np.exp(-x / 2.5)
    y_l = np.where(x >= 25.0, 0.35 * (1.0 / 20.0) * np.exp(-(x - 25.0) / 20.0), 0.0)
    ax_bimodal.fill_between(x, 0, y_s, color="#0072B2", alpha=0.22)
    ax_bimodal.plot(x, y_s, color="#0072B2", lw=1.05, label="Short (z=S)")
    ax_bimodal.fill_between(x, 0, y_l * 6.5, color="#C75200", alpha=0.24)
    ax_bimodal.plot(x, y_l * 6.5, color="#C75200", lw=1.05, label="Severe (z=L)")
    ax_bimodal.axvline(25.0, color="#C75200", lw=0.6, ls="--")
    ax_bimodal.text(26.5, 0.185, r"$\Delta_{\min}=25\,$s", fontsize=6.0, color="#C75200", va="top")
    ax_bimodal.text(6.5, 0.215, "Short\n(2.5 s)", fontsize=5.8, color="#0072B2", va="top")
    ax_bimodal.text(37.5, 0.122, "Severe tail\n(45 s mean, ×6.5)", fontsize=5.6, color="#C75200", va="top")
    ax_bimodal.set_xlim(0, 62)
    ax_bimodal.set_ylim(0, 0.29)
    ax_bimodal.set_yticks([])
    ax_bimodal.set_xticks([0, 25, 50])
    ax_bimodal.tick_params(axis="x", labelsize=6.0, pad=1.5)
    ax_bimodal.set_xlabel("Delay / Closure Duration (s)", fontsize=6.4, labelpad=1.5)
    ax_bimodal.text(0.97, 0.94, "Bimodal Law Eq. (2)", transform=ax_bimodal.transAxes,
                    fontsize=6.4, fontweight="bold", color=INK, va="top", ha="right")

    # ==================== (c) SAME-CAMERA DOORWAY CONTRAST ====================
    Hd, Wd = im_door.shape[:2]
    pd = {k: to_px(v, Wd, Hd) for k, v in cams["doorway_closeup"].items()}

    # --- Top-right: Hard-Block Detour Backfire ---
    ax_hb.imshow(im_door)
    # Crop right edge at 0.90 to remove partial R4 robot sliver
    ax_hb.set_xlim(Wd * 0.03, Wd * 0.90)
    ax_hb.set_ylim(Hd * 0.96, Hd * 0.03)
    ax_hb.axis("off")
    ax_hb.set_title(r"(c1) Hard-Block: Forced Detour ($\Delta T_{\mathrm{det}} > w_{\mathrm{soft}}(u)$)",
                    fontsize=7.3, fontweight="bold", loc="left", pad=2, color="#C75200")
    # Ghost SoftBayes path faintly + bold charcoal dashed detour via north gap
    draw_path(ax_hb, [pd["SB_0"], pd["SB_1"], pd["SB_2"], pd["SB_3"]], color="#CBD5E1", lw=0.9, ls=":", alpha=0.8, arrow=False)
    draw_path(ax_hb, [pd["HN_0"], pd["HN_1"], pd["HN_2"], pd["HN_3"], pd["HN_4"]], color="#3D4756", lw=1.55, ls="--", arrow=True)
    # Red X over blocked doorway
    gx, gy = pd["Gate1_mid"]
    ax_hb.plot([gx - 38, gx + 38], [gy - 28, gy + 28], color="#C75200", lw=1.8, zorder=9)
    ax_hb.plot([gx - 38, gx + 38], [gy + 28, gy - 28], color="#C75200", lw=1.8, zorder=9)
    add_tag(ax_hb, pd["HN_2"], "Long bypass backfire\n(fixed TTL deletes gate)",
            xytext_px=to_px((0.72, 0.85), Wd, Hd), color="#3D4756", bg="#F8FAFC", edge="#3D4756", fs=6.0)
    add_tag(ax_hb, pd["R2"], "R2", xytext_px=to_px((0.12, 0.38), Wd, Hd), color="#007F61", edge="#007F61", fs=6.1)
    add_tag(ax_hb, pd["T1"], "T1", xytext_px=to_px((0.73, 0.16), Wd, Hd), color=INK, edge="#475569", fs=6.1)

    # --- Bottom-right: SoftBayes Expected-Wait + Severe-Only Push ---
    ax_sb.imshow(im_door)
    ax_sb.set_xlim(Wd * 0.03, Wd * 0.90)
    ax_sb.set_ylim(Hd * 0.96, Hd * 0.03)
    ax_sb.axis("off")
    ax_sb.set_title(r"(c2) SoftBayes + Severe Push: Smooth Cost $w_{\mathrm{soft}}(u)$",
                    fontsize=7.3, fontweight="bold", loc="left", pad=2, color="#00635D")
    # Ghost detour faintly + bold teal solid wait-and-cross path
    draw_path(ax_sb, [pd["HN_0"], pd["HN_1"], pd["HN_2"], pd["HN_3"], pd["HN_4"]], color="#CBD5E1", lw=0.9, ls="--", alpha=0.8, arrow=False)
    draw_path(ax_sb, [pd["SB_0"], pd["SB_1"], pd["SB_2"], pd["SB_3"]], color="#00635D", lw=1.65, ls="-", arrow=True)
    add_ripples(ax_sb, pd["R1"], color="#00635D", radii=(48, 82, 116))
    # Pause glyph at SB_1
    px, py = pd["SB_1"]
    ax_sb.scatter([px], [py], s=42, fc="white", ec="#00635D", lw=1.2, zorder=9)
    add_tag(ax_sb, pd["SB_1"], "Wait at gate & cross\n" + r"(saves $\Delta T_{\mathrm{det}} - w_{\mathrm{soft}}$)",
            xytext_px=to_px((0.23, 0.18), Wd, Hd), color="#00635D", bg="#F0FDFA", edge="#00635D", fs=6.0)
    add_tag(ax_sb, pd["R1"], "Severe Push\n(radio-silent muted)",
            xytext_px=to_px((0.61, 0.78), Wd, Hd), color="#00635D", bg="#F0FDFA", edge="#00635D", fs=6.0)

    # ==================== SHARED COMPACT BOTTOM LEGEND ====================
    handles = [
        mpatches.Patch(fc="#0072B2", ec=INK, lw=0.4, label="Skill A Robot / Slot"),
        mpatches.Patch(fc="#007F61", ec=INK, lw=0.4, label="Skill B Robot / Slot"),
        mpatches.Patch(fc="#A26700", ec=INK, lw=0.4, label=r"Skill C / Private Delay ($\gamma=0$)"),
        mpatches.Patch(fc="#D97706", alpha=0.7, ec="#B45309", lw=0.5, label=r"Closed Gate ($\gamma=1$)"),
        plt.Line2D([0], [0], color="#3D4756", lw=1.4, ls="--", label="Hard-Block Detour"),
        plt.Line2D([0], [0], color="#00635D", lw=1.5, ls="-", label="SoftBayes Wait & Severe Push"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.008),
               fontsize=6.4, handlelength=1.5, columnspacing=0.9, handletextpad=0.38, frameon=False)

    out_pdf = ROOT / "fig1_scenario.pdf"
    out_png = ROOT / "fig1_scenario.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
