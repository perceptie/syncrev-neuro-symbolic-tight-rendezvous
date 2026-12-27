"""Paired mission and crossed mission x seed analysis for Path B diagnostics.

Bootstrap settings use 100,000 multinomial draws, seed 271828 for
missions and seed 314159 for matched training-seed columns.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


@lru_cache(None)
def weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(271828)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=100000).astype(float)


def ci(delta) -> list[float]:
    d = np.asarray(delta, dtype=float)
    w = weights(len(d))
    lo, hi = np.percentile((w @ d) / len(d), [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def crossed_ci(mat: np.ndarray) -> list[float]:
    assert mat.ndim == 2 and np.isfinite(mat).all()
    n, k = mat.shape
    seeds = np.random.default_rng(314159).multinomial(k, np.ones(k) / k, size=100000)
    draws = ((weights(n) @ mat) * seeds).sum(axis=1) / (n * k)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(mat.mean()), float(lo), float(hi)]


def summarize_mat(mat: np.ndarray) -> dict:
    """mat shape (n_missions, n_seeds) or (n_missions, 1)."""
    m_means = mat.mean(axis=1)
    mc = ci(m_means)
    out = dict(
        mean=round(mc[0], 4),
        mission_ci=[round(mc[1], 4), round(mc[2], 4)],
        n_missions=int(mat.shape[0]),
        neg_missions=int((m_means < -1e-12).sum()),
        eq_missions=int((np.abs(m_means) <= 1e-12).sum()),
        pos_missions=int((m_means > 1e-12).sum()),
        mission_min=round(float(m_means.min()), 3),
        mission_med=round(float(np.median(m_means)), 3),
        mission_max=round(float(m_means.max()), 3),
    )
    if mat.shape[1] > 1:
        cc = crossed_ci(mat)
        s_means = mat.mean(axis=0)
        out["crossed_ci"] = [round(cc[1], 4), round(cc[2], 4)]
        out["seed_means"] = [round(float(x), 3) for x in s_means]
        out["neg_seeds"] = int((s_means < -1e-12).sum())
        out["pos_seeds"] = int((s_means > 1e-12).sum())
    return out


def piv(df: pd.DataFrame, col: str) -> np.ndarray:
    p = df.pivot(index="mission", columns="train", values=col).sort_index()
    assert list(p.columns) == [11, 22, 33, 44, 55]
    return p.to_numpy(dtype=float)


def piv_det(df: pd.DataFrame, col: str) -> np.ndarray:
    s = df.set_index("mission")[col].sort_index()
    return s.to_numpy(dtype=float)[:, None]


def analyze_b1(v5: pd.DataFrame) -> dict:
    path = HERE / "path_b1_core.csv.gz"
    if not path.exists():
        return {"status": "missing"}
    b1 = pd.read_csv(path)
    core = v5[v5["stage"] == "core"]
    res: dict = {}

    # 1. Exact parity check
    par = b1[b1["arm"] == "parity_B8"]
    ref = core[(core["suite"] == "standard") & (core["mode"] == "makespan") & (core["family"] == "MA-AT")]
    m_par = par.merge(ref, on=["model", "train", "p", "mission"], suffixes=("_new", "_v5"), validate="1:1")
    assert len(m_par) == len(par)
    max_dt = float(np.max(np.abs(m_par["time_new"] - m_par["time_v5"])))
    max_dawt = float(np.max(np.abs(m_par["awt_new"] - m_par["awt_v5"])))
    max_dsent = int(np.max(np.abs(m_par["sent_new"] - m_par["sent_v5"])))
    res["parity"] = dict(rows=len(m_par), max_abs_time=max_dt, max_abs_awt=max_dawt, max_abs_sent=max_dsent)

    # Helper to fetch 50x5 matrices for MA-AT Return at p=0 and p=0.45
    def get_mat(source: str, label: str, p_val: float, col: str = "time", suite: str = "standard", mode: str = "makespan") -> np.ndarray:
        if source == "v5":
            sub = core[(core["suite"] == suite) & (core["mode"] == mode) & (core["family"] == "MA-AT") & (core["p"] == p_val) & (core["model"] == label)]
            return piv_det(sub, col) if label == "pcfa" else piv(sub, col)
        sub = b1[(b1["suite"] == suite) & (b1["mode"] == mode) & (b1["p"] == p_val) & (b1["arm"] == label)]
        return piv(sub, col)

    # 2. Query attribution: reversal vs PCFA at B=8 (reference) vs B=0 (B1)
    pcfa0 = get_mat("v5", "pcfa", 0.0)
    pcfa45 = get_mat("v5", "pcfa", 0.45)
    pcfa65 = get_mat("v5", "pcfa", 0.65, suite="hard_shift")
    res["pcfa_means"] = {"p0": round(float(pcfa0.mean()), 4), "p45": round(float(pcfa45.mean()), 4), "shift65": round(float(pcfa65.mean()), 4)}

    rev = {}
    for name, src, lbl in [
        ("S_strict_B8", "v5", "tgsr_mixed_strict"),
        ("S_strict_B0", "b1", "S_strict_B0"),
        ("U_soft_B8", "v5", "tgsr_mixed"),
        ("U_soft_B0", "b1", "U_soft_B0"),
        ("H1_B8", "v5", "h1_cosy_m"),
        ("H1_B0", "b1", "H1_B0"),
        ("Base_B8", "v5", "syncrev_m"),
        ("Base_B0", "b1", "Base_B0"),
        ("S_soft_B8", "b1", "S_soft_B8"),
        ("S_soft_B0", "b1", "S_soft_B0"),
        ("U_strict_B8", "b1", "U_strict_B8"),
        ("U_strict_B0", "b1", "U_strict_B0"),
    ]:
        a0 = get_mat(src, lbl, 0.0)
        a45 = get_mat(src, lbl, 0.45)
        g0 = a0 - pcfa0
        g45 = a45 - pcfa45
        d = g45 - g0
        entry = dict(
            mean_p0=round(float(a0.mean()), 3),
            mean_p45=round(float(a45.mean()), 3),
            gap_p0=summarize_mat(g0),
            gap_p45=summarize_mat(g45),
            reversal_D=summarize_mat(d),
        )
        # Shift if available
        if lbl in ("tgsr_mixed_strict", "tgsr_mixed", "h1_cosy_m", "syncrev_m", "S_strict_B0", "U_soft_B0", "H1_B0", "Base_B0", "S_soft_B8", "U_strict_B8"):
            a65 = get_mat(src, lbl, 0.65, suite="hard_shift")
            s65 = get_mat(src, lbl, 0.65, col="success", suite="hard_shift")
            entry["mean_shift65"] = round(float(a65.mean()), 3)
            entry["return_shift65_pct"] = round(float(100.0 * s65.mean()), 2)
            entry["gap_shift65"] = summarize_mat(a65 - pcfa65)
        rev[name] = entry
    res["vs_pcfa"] = rev

    # Direct query value (B=8 minus B=0, and B=8 minus B=8_noq)
    qval = {}
    for label, v5m, b0_arm, noq_arm in [
        ("S_strict", "tgsr_mixed_strict", "S_strict_B0", "S_strict_B8_noq"),
        ("U_soft", "tgsr_mixed", "U_soft_B0", "U_soft_B8_noq"),
        ("H1_CoSy", "h1_cosy_m", "H1_B0", None),
        ("Base", "syncrev_m", "Base_B0", None),
    ]:
        for pv, suite in [(0.0, "standard"), (0.45, "standard"), (0.65, "hard_shift")]:
            m8 = get_mat("v5", v5m, pv, suite=suite)
            m0 = get_mat("b1", b0_arm, pv, suite=suite)
            qval[f"{label}_B8_minus_B0_p{pv}"] = summarize_mat(m8 - m0)
            if noq_arm and pv == 0.45:
                mnoq = get_mat("b1", noq_arm, pv, suite=suite)
                qval[f"{label}_B8_minus_B8noq_p0.45"] = summarize_mat(m8 - mnoq)
                qval[f"{label}_B8noq_minus_B0_p0.45"] = summarize_mat(mnoq - m0)
                qval[f"{label}_B8noq_minus_PCFA_p0.45"] = summarize_mat(mnoq - pcfa45)
    res["query_effects"] = qval

    # Fixed-weight mask swap & same-mask weight differences
    mswap = {}
    for pv, suite in [(0.0, "standard"), (0.45, "standard"), (0.65, "hard_shift")]:
        s_str = get_mat("v5", "tgsr_mixed_strict", pv, suite=suite)
        s_sft = get_mat("b1", "S_soft_B8", pv, suite=suite)
        u_sft = get_mat("v5", "tgsr_mixed", pv, suite=suite)
        u_str = get_mat("b1", "U_strict_B8", pv, suite=suite)
        mswap[f"S_strict_minus_S_soft_B8_p{pv}"] = summarize_mat(s_str - s_sft)
        mswap[f"U_strict_minus_U_soft_B8_p{pv}"] = summarize_mat(u_str - u_sft)
        mswap[f"S_strict_minus_U_strict_B8_p{pv}"] = summarize_mat(s_str - u_str)
        mswap[f"S_soft_minus_U_soft_B8_p{pv}"] = summarize_mat(s_sft - u_sft)
        if suite == "standard":
            s_str0 = get_mat("b1", "S_strict_B0", pv)
            s_sft0 = get_mat("b1", "S_soft_B0", pv)
            u_sft0 = get_mat("b1", "U_soft_B0", pv)
            u_str0 = get_mat("b1", "U_strict_B0", pv)
            mswap[f"S_strict_minus_S_soft_B0_p{pv}"] = summarize_mat(s_str0 - s_sft0)
            mswap[f"U_strict_minus_U_soft_B0_p{pv}"] = summarize_mat(u_str0 - u_sft0)
    # Horizon fixed-weight mask swaps (p=0.45)
    for col in ("wt", "awt", "idle"):
        s_str = get_mat("v5", "tgsr_mixed_strict", 0.45, col=col, mode="horizon")
        s_sft = get_mat("b1", "S_soft_H_B8", 0.45, col=col, mode="horizon")
        u_sft = get_mat("v5", "tgsr_mixed", 0.45, col=col, mode="horizon")
        u_str = get_mat("b1", "U_strict_H_B8", 0.45, col=col, mode="horizon")
        h_str = get_mat("v5", "tgsr_strict_h", 0.45, col=col, mode="horizon")
        h_sft = get_mat("b1", "Hstar_soft_H_B8", 0.45, col=col, mode="horizon")
        mswap[f"Horizon_S_strict_minus_S_soft_{col}"] = summarize_mat(s_str - s_sft)
        mswap[f"Horizon_U_strict_minus_U_soft_{col}"] = summarize_mat(u_str - u_sft)
        mswap[f"Horizon_Hstar_strict_minus_Hstar_soft_{col}"] = summarize_mat(h_str - h_sft)
    res["mask_swaps"] = mswap
    return res


def analyze_b2(v5: pd.DataFrame) -> dict:
    frames = []
    for fname in ("path_b2_scale.csv.gz", "path_b2_scale_150.csv.gz"):
        p = HERE / fname
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return {"status": "missing"}
    b2 = pd.concat(frames, ignore_index=True)
    bs = v5[(v5["stage"] == "core") & (v5["suite"] == "blind_scale") & (v5["rank"] == "eta")]
    res: dict = {}

    # Parity on mission 200201
    par = b2[b2["arm"].str.endswith("_parity")]
    m_par = par.merge(bs, on=["model", "train", "N", "mission"], suffixes=("_new", "_v5"), validate="1:1")
    res["parity"] = dict(
        rows=len(m_par),
        max_abs_wt=float(np.max(np.abs(m_par["wt_new"] - m_par["wt_v5"]))) if len(m_par) else None,
        max_abs_awt=float(np.max(np.abs(m_par["awt_new"] - m_par["awt_v5"]))) if len(m_par) else None,
    )

    comps = {}
    for n_val in sorted(b2["N"].unique()):
        for arm, model in [("U_eta_no_ready", "tgsr_mixed"), ("S_eta_no_ready", "tgsr_mixed_strict")]:
            sub_nr = b2[(b2["N"] == n_val) & (b2["arm"] == arm)]
            if sub_nr.empty:
                continue
            sub_r = bs[(bs["N"] == n_val) & (bs["model"] == model)]
            wt_r = piv(sub_r, "wt")
            wt_nr = piv(sub_nr, "wt")
            awt_r = piv(sub_r, "awt")
            awt_nr = piv(sub_nr, "awt")
            comps[f"N{n_val}_{model}"] = dict(
                wt_ready_first=round(float(wt_r.mean()), 3),
                wt_no_ready=round(float(wt_nr.mean()), 3),
                wt_diff_ready_minus_noready=summarize_mat(wt_r - wt_nr),
                awt_ready_first=round(float(awt_r.mean()), 3),
                awt_no_ready=round(float(awt_nr.mean()), 3),
                awt_diff_ready_minus_noready=summarize_mat(awt_r - awt_nr),
                total_cropped_turns=int(sub_nr["cropped_turns"].sum()),
                mixed_ready_cropped_turns=int(sub_nr["mixed_ready_cropped_turns"].sum()),
                shortlist_diff_turns=int(sub_nr["shortlist_diff_turns"].sum()),
            )
    res["scale_ready_ablation"] = comps
    return res


def analyze_b3(v5: pd.DataFrame) -> dict:
    res: dict = {}

    # 1. PyBullet shared gates (same-host macOS pairing if available, plus Linux reference)
    pb_path = HERE / "path_b3_pybullet.csv.gz"
    pb_sh_path = HERE / "path_b3_pybullet_samehost.csv.gz"
    if pb_path.exists():
        pb_b8 = pd.read_csv(pb_path)
        sh_v5 = v5[(v5["stage"] == "pybullet") & (v5["suite"] == "shared") & (v5["loss"] == 0) & (v5["noise"] == 0)]
        sources = [("pybullet_vs_v5_linux", sh_v5)]
        if pb_sh_path.exists():
            sources.append(("pybullet_samehost", pd.read_csv(pb_sh_path)))
        for src_key, sh in sources:
            pb_out = {}
            for model in ("tgsr_mixed_strict", "tgsr_mixed", "pcfa"):
                for mode, col in [("horizon", "wt"), ("makespan", "time")]:
                    sev = sh[(sh["model"] == model) & (sh["mode"] == mode) & (sh["protocol"] == "severe")]
                    pas0 = sh[(sh["model"] == model) & (sh["mode"] == mode) & (sh["protocol"] == "passive")]
                    pas8 = pb_b8[(pb_b8["model"] == model) & (pb_b8["mode"] == mode)]
                    if pas8.empty or sev.empty or pas0.empty:
                        continue
                    if model == "pcfa":
                        m_sev, m_p0, m_p8 = piv_det(sev, col), piv_det(pas0, col), piv_det(pas8, col)
                        c_sev, c_p0, c_p8 = piv_det(sev, "contacts"), piv_det(pas0, "contacts"), piv_det(pas8, "contacts")
                        r_sev, r_p0, r_p8 = piv_det(sev, "success"), piv_det(pas0, "success"), piv_det(pas8, "success")
                        sent_sev = piv_det(sev, "sent")
                    else:
                        m_sev, m_p0, m_p8 = piv(sev, col), piv(pas0, col), piv(pas8, col)
                        c_sev, c_p0, c_p8 = piv(sev, "contacts"), piv(pas0, "contacts"), piv(pas8, "contacts")
                        r_sev, r_p0, r_p8 = piv(sev, "success"), piv(pas0, "success"), piv(pas8, "success")
                        sent_sev = piv(sev, "sent")
                    zero_mask = (sent_sev == 0)
                    diff_old = m_sev - m_p0
                    diff_new = m_sev - m_p8
                    pb_out[f"{model}_{mode}"] = dict(
                        severe_mean=round(float(m_sev.mean()), 4),
                        passive_b0_mean=round(float(m_p0.mean()), 4),
                        passive_b8_mean=round(float(m_p8.mean()), 4),
                        severe_ret_pct=round(float(100 * r_sev.mean()), 2),
                        passive_b0_ret_pct=round(float(100 * r_p0.mean()), 2),
                        passive_b8_ret_pct=round(float(100 * r_p8.mean()), 2),
                        severe_contacts=round(float(c_sev.mean()), 4),
                        passive_b0_contacts=round(float(c_p0.mean()), 4),
                        passive_b8_contacts=round(float(c_p8.mean()), 4),
                        severe_minus_passive_b0=summarize_mat(diff_old),
                        severe_minus_passive_b8=summarize_mat(diff_new),
                        passive_b8_minus_passive_b0=summarize_mat(m_p8 - m_p0),
                        contacts_severe_minus_passive_b8=summarize_mat(c_sev - c_p8),
                        zero_send_pairs=int(zero_mask.sum()),
                        unequal_zero_send_old_b0=int((np.abs(diff_old[zero_mask]) > 1e-9).sum()),
                        unequal_zero_send_new_b8=int((np.abs(diff_new[zero_mask]) > 1e-9).sum()),
                        old_zero_send_contrib=round(float(diff_old[zero_mask].sum() / diff_old.size), 4),
                        new_zero_send_contrib=round(float(diff_new[zero_mask].sum() / diff_new.size), 4),
                        new_sent_contrib=round(float(diff_new[~zero_mask].sum() / diff_new.size), 4),
                    )
            res[src_key] = pb_out

    # 2. Kinematic corridors
    cor_path = HERE / "path_b3_corridor.csv.gz"
    if cor_path.exists():
        cor_b8 = pd.read_csv(cor_path)
        fus = v5[(v5["stage"] == "comm") & (v5["suite"] == "fusion")]
        cor_out = {}
        for model in ("tgsr_mixed_strict", "tgsr_mixed", "pcfa"):
            sev = fus[(fus["model"] == model) & (fus["protocol"] == "severe")]
            pas0 = fus[(fus["model"] == model) & (fus["protocol"] == "passive")]
            pas8 = cor_b8[cor_b8["model"] == model]
            if pas8.empty:
                continue
            if model == "pcfa":
                m_sev, m_p0, m_p8 = piv_det(sev, "time"), piv_det(pas0, "time"), piv_det(pas8, "time")
                c_sev, c_p0, c_p8 = piv_det(sev, "contacts"), piv_det(pas0, "contacts"), piv_det(pas8, "contacts")
                r_sev, r_p0, r_p8 = piv_det(sev, "success"), piv_det(pas0, "success"), piv_det(pas8, "success")
            else:
                m_sev, m_p0, m_p8 = piv(sev, "time"), piv(pas0, "time"), piv(pas8, "time")
                c_sev, c_p0, c_p8 = piv(sev, "contacts"), piv(pas0, "contacts"), piv(pas8, "contacts")
                r_sev, r_p0, r_p8 = piv(sev, "success"), piv(pas0, "success"), piv(pas8, "success")
            cor_out[model] = dict(
                severe_mean=round(float(m_sev.mean()), 4),
                passive_b0_mean=round(float(m_p0.mean()), 4),
                passive_b8_mean=round(float(m_p8.mean()), 4),
                severe_ret_pct=round(float(100 * r_sev.mean()), 2),
                passive_b0_ret_pct=round(float(100 * r_p0.mean()), 2),
                passive_b8_ret_pct=round(float(100 * r_p8.mean()), 2),
                severe_contacts=round(float(c_sev.mean()), 4),
                passive_b0_contacts=round(float(c_p0.mean()), 4),
                passive_b8_contacts=round(float(c_p8.mean()), 4),
                severe_minus_passive_b0=summarize_mat(m_sev - m_p0),
                severe_minus_passive_b8=summarize_mat(m_sev - m_p8),
                passive_b8_minus_passive_b0=summarize_mat(m_p8 - m_p0),
                contacts_severe_minus_passive_b8=summarize_mat(c_sev - c_p8),
            )
        res["corridor"] = cor_out
    return res


def main():
    import argparse
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE, help="Directory of the six diagnostic CSV archives")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "path_b_summary.json")
    parser.add_argument("--check", action="store_true", help="Compare the complete summary with the recorded analysis")
    args = parser.parse_args()
    HERE = args.records
    for stem in ("b1_core", "b2_scale", "b2_scale_150", "b3_corridor", "b3_pybullet", "b3_pybullet_samehost"):
        path = HERE / ("path_" + stem + ".csv.gz")
        if not path.is_file():
            raise FileNotFoundError(path)
    v5 = pd.read_csv(ROOT / "analysis" / "missions.csv.gz", low_memory=False)
    summary = dict(
        b1=analyze_b1(v5),
        b2=analyze_b2(v5),
        b3=analyze_b3(v5),
    )
    out = args.out
    if out.resolve() == (ROOT / "analysis/path_b_summary.json").resolve():
        raise ValueError("Choose a separate output path.")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")
    if args.check:
        ref = json.loads((ROOT / "analysis/path_b_summary.json").read_text())
        cells = summary["b3"]["pybullet_samehost"].values()
        if sum(r["zero_send_pairs"] for r in cells) != 473 or any(r["unequal_zero_send_new_b8"] for r in cells):
            raise AssertionError("Unmatched zero-send trials")
        if json.loads(out.read_text()) != ref:
            raise AssertionError(f"Compare {out} against the archived summary.")
        print("All diagnostic summaries match. All 473 same-host zero-send pairs agree at B=8.")


if __name__ == "__main__":
    main()
