"""Run Path B2 shortlist ready-first vs pure-ETA ablation at 150x500 (20 missions x 5 seeds, 9 workers)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_path_b import SEEDS, ROOT, run_b2_job, run_pool, write_csv_gz


def main():
    jobs = [
        ("U_eta_ready_parity", "tgsr_mixed", 11, 150, 500, 200201, 16, "eta", True),
        ("S_eta_ready_parity", "tgsr_mixed_strict", 11, 150, 500, 200201, 16, "eta", True),
    ]
    for mid in range(200201, 200221):
        for s in SEEDS:
            jobs.append(("U_eta_no_ready", "tgsr_mixed", s, 150, 500, mid, 16, "eta", False))
            jobs.append(("S_eta_no_ready", "tgsr_mixed_strict", s, 150, 500, mid, 16, "eta", False))
    rows = run_pool(run_b2_job, jobs, workers=9, label="B2-150")
    rows.sort(key=lambda r: (r["N"], r["arm"], r["model"], r["train"], r["mission"]))
    out = ROOT / "outputs" / "diagnostics" / "path_b2_scale_150.csv.gz"
    out.parent.mkdir(exist_ok=True, parents=True)
    write_csv_gz(out, rows)
    print(f"Wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
