"""Paired inference with independent mission clusters and audited input cells."""

from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from itertools import combinations
from functools import lru_cache
import numpy as np
from common_v3 import atomic, canonical, parser, sha

RESAMPLES = 100_000
BOOT_SEED = 271828


def signed_rank(differences):
    """Exact tie-aware conditional sign distribution. Python integers avoid overflow."""
    d = [x for x in differences if x]
    if not d:
        return dict(W=0.0, p=1.0, nonzero=0, numerator=1, denominator=1)
    mag = [abs(x) for x in d]
    ranks = [2 * sum(v < x for v in mag) + sum(v == x for v in mag) + 1 for x in mag]
    positive = sum(r for r, x in zip(ranks, d) if x > 0)
    target = min(positive, sum(ranks) - positive)
    ways = [0] * (target + 1)
    ways[0] = 1
    for r in ranks:
        for j in range(target, r - 1, -1):
            ways[j] += ways[j - r]
    den = 2 ** len(d)
    num = min(den, 2 * sum(ways))
    return dict(
        W=target / 2, p=num / den, nonzero=len(d), numerator=num, denominator=den
    )


@lru_cache(maxsize=8)
def resample_counts(n):
    # Row i counts the multiplicities of mission IDs in bootstrap draw i.
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(n, np.full(n, 1/n), size=RESAMPLES).astype(np.float32)


def bootstrap(values, weights=None):
    a = np.asarray(values, dtype=float)
    if weights is None and np.all(a == a[0]):
        return [float(a[0])] * 2
    counts = resample_counts(len(a))
    # Preserve double precision in metric values and percentile estimates.
    if weights is None:
        estimates = np.einsum("ij,j->i", counts, a) / len(a)
    else:
        w = np.asarray(weights, dtype=float)
        mass = np.einsum("ij,j->i", counts, w)
        estimates = np.einsum("ij,j->i", counts, a*w)[mass>0] / mass[mass>0]
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def training_curves(root):
    runs = []
    for path in sorted((root / "train").glob("*/*/train_log.jsonl")):
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if sha(path) != manifest["files"][path.name]:
            raise ValueError(f"training log digest mismatch {path}")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        validations = [dict(step=r["step"], score=r["val_metric"]) for r in records if r.get("validation")]
        spec = manifest["spec"]
        if records[-1]["step"] != spec["updates"]:
            raise ValueError(f"incomplete training log {path}")
        eligible = [v for v in validations if v["step"] >= spec["min_best_step"]]
        runs.append(dict(model=spec["name"], seed=spec["seed"], validation=validations,
                         best=max(eligible, key=lambda v:v["score"]), final=validations[-1],
                         updates=records[-1]["step"], exports=manifest["exports"]))
    return runs


def summary(x):
    a = np.asarray(x, dtype=float)
    return dict(
        n=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        sd=float(a.std(ddof=1)) if len(a) > 1 else None,
        min=float(a.min()),
        max=float(a.max()),
    )


def paired(left, right, lattice):
    if left.keys() != right.keys():
        raise ValueError("paired cells differ in mission IDs")
    d = []
    for mission in sorted(left):
        a, b = left[mission], right[mission]
        if lattice:
            if not all(float(v).is_integer() for v in [*a, *b]):
                raise ValueError("WT violates integer lattice")
            x = Fraction(sum(map(int, a)), len(a)) - Fraction(sum(map(int, b)), len(b))
        else:
            x = float(np.mean(a) - np.mean(b))
        d.append(x)
    return dict(
        missions=len(d),
        mean_delta=float(sum(d) / len(d)),
        ci95=bootstrap(d),
        wilcoxon=signed_rank(d),
        lattice=lattice,
        resamples=RESAMPLES,
    )


def analyze(root):
    # Aggregate training replicates within each paired blind instance.
    buckets = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    cluster = defaultdict(lambda: defaultdict(list))
    noops = defaultdict(int)
    descriptive = defaultdict(list)
    seed_values = defaultdict(lambda: defaultdict(list))
    rawfiles = []
    seen = set()
    for stage in ("core", "comm", "pybullet", "probe", "latency"):
        for path in sorted((root / stage).glob("*.json")):
            doc = json.loads(path.read_text())
            if "stamp" not in doc:
                continue
            if (
                hashlib.sha256(canonical(doc["result"]).encode()).hexdigest()
                != doc["sha256"]
            ):
                raise ValueError(f"invalid result digest {path}")
            rawfiles.append(path)
            spec = doc["stamp"]["spec"]
            if stage in ("probe", "latency"):
                if stage == "probe":
                    for row in doc["result"]:
                        key = canonical(
                            [
                                stage,
                                spec["model"],
                                row["scale"],
                                row["interface"],
                                row["layer"],
                            ]
                        )
                        for label in (
                            "stay_mass",
                            "legal_mass",
                            "illegal_mass",
                            "complete_legal_mass",
                            "top5_legal_mass",
                            "max_legal_prob",
                            "normalized_legal_entropy",
                            "selected_action_rank_in_attn",
                        ):
                            if row[label] is not None:
                                descriptive[(key, label)].append(row[label])
                else:
                    for device, interfaces in doc["result"]["devices"].items():
                        for interface, row in interfaces.items():
                            key = canonical([stage, spec["model"], spec["n"], spec["m"], device, interface])
                            for timer in ("total_ms", "cosy_ms"):
                                for metric, value in row[timer].items():
                                    descriptive[(key, timer + "." + metric)].append(value)
                continue
            fixed = {
                k: v
                for k, v in spec.items()
                if k
                not in (
                    "model",
                    "train_seed",
                    "protocol",
                    "push_seed",
                    "first",
                    "count",
                    "device",
                    "k",
                    "rank",
                )
            }
            group = canonical([stage, fixed])
            condition = canonical(
                [spec["model"], spec.get("protocol"), spec.get("k"), spec.get("rank")]
            )
            for row in doc["result"]:
                s = row["seed"]
                unique = (
                    group,
                    condition,
                    s,
                    spec["train_seed"],
                    spec.get("push_seed"),
                )
                if unique in seen:
                    raise ValueError(
                        f"duplicate mission/model replicate {unique}; choose a single run directory"
                    )
                seen.add(unique)
                if spec["suite"] == "deletion":
                    if not row["noop_exact"]:
                        raise AssertionError("nonidentical no-op control")
                    noops[condition] += 1
                    for field in ("delta_time", "delta_contacts", "delta_tasks"):
                        cluster[(condition, field)][s].extend(item[field] for item in row["interventions"])
                    continue
                data = dict(row)
                data.update(row.get("metrics", {}))
                data.update({"reserve_" + key: val for key, val in data.get("reserve_choices", {}).items()})
                if isinstance(row.get("messages"), list):
                    data["sent"] = len(row["messages"])
                for metric, value in data.items():
                    if isinstance(value, (float, int)) and metric not in (
                        "seed",
                        "train_seed",
                        "B",
                        "p_silent",
                        "gamma",
                        "severity_noise",
                        "packet_loss",
                        "adaptive", "torch_loaded", "hz", "drop",
                    ):
                        buckets[group][metric][condition][s].append(value)
                        if spec["train_seed"] is not None:
                            seed_values[(group, metric, condition)][spec["train_seed"]].append(value)
    if not rawfiles:
        raise ValueError("no completed result cells under --out")
    contrasts = []
    stats = []
    for group, metrics in buckets.items():
        for metric, arms in metrics.items():
            for arm, vals in arms.items():
                reps = {len(a) for a in vals.values()}
                if len(reps) != 1:
                    raise ValueError(f"unbalanced model replicates for {arm}, {group}")
                stats.append(
                    dict(
                        group=group,
                        metric=metric,
                        arm=arm,
                        cross_seed=summary([np.mean(values) for values in seed_values[(group,metric,arm)].values()])
                                   if (group,metric,arm) in seed_values else None,
                        replicates_per_mission=reps.pop(),
                        **summary([np.mean(a) for a in vals.values()]),
                    )
                )
            for left, right in combinations(sorted(arms), 2):
                contrasts.append(
                    dict(
                        group=group,
                        metric=metric,
                        left=left,
                        right=right,
                        **paired(
                            arms[left], arms[right], metric == "weighted_throughput"
                        ),
                    )
                )
    for (g, m), values in descriptive.items():
        stats.append(dict(group=g, metric=m, **summary(values)))
    audits = []
    for (arm, metric), clusters in cluster.items():
        means = [np.mean(xs) if xs else 0.0 for xs in clusters.values()]
        sizes = [len(xs) for xs in clusters.values()]
        audits.append(
            dict(
                arm=arm,
                metric=metric,
                missions=len(means),
                messages=sum(sizes),
                exact_noop_controls=noops[arm],
                mean=float(np.average(means, weights=sizes)) if sum(sizes) else None,
                cluster_ci95=bootstrap(means, sizes) if sum(sizes) else None,
            )
        )
    out = root / "analysis"
    atomic(
        out / "statistics.json",
        dict(
            descriptive=stats,
            paired=contrasts,
            deletions=audits,
            resamples=RESAMPLES,
            bootstrap_seed=BOOT_SEED,
        ),
    )
    atomic(out / "training_curves.json", training_curves(root))
    for stage in ("probe", "latency"):
        atomic(out / (stage + "_summary.json"), [dict(spec=d["stamp"]["spec"], result=d["result"])
               for path in sorted((root / stage).glob("*.json")) for d in [json.loads(path.read_text())] if "stamp" in d])
    inputs = [
        *sorted(out.glob("*_summary.json")), out / "training_curves.json",
        *sorted((root / "stress").glob("*.json")),
        *rawfiles,
        *sorted((root / "train").glob("*/*/manifest.json")),
        *sorted((root / "train").glob("*/*/train_log.jsonl")),
        *sorted((root / "push_training").glob("*.json")),
        *(
            p
            for p in (root / "selected_sparse.json", root / "complexity.json")
            if p.is_file()
        ),
        *sorted((root / "push_training").glob("*.npz")),
        out / "statistics.json",
        *sorted((root / "train").glob("*/*/*_actor.*")),
    ]
    atomic(out / "sha256.json", {str(p.relative_to(root)): sha(p) for p in inputs})


if __name__ == "__main__":
    p = parser(__doc__)
    a = p.parse_args()
    if a.plan:
        print(
            "100000 paired percentile draws, exact tied signed ranks, deletion clusters by mission"
        )
    else:
        analyze(a.out)
