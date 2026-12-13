#!/usr/bin/env python3
"""Reconstruct launch-fault bounds and check attention and single-gate examples.

Run "python analysis/bounds.py" in the release or pass --data /path/to/data.
Only NumPy, SciPy and the two public JSON files are needed. No native project
extensions, simulation, checkpoint evaluation, training or network access.
The launch bound and probe contrasts are post hoc calculations. These finite
checks do not establish liveness, individual attention-head behavior, or
closed-loop routing optimality. All output goes to stdout.
"""

import argparse
import hashlib
import json
import math
import platform
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"
SCALES = ((10, 20), (25, 50), (50, 150), (100, 300), (150, 500))
MODELS = ("tgsr_mixed", "tgsr_mixed_strict", "tgsr_strict_h")
SEEDS = (11, 22, 33, 44, 55)
K = 16
FULL, ETA, RATE = "Full", "Top-K (eta)", "Top-K (cosy_rate)"


def check(ok, message):
    """Keep all checks enabled when Python is run with -O."""
    if not ok:
        raise ValueError(message)


def load(data, name):
    raw = (data / name).read_bytes()
    print(f"{name}  sha256={hashlib.sha256(raw).hexdigest()}")
    return json.loads(raw)


def rooms_geometry():
    """Independent reconstruction of syncrev/maps.py, GridMap('rooms')."""
    grid = 16.0 / 40
    walls = ((5.6, 4.8, .35, 3.2), (5.6, 13.6, .35, 1.2),
             (10.4, 2.4, .35, 1.2), (10.4, 10.4, .35, 3.2))
    nodes = {}
    for i, j in product(range(1, 40), repeat=2):
        if all(abs(i*grid - x) > w + .28 or abs(j*grid - y) > h + .28
               for x, y, w, h in walls):
            nodes[i, j] = len(nodes)
    # Store each undirected edge once. A diagonal cannot cut a wall corner.
    edges = []
    for (i, j), src in nodes.items():
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            dst = nodes.get((i+di, j+dj))
            if dst is None or (di and dj and ((i+di, j) not in nodes or (i, j+dj) not in nodes)):
                continue
            edges.append((src, dst, grid * math.hypot(di, dj)))
    u, v, length = zip(*edges)
    graph = csr_matrix((length, (u, v)), shape=(len(nodes), len(nodes)))
    diameter = float(shortest_path(graph, directed=False).max())
    check(math.isfinite(diameter), "Disconnected Rooms grid")
    print(f"Rooms: {len(nodes)} nodes, diameter={diameter:.12f} m, grid={grid} m")
    return len(nodes), diameter + 4*grid  # allow endpoint connectors


def launch_instance(seed, vertices, max_length):
    """Replay only the MA-AT instance draws in SyncRevEnv._instance."""
    rng = np.random.default_rng(seed)
    traits = np.eye(5, dtype=int) | (rng.random((5, 5)) < .30)
    rng.choice(vertices, 5, replace=False)  # depots
    skills = traits[np.arange(12) % 5]
    sizes = rng.integers(1, 5, 6)
    teams = np.argsort(rng.random((6, 12)), axis=1)[:, :4]
    demand = (skills[teams] * (np.arange(4) < sizes[:, None])[:, :, None]).sum(axis=1)
    travel = max_length / float(rng.uniform(.85, 1.35, 5).min())
    rng.choice(vertices, 6, replace=False)  # task sites
    execution = float(rng.uniform(1., 5., 6).max())
    return skills, demand, travel, execution


def launch_bounds(rows, details):
    vertices, max_length = rooms_geometry()
    h, stall, dwell, lock = 2., 20., 5., 1.
    audit = []
    for row in sorted(rows, key=lambda r: (r["seed"], r["option"])):
        seed, f = row["seed"], row["option"]
        label = f"seed={seed}, f={f}"
        skills, demand, travel, execution = launch_instance(seed, vertices, max_length)
        m = len(demand)
        check(row["total_tasks"] == m, f"Unexpected task count: {label}")
        # PermanentFaultEnv.inject selects the first feasible subset in this order.
        order = np.random.default_rng([seed, 812]).permutation(len(skills))
        faults = next((sorted(group) for group in combinations(order, f)
                       if np.all(np.delete(skills, group, axis=0).sum(0) >= demand)), None)
        check(faults == sorted(row["faults"]), f"Fault set or healthy coverage: {label}")
        evictions = row["evictions"]
        check(sorted(i for i, _ in evictions) == faults, f"Eviction mismatch: {label}")

        # In this static test T_nom_max = T_eff = travel, T_evict = travel + h.
        overdue = travel + (travel + h)
        check(all(0 <= t <= overdue + 1e-10 for _, t in evictions),
              f"Eviction outside launch watchdog window: {label}")
        old = (m * (stall + max(travel + execution, dwell, overdue)
                    + travel + execution + 3*h) + f*(overdue + h) + travel + h)
        # All faults are injected at launch with non-resetting watchdogs.
        # The common clearance window is charged once. During recovery a
        # supplier past dwell is dispatched or reaches its near target within
        # lock seconds, unless an executing task already guarantees progress.
        clearance = overdue + h if f else 0.
        new = clearance + m*(stall + dwell + lock + 3*h + travel + execution) + travel + h
        error = abs(old - row["bound"])
        elapsed = row["makespan"]
        check(error <= 1e-10, f"Archived bound mismatch: {label}, error={error}")
        check(0 < elapsed <= new < old, f"Observed/bound order failed: {label}")
        audit.append((seed, f, elapsed, old, new, old-elapsed, new-elapsed, 1-new/old, error))

    print("\nLaunch faults (seconds; deterministic recovery, simultaneous failures)")
    if details:
        print("seed,f,observed,original,launch,original_slack,launch_slack,reduction_fraction")
        for seed, f, *numbers in audit:
            print(f"{seed},{f}," + ",".join(f"{x:.12g}" for x in numbers[:-1]))
    print("f  runs  observed_range  original_range  launch_range  "
          "min_original_slack  min_launch_slack  tightest_launch_seed  mean_reduction")
    for f in (1, 2):
        group = [a for a in audit if a[1] == f]
        ranges = [f"{min(a[j] for a in group):.4f}..{max(a[j] for a in group):.4f}"
                  for j in (2, 3, 4)]
        closest = min(group, key=lambda a: a[6])
        print(f, len(group), *ranges, f"{min(a[5] for a in group):.6f}",
              f"{closest[6]:.6f}", closest[0], f"{fmean(a[7] for a in group):.6%}")
    print(f"Both bounds cover {len(audit)}/{len(rows)} times. "
          f"Max original reconstruction error={max(a[8] for a in audit):.3g} s.")
    print(f"Mean of 1 - launch/original={fmean(a[7] for a in audit):.6%} "
          "(bound reduction, no change in observed time).")


def stress_checks(rows, details):
    options = [("private_delay", x) for x in product(("horizon", "makespan"), ("soft", "strict"))]
    options += [("permanent_faults", f) for f in (1, 2)]
    options += [("dynamic_bridges", x) for x in ("rooms", "aisles")]
    expected = set(product(range(73300, 73420), options))
    groups = defaultdict(list)
    for row in rows:
        regime, option = row["regime"], row["option"]
        if regime == "private_delay":
            option = tuple(option)
        key = row["seed"], (regime, option)
        check(key in expected, f"Duplicate or unexpected stress case: {key}")
        expected.remove(key)
        groups[regime].append(row)
    check(not expected, f"Missing stress cases: {len(expected)}")
    private = groups["private_delay"]
    horizon = [r for r in private if r["option"][0] == "horizon"]
    returns = [r for r in rows if r["regime"] != "private_delay" or r["option"][0] == "makespan"]
    success = sum(r["success"] and not r["timeout"] and r["completed_tasks"] == r["total_tasks"]
                  for r in returns)
    check(success == len(returns), "Incomplete or timed out Return stress case")
    unfinished = sum(r["completed_tasks"] < r["total_tasks"] for r in horizon)
    flagged = sum(r["deadlock"] for r in rows)
    turns = sum(r["reserve_choices"]["available_turns"] for r in private)
    stay = sum(r["reserve_choices"]["available_stay"] for r in private)
    check(turns > 0 and stay == 0, "Unexpected complete-ready STAY count or empty denominator")
    bridges = groups["dynamic_bridges"]
    print(f"\nStress: {len(rows)} records. Return successes={success}/{len(returns)}. "
          f"Horizon with work left={unfinished}/{len(horizon)}.")
    print(f"Private-delay ready STAY={stay}/{turns}. "
          f"Launch evictions={sum(len(r['evictions']) for r in groups['permanent_faults'])}.")
    print(f"Bridge retries={sum(r['bridge_retries'] for r in bridges)}, "
          f"non-focus releases={sum(r['nonfocus_evictions'] for r in bridges)}.")
    print(f"Logged deadlock flags={flagged}/{len(rows)} (internal recovery test only).")
    print("Terminal records do not certify per-revision dwell or a positive crossing probability.")
    launch_bounds(groups["permanent_faults"], details)


def probe_checks(cells):
    """Each peak is the mean of headwise maxima after removing STAY."""
    expected = set(product(MODELS, SEEDS, SCALES))
    pairs = defaultdict(list)
    checked_crops = 0
    for cell in cells:
        spec = cell["spec"]
        scale = spec["n"], spec["m"]
        key = spec["model"], spec["train_seed"], scale
        check(key in expected and spec["k"] == K and spec["rank"] == "eta",
              f"Unexpected or duplicate probe cell: {key}")
        expected.remove(key)
        lookup = {}
        for row in cell["result"]:
            idx = row["agent"], row["layer"], row["interface"]
            check(idx not in lookup and tuple(row["scale"]) == scale and row["mission"] == 200201,
                  f"Duplicate or mismatched observation: {key}, {idx}")
            lookup[idx] = row
        check(lookup.keys() == set(product(range(8), range(2), (FULL, ETA, RATE))),
              f"Incomplete probe grid: {key}")
        for agent, layer in product(range(8), range(2)):
            full = lookup[agent, layer, FULL]
            check(full["cropped"] is False, f"Full graph marked cropped: {key}")
            for interface in (ETA, RATE):
                sparse = lookup[agent, layer, interface]
                label = f"{key}, agent={agent}, layer={layer}, {interface}"
                if sparse["cropped"]:
                    checked_crops += 1
                    check(abs(sparse["illegal_mass"]) < 1e-14 and abs(sparse["legal_mass"]-1) < 1e-14,
                          f"Illegal real-task mass after crop: {label}")
                    check(1/K <= sparse["max_legal_prob"] <= 1, f"Peak outside [1/K,1]: {label}")
                else:
                    check(all(full[k] == sparse[k] for k in full if k != "interface"),
                          f"Uncropped observation changed: {label}")
            # Post hoc contrast: second layer, Full versus ETA.
            if layer == 1:
                pairs[scale].append((key[0], key[1], agent, full, lookup[agent, layer, ETA]))
    check(not expected, f"Missing probe cells: {len(expected)}")
    print(f"\nProbe: {len(cells)} cells. Both layers and rankings: "
          f"{checked_crops} cropped rows passed the mass and peak checks.")
    print(f"Mission 200201, layer 2, Full vs ETA, K={K}. "
          "Paired observations on one initial ledger, not independent missions.")
    print("scale  pairs  cropped  Full_peak<1/K  increased  decreased  unchanged  same_action")
    decreases = []
    total = np.zeros(7, dtype=int)
    for n, m in SCALES:
        group = pairs[n, m]
        cropped = [p for p in group if p[4]["cropped"]]
        counts = np.array([len(group), len(cropped), 0, 0, 0, 0, 0])
        for model, seed, agent, x, y in cropped:
            p, q = x["max_legal_prob"], y["max_legal_prob"]
            check(0 < p <= 1, f"Invalid Full peak: {model}, {seed}, {agent}")
            counts[2:] += (p < 1/K, p < q, p > q, p == q, x["selected_action"] == y["selected_action"])
            if q < p:
                decreases.append((n, m, model, seed, agent, p, q, x["selected_action"], y["selected_action"]))
        print(f"{n}x{m}", *counts)
        total += counts
    print("Total", *total)
    print("All counts after 'cropped' refer to cropped pairs only.")
    check(decreases, "No counterexample to uniform peak improvement found")
    print("Peak decreases: N M model seed agent Full_peak ETA_peak Full_slot ETA_slot")
    for n, m, model, seed, agent, p, q, i, j in sorted(decreases):
        print(n, m, model, seed, agent, f"{p:.8f}", f"{q:.8f}", i, j)
    print("150x500 means: model interface pairs illegal_mass peak selected_rank_including_STAY")
    for model in MODELS:
        group = [a for a in pairs[150, 500] if a[0] == model]
        for interface, index in ((FULL, 3), (ETA, 4)):
            metrics = ("illegal_mass", "max_legal_prob", "selected_action_rank_in_attn")
            means = [fmean(a[index][metric] for a in group) for metric in metrics]
            print(model, interface, len(group), *(f"{x:.8f}" for x in means))
    print("The archive stores averages across heads. It cannot test each head separately "
          "or identify a causal effect on throughput.")


def gate_wait(age, lag, severe=True):
    """Single-gate expected additive cost in seconds (syncrev/soft.py)."""
    if not severe:
        return 3.25 * math.exp(-lag / 2.5)
    floor = max(25. - age, 0.)
    return max(floor - lag, 0.) + 33.5 * math.exp(-max(lag - floor, 0.) / 20.)


def gate_checks():
    """Check the cost integral independently, then test exact and perturbed choices."""
    ages, lags = (0., 5., 24., 25., 30.), (0., 1., 5., 20., 25., 35., 60.)
    cases = 0
    max_error = 0.
    for severe, age, lag in product((False, True), ages, lags):
        floor = max(25.-age, 0.) if severe else 0.
        mean = 20. if severe else 2.5
        overhead = .30 * (mean + (25. if severe else 0.))
        # Integral of the survival function from lag to infinity plus
        # independent secondary stall overhead, conditional on a closed gate.
        def survival(t):
            return math.exp(-max(t - floor, 0.) / mean)

        tail = quad(survival, max(lag, floor), math.inf, epsabs=1e-12, epsrel=1e-12)[0]
        reference = max(floor-lag, 0.) + tail + overhead*survival(lag)
        w = gate_wait(age, lag, severe)
        max_error = max(max_error, abs(w-reference))
        check(abs(w-reference) < 1e-10, f"Cost integral failed: {(severe, age, lag)}")
        for est_age, est_lag in product(ages, lags):
            estimate = gate_wait(est_age, est_lag, severe)
            shift = abs(floor-max(25.-est_age, 0.)) if severe else 0.
            limit = (1 + overhead / mean) * (abs(lag-est_lag) + shift)
            check(abs(w-estimate) <= limit + 1e-12, "Single-gate Lipschitz bound failed")
            for detour in (0., 8., 20., 55., w, estimate):
                # Strict inequality: at an exact tie use the nominal route.
                cost = detour if detour < estimate else w
                regret = cost - min(w, detour)
                check(0 <= regret <= abs(w-estimate) + 1e-12, "Single-gate regret bound failed")
                cases += 1
    true, predicted, detour = gate_wait(25., 20.), gate_wait(0., 20.), 20.
    check(true < detour < predicted, "Expected the age error to reverse the route choice")
    print(f"\nSingle gate: {cases} finite choices, maximum integral error={max_error:.3g} s.")
    print(f"Severe, lag=20 s, true age=25 s, assumed age=0 s: wait={true:.6f} s, "
          f"estimated wait={predicted:.6f} s, detour={detour:.6f} s.")
    print(f"Nominal route becomes detour. Regret={detour-true:.6f} s "
          f"<= cost error={predicted-true:.6f} s.")
    print("One decision, known class, additive stall cost and fixed detour. "
          "This calculation excludes subsequent replanning and physical interactions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Directory containing stress/ and analysis/ (default: ../data relative to this script)")
    parser.add_argument("--details", action="store_true",
                        help="Print one CSV row per launch-fault run, including both slack values")
    args = parser.parse_args()
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    try:
        stress = load(args.data, "stress/stress_960.json")
        probes = load(args.data, "analysis/probe_summary.json")
        stress_checks(stress, args.details)
        probe_checks(probes)
        gate_checks()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"Check failed: {exc}\n")
    print("\nPASS: finite record and formula checks only. No training or simulation rerun.")


if __name__ == "__main__":
    main()
