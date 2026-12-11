"""Markdown tables of every experiment (results/summary.md)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
out = []
P = out.append


def mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def e1():
    rows = [json.load(open(f)) for f in glob.glob(str(RES / "e1" / "*.json"))]
    if not rows:
        return
    P("## E1 full task\n")
    P("| config | runs | dishes in rack | all dishes | time per placed dish (s) | contacts (robot moving) | contacts (robot still) | min sep. people (m) | min sep. pets (m) | SSM stop time (s) | spills | peak tilt (deg) | TCP err. during base accel. (mm RMS) | place err. (cm) | wrist flips | planner fallbacks | plan time (s) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for hz in (50, 100, 25):
        for c in ["B", "N", "P", "Q1", "Q2", "F", "R"]:
            R = [r for r in rows if r["config"] == c and int(r["step_hz"]) == hz]
            if not R:
                continue
            ppl = [min([v for k, v in r["min_sep"].items() if k in ("adult", "adult_seated", "child")] or [np.nan]) for r in R]
            pet = [min([v for k, v in r["min_sep"].items() if k in ("dog", "cat")] or [np.nan]) for r in R]
            P(f"| {c} @ {hz} Hz | {len(R)} | {sum(r['dishes_done'] for r in R)}/{sum(r['n_dishes'] for r in R)} | "
              f"{sum(r['success'] for r in R)}/{len(R)} | {mean([r['cycle_time'] / max(r['dishes_done'], 1) for r in R]):.0f} | "
              f"{sum(r['collisions_robot_moving'] for r in R)} | {sum(r['collisions_agent'] - r['collisions_robot_moving'] for r in R)} | "
              f"{np.nanmin(ppl):.2f} | {np.nanmin(pet):.2f} | {mean([r['stop_time'] for r in R]):.0f} | {sum(r['spills'] for r in R)} | "
              f"{max(r['tilt_max'] for r in R):.1f} | {1000 * mean([r.get('tcp_err_acc_rms') for r in R]):.1f} | "
              f"{100 * mean([r.get('place_err_mean') for r in R]):.1f} | {sum(r['wrist_flips'] for r in R)} | "
              f"{sum(r['fallbacks'] for r in R)}/{sum(r['plan_calls'] for r in R)} | {mean([r['plan_time'] for r in R]):.0f} |")
    P("")


def e2():
    S = {}
    for f in glob.glob(str(RES / "e2_*.json")):
        if not f.endswith("_raw.json"):
            S.update(json.load(open(f)))
    if not S:
        return
    P("## E2 path planning (held-out layouts)\n")
    for k, per in S.items():
        if k == "base_dynamic":
            P(f"### {k}\n\n| planner | episodes | reached | contacts (robot moving) | min sep. (m) | time (s) | replans | median / max latency (s) | stop time (s) |\n|---|---|---|---|---|---|---|---|---|")
            for m, d in per.items():
                P(f"| {m} | {d['n']} | {d['success']:.2f} | {d['collisions']} | {d['min_sep']:.2f} | {d['time'] or float('nan'):.1f} | {d['replans']:.1f} | {d['latency_median']:.2f} / {d['latency_max']:.2f} | {d['stop_time']:.1f} |")
        else:
            P(f"### {k}\n\n| planner | queries | success | success without fallback | fallback rate | median time (ms) | p90 time (ms) | path length | mean clearance (m) |\n|---|---|---|---|---|---|---|---|---|")
            for m, d in per.items():
                P(f"| {m} | {d['n']} | {d['success']:.2f} | {d['learned_only']:.2f} | {d['fallback']:.2f} | {1000 * d['time_median']:.0f} | {1000 * d['time_p90']:.0f} | {d['length']:.2f} | {d['clearance']:.3f} |")
        P("")


def e3():
    p = RES / "e3.json"
    if not p.exists():
        return
    R = json.load(open(p))
    A = R["A"]
    P("## E3 QAOA solvers\n")
    P("| QUBO | qubits | init | p | P(opt) | P(opt)/uniform (median) | approx. ratio | best of 1,024 = optimum | best-sample gap | greedy/nearest gap to optimum |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for key in ("table", "rack"):
        gap = mean([(r[key]["greedy"] - r[key]["exact"]) / r[key]["exact"] for r in A])
        qs = sorted(set(r[key]["n"] for r in A))
        for pp in (1, 2):
            for w in (False, True):
                rows = [next(x for x in r[key]["runs"] if x["p"] == pp and x["warm"] == w) for r in A]
                P(f"| {key} | {qs[0]}-{qs[-1]} | {'LP warm start' if w else 'uniform one-hot'} | {pp} | {mean([x['p_opt'] for x in rows]):.4f} | "
                  f"{np.median([x['p_opt'] / x['p_opt_uniform'] for x in rows]):.0f}x | {mean([x['approx'] for x in rows]):.3f} | "
                  f"{mean([x['best_is_opt'] for x in rows]):.2f} | {100 * mean([x['best_gap'] for x in rows]):.2f} % | {100 * gap:.1f} % |")
    ik = [x for r in A for x in r["ik"]]
    gap = mean([(x["nearest_chain_cost"] - x["exact_chain_cost"]) / x["exact_chain_cost"] for x in ik if "nearest_chain_cost" in x])
    for pp in (1, 2):
        rows = [x["runs"][pp - 1] for x in ik]
        P(f"| IK selection | {sorted(set(x['n'] for x in ik))[-1]} | uniform one-hot | {pp} | {mean([x['p_opt'] for x in rows]):.4f} | "
          f"{np.median([x['p_opt'] / x['p_opt_uniform'] for x in rows]):.0f}x | {mean([x['approx'] for x in rows]):.3f} | "
          f"{mean([x['best_is_opt'] for x in rows]):.2f} | {100 * mean([x['best_gap'] for x in rows]):.2f} % | {100 * gap:.1f} % |")
    P(f"\n{len(A)} layouts, {len(ik)} dishes.\n")
    B = R["B"]
    P(f"Penalty vs XY mixer (16-qubit table QUBO, N = 3 dishes, {len(B)} layouts):\n")
    P("| ansatz | p | P(opt) | P(feasible) | uniform P(opt) |\n|---|---|---|---|---|")
    for k in ("penalty_p1", "penalty_p2", "xy_p1", "xy_p2"):
        P(f"| {'X mixer + penalties' if k.startswith('pen') else 'XY mixer (one-hot preserving)'} | {k[-1]} | {mean([b[k]['p_opt'] for b in B]):.4f} | "
          f"{mean([b[k]['p_feasible'] for b in B]):.3f} | {mean([b[k]['p_opt_uniform'] for b in B]):.6f} |")
    Cc = R["C"]
    P("\nDownstream effect of the IK choice (three arm segments per dish planned with RRT-Connect):\n")
    P("| IK choice | dishes | all segments planned | joint path length (rad) | wrist/elbow flips | wrist-3 wrap (rad) | QUBO chain cost |\n|---|---|---|---|---|---|---|")
    for m in ("nearest", "qaoa", "exact"):
        rows = [c for c in Cc if c["method"] == m]
        P(f"| {m} | {len(rows)} | {mean([c['success'] for c in rows]):.2f} | {mean([c['path_len'] for c in rows if c['success']]):.2f} | "
          f"{mean([c['flips'] for c in rows]):.2f} | {mean([c['wrist_wrap'] for c in rows]):.2f} | {mean([c['chain_cost'] for c in rows]):.2f} |")
    P("")


def e4():
    p = RES / "carry_test.json"
    if not p.exists():
        return
    R = json.load(open(p))
    P("## E4 residual learning during carrying (held-out runs)\n")
    P("| controller | rate | runs | TCP err. during base accel. (mm RMS) | max (mm) | TCP err. overall (mm RMS) | peak tilt (deg) | peak slosh (deg) | spills | payload estimate / true (kg) | GP evaluations |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for hz in (100, 50, 25):
        for c in ("sl", "model", "rbf", "qk", "qk_fb", "qk_nogate", "qk_noacc"):
            rows = [r for r in R if r["controller"] == c and int(r["step_hz"]) == hz]
            if not rows:
                continue
            P(f"| {LABEL.get(c, c)} | {hz} Hz | {len(rows)} | {1000 * mean([r['tcp_acc_rms'] for r in rows]):.2f} | {1000 * mean([r['tcp_acc_max'] for r in rows]):.1f} | "
              f"{1000 * mean([r['tcp_all_rms'] for r in rows]):.2f} | {mean([r['tilt_max'] for r in rows]):.2f} | {mean([r['slosh_max'] for r in rows]):.1f} | "
              f"{sum(r['spills'] for r in rows)} | {mean([r['m_hat'] for r in rows]):.2f} / {mean([r['m_true'] for r in rows]):.2f} | {mean([r['gp_evals'] for r in rows]):.0f} |")
    P("")


LABEL = {"sl": "Slotine-Li only", "model": "+ rigid-body base-accel. feed-forward", "rbf": "+ RBF GP",
         "qk": "+ quantum-kernel GP", "qk_fb": "+ quantum-kernel GP, measured-state inputs",
         "qk_nogate": "+ quantum-kernel GP, no variance gate", "qk_noacc": "+ quantum-kernel GP, no base-accel. inputs"}


def e4_offline():
    p = RES / "e4.json"
    if not p.exists():
        return
    R = json.load(open(p))
    P("### E4 held-out residual error (train: 5 collection runs, test: the 6th)\n")
    P("| kernel | support points | inputs | residual RMS (Nm) | during base accel. (Nm) | zero-model RMS (Nm) | normalised MSE | fit time (s) |")
    P("|---|---|---|---|---|---|---|---|")
    for r in R["support"] + R["noacc"] + R.get("random_split", []):
        inp = r.get("inputs", "all 8") + (" (random-sample split)" if r.get("split") else "")
        fit = f"{r['fit_s']:.0f}" if "fit_s" in r else "-"
        P(f"| {'quantum (ZZ fidelity)' if r['kind'] == 'qk' else 'RBF'} | {r['n_support']} | {inp} | {r['rmse']:.3f} | "
          f"{r['rmse_hi_acc'] or float('nan'):.3f} | {r['rmse_zero_model']:.3f} | {r['nmse']:.3f} | {fit} |")
    if "zero_hi_heldout" in R:
        P(f"\nZero-model RMS on the held-out high-acceleration samples: {R['zero_hi_heldout']:.3f} Nm.")
    P("\nKernel concentration (ZZ feature map, reps 2, 200 uniform inputs): variance of the off-diagonal kernel values\n")
    qs = sorted(set(c["qubits"] for c in R["concentration"]))
    P("| bandwidth | " + " | ".join(f"{q} q" for q in qs) + " |")
    P("|---|" + "---|" * len(qs))
    for bw in sorted(set(c["bandwidth"] for c in R["concentration"]), reverse=True):
        row = {c["qubits"]: c for c in R["concentration"] if c["bandwidth"] == bw}
        P(f"| {bw} | " + " | ".join(f"{row[q]['var']:.1e} (mean {row[q]['mean']:.3f})" for q in qs) + " |")
    P("")


def per_run():
    rows = [json.load(open(f)) for f in glob.glob(str(RES / "e1" / "*.json"))]
    if not rows:
        return
    lays = sorted({r["layout"] for r in rows})
    P("Dishes in the rack per run (of 4) and cycle time (s; 600 = time limit reached):\n")
    P("| config | " + " | ".join(f"layout {l}{' (hard)' if l % 4 == 3 else ''}" for l in lays) + " |")
    P("|---|" + "---|" * len(lays))
    for hz in (50, 100, 25):
        for c in ["B", "N", "P", "Q1", "Q2", "F", "R"]:
            R = {r["layout"]: r for r in rows if r["config"] == c and int(r["step_hz"]) == hz}
            if not R:
                continue
            P(f"| {c} @ {hz} Hz | " + " | ".join(f"{R[l]['dishes_done']} ({R[l]['cycle_time']:.0f} s)" if l in R else "-" for l in lays) + " |")
    P("")


def failures():
    """What went wrong, counted from the event logs of all E1 runs."""
    rows = [json.load(open(f)) for f in glob.glob(str(RES / "e1" / "*.json"))]
    if not rows:
        return
    keys = [("dishes not in the rack at the end", None),
            ("base route blocked, robot waited (10 s each)", "blocked where the robot stands"),
            ("navigation attempt failed", "navigation to the"),
            ("no level carry path: dish set back down", "setting the dish back down"),
            ("dish tilted > 10 deg (spill flag)", "spill:"),
            ("placed outside its slot", "NOT IN SLOT"),
            ("parking pose occupied by a person: re-parked", "occupied by a person ->"),
            ("dish deferred (all poses occupied)", "deferred"),
            ("arm path failed, other IK solution tried", "retrying"),
            ("base touched furniture", "base touches furniture"),
            ("contact with a person or pet", "CONTACT")]
    P("## E1 failure and interaction events (counts over all runs of a configuration)\n")
    cfgs = [(c, hz) for hz in (50, 100, 25) for c in ["B", "N", "P", "Q1", "Q2", "F", "R"]
            if any(r["config"] == c and int(r["step_hz"]) == hz for r in rows)]
    P("| event | " + " | ".join(f"{c} @ {hz} Hz" for c, hz in cfgs) + " |")
    P("|---|" + "---|" * len(cfgs))
    for lab, key in keys:
        vals = []
        for c, hz in cfgs:
            R = [r for r in rows if r["config"] == c and int(r["step_hz"]) == hz]
            if key is None:
                vals.append(sum(r["n_dishes"] - r["dishes_done"] for r in R))
            else:
                vals.append(sum(sum(1 for e in r["events"] if key in e[1]) for r in R))
        P(f"| {lab} | " + " | ".join(str(v) for v in vals) + " |")
    P("")


def hri():
    rows = [json.load(open(f)) for f in glob.glob(str(RES / "e1" / "*.json"))]
    if not rows:
        return
    P("## Human-robot and pet-robot interaction (all E1 runs)\n")
    classes = ["adult", "adult_seated", "child", "dog", "cat", "vacuum"]
    P("| rate | runs | " + " | ".join(f"min sep. {c} (m)" for c in classes) + " | time near people (s/run) | time near pets (s/run) | SSM stop time (s/run) | contacts, robot moving | contacts, agent into stopped robot |")
    P("|---|---|" + "---|" * (len(classes) + 5))
    for hz in (100, 50, 25):
        R = [r for r in rows if int(r["step_hz"]) == hz]
        if not R:
            continue
        ms = [f"{min([r['min_sep'][c] for r in R if c in r['min_sep']] or [np.nan]):.2f}" for c in classes]
        it_p = mean([sum(v for k, v in r["intrusion_time"].items() if k in ("adult", "adult_seated", "child")) for r in R])
        it_q = mean([sum(v for k, v in r["intrusion_time"].items() if k in ("dog", "cat")) for r in R])
        P(f"| {hz} Hz | {len(R)} | " + " | ".join(ms) + f" | {it_p:.0f} | {it_q:.0f} | {mean([r['stop_time'] for r in R]):.0f} | "
          f"{sum(r['collisions_robot_moving'] for r in R)} | {sum(r['collisions_agent'] - r['collisions_robot_moving'] for r in R)} |")
    P("")


def latency():
    p = RES / "latency_budget.json"
    if not p.exists():
        return
    R = json.load(open(p))
    P("## Rate study: latency budget of the quantum workloads\n")
    keys = list(R[0]["fits"].keys())
    P("| workload | device | rep delay | circuits | QPU time (s) | latency (s) | " + " | ".join(keys) + " |")
    P("|---|---|---|---|---|---|" + "---|" * len(keys))
    for r in R:
        P(f"| {r['workload']} | {r['device']} | {r['rep_delay']} | {r['circuits']} | {r['qpu_execution_s']:.2f} | {r['latency_s']:.2f} | "
          + " | ".join("yes" if r["fits"][k] else "no" for k in keys) + " |")
    P("")


def e5():
    p = RES / "e5.json"
    if not p.exists():
        return
    R = json.load(open(p))
    P("## E5 impedance schedule for placing (secondary)\n")
    P("| policy | params | held-out cost | mean peak force (N) | p95 peak force (N) | settling (s) | contact reached |\n|---|---|---|---|---|---|---|")
    f = R["fixed"]
    P(f"| fixed impedance | 0 | {f['cost']:.2f} | {f['F_peak']:.1f} | {f['F_peak_p95']:.1f} | {f['settle']:.2f} | {f['success']:.2f} |")
    for k, v in R.items():
        if k == "fixed":
            continue
        e = v["eval"]
        P(f"| {k} | {v['params']} | {e['cost']:.2f} | {e['F_peak']:.1f} | {e['F_peak_p95']:.1f} | {e['settle']:.2f} | {e['success']:.2f} |")
    P("")


if __name__ == "__main__":
    for fn in (e1, per_run, failures, hri, e2, e3, e4, e4_offline, e5, latency):
        fn()
    txt = "\n".join(out)
    (RES / "summary.md").write_text(txt)
    print(txt)
