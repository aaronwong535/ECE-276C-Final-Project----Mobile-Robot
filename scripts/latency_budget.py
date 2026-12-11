"""Can a QPU keep up with the decision step? Latency budget per quantum workload.

Assumptions (stated, not measured here): IBM Heron-class QPU, repetition delay 250 us per shot
(default; down to ~50 us with a shorter rep_delay), per-job overhead 1 s for a dedicated
(reserved, no queue) device and >= 10 s on the shared cloud (Open Plan jobs also wait in a
queue for minutes). Circuit duration (< 10 us here) is negligible against the rep delay.
Output: results/latency_budget.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REP = {"default rep_delay 250 us": 250e-6, "short rep_delay 50 us": 50e-6}
OVERHEAD = {"dedicated QPU (no queue)": 1.0, "cloud, shared (Open Plan)": 10.0}

WORK = {
    # name: (circuits per decision, shots per circuit, decision period budget options)
    "residual GP, exact kernel vector (6 joints x 250 support points)": (6 * 250, 200),
    "residual GP, Nystrom with 16 inducing points per joint": (6 * 16, 200),
    "VQC impedance policy (1 circuit, <Z> on 2 qubits)": (1, 200),
    "IK-selection QAOA (1 circuit per dish, sampled)": (1, 512),
    "task-plan QAOA (2 circuits per table layout)": (2, 1024),
}
PERIODS = {"100 Hz": 0.01, "50 Hz": 0.02, "25 Hz": 0.04, "one dish trip (~60 s)": 60.0, "one table layout (offline)": 600.0}


def main():
    out = []
    for w, (nc, shots) in WORK.items():
        for rn, rep in REP.items():
            shot_time = nc * shots * rep
            for on, ov in OVERHEAD.items():
                lat = shot_time + ov
                out.append(dict(workload=w, rep_delay=rn, device=on, circuits=nc, shots=shots,
                                qpu_execution_s=shot_time, latency_s=lat,
                                fits={k: lat <= v for k, v in PERIODS.items()}))
    with open(ROOT / "results" / "latency_budget.json", "w") as f:
        json.dump(out, f, indent=1)
    for r in out:
        if r["rep_delay"].startswith("short") and r["device"].startswith("dedicated"):
            fits = [k for k, v in r["fits"].items() if v]
            print(f"{r['workload']:70s} exec {r['qpu_execution_s']:9.3f} s  latency {r['latency_s']:9.3f} s  fits: {fits}")


if __name__ == "__main__":
    main()
