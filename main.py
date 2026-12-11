"""Every quantum circuit of the mobile-manipulator project, on a simulator or on IBM QPUs.

Workloads (one Sampler PUB per instance):
  table   task-plan QUBO, table side (pose selection = facility location), N = 3 dishes:
          3 x 4 one-hot + 4 free = 16 qubits, XY-mixer QAOA
  rack    task-plan QUBO, rack side (slot + order), N = 3 dishes x 6 slots = 18 qubits
  ik      IK-selection QUBO, 6 waypoints x 2 candidates = 12 qubits; candidate 1 of every
          waypoint is the nearest-IK baseline's choice (as in E3), so the QUBO contains the
          baseline chain (full size, M = 4, is 24 qubits: too deep for useful hardware runs)
  kernel  fidelity kernel of the 8-qubit ZZ feature map used by the residual GP
          (compute-uncompute, probability of all zeros = kernel value)

Hardware study (--profile showcase, the default, about 2 QPU-minutes):
  1 QAOA on hardware  table, rack, ik (6 instances, 4096 shots) on the QPU that suits each best:
                      P(feasible) and P(optimum) next to the ideal circuit and uniform sampling
  2 decisions         the plan the robot takes from the hardware samples (the lowest-cost sample,
                      as solve() does in simulation) against the course baseline (greedy pose,
                      greedy slot, nearest IK) and the exact optimum
  3 depth             table and ik also at p = 2: does the deeper circuit still pay on a noisy QPU?
  4 QPU choice        table, rack, ik (3 instances) also on the other two QPUs: does the predicted
                      success probability rank the QPUs the way the measured results do?
  5 kernel            40 pairs, with readout-error mitigation from 2 calibration circuits on the
                      same physical qubits
  6 decision rate     the IK decision as its own job, 3 times in a row as the robot would call it:
                      QPU seconds and wall-clock seconds per decision
--profile lean is the minimal run (about 25 QPU-seconds): 1 and 5 only, 3 instances, 1024 shots.

Only the sampling runs on a QPU. Everything else runs here and costs no QPU time: building the
instances, training the QAOA angles on the exact subspace simulator, checking every circuit
against the exact statevector, transpiling, choosing the QPUs, drawing, estimating, analysing.
All circuits of one QPU go into ONE Sampler job (the ~2 s per-job overhead is paid once per QPU).
Twirling stays off (it multiplies the circuits); dynamical decoupling is on (no extra time).

Which QPU runs what: every workload is transpiled for ibm_kingston, ibm_fez and ibm_marrakesh
(Heron r2) with their current calibration and runs on the QPU where it has the highest estimated
success probability (ESP = product of 1 - error over its gates and readouts). Near ties (within
5 %) go to the QPU with fewer workloads, then the shorter queue. The workload with the most
two-qubit gates chooses first. Its p = 2 version runs on the same QPU.

QPU-time guard: the plan is estimated with IBM's model (2 s per job + shots x (repetition delay
+ reset + circuit)); it is refused above --max-qpu-s or if 1.5 x the estimate does not fit in the
time left. Every job carries max_execution_time (IBM stops it there), and the caps of all jobs
together fit in the time left, so not even the worst case can use up the account.

Decision rate: each job's QPU time is split into per-job overhead and per-shot time, and the IK
decision is also measured directly (its own jobs, in a closed loop). That gives the time one call
takes, the fastest rate at which a decision can be repeated, and the loop it can live in (100 /
50 / 25 Hz decision step, once per dish trip, once per table layout).

Usage
  python main.py --dry-run               offline, nothing submitted: calibration snapshots of the
                                         three QPUs; build, check, assign, draw, estimate
  python main.py --plan                  the same with today's calibration (signs in, no QPU time)
  python main.py                         plan, ask, submit, collect, analyse (showcase)
  python main.py --profile lean          the minimal run
  python main.py --retrieve              collect the jobs of the last submission (no new QPU time)
  python main.py --backend fake          the whole study locally on the three QPUs' noise models
  python main.py --backend ibm:ibm_fez   everything on one QPU;   --backend aer   ideal simulator
  python main.py --save-account          store the IBM API key (once)

Circuit pictures (figures/circuits/): <workload>_1_overview.png (blocks), <workload>_2_logical.png
(every gate), <workload>_3_isa_<qpu>.png (what the QPU runs). Results: results/hardware_<tag>.json
and results/qpu_decision_rates.json
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(errors="replace")             # never crash on a console that is not UTF-8
except Exception:                                        # noqa: BLE001
    pass

from qhome import iksel as IK                       # noqa: E402
from qhome import robot as RB                       # noqa: E402
from qhome import taskplan as TP                    # noqa: E402
from qhome import ur5e as U                         # noqa: E402
from qhome.collision import ArmChecker              # noqa: E402
from qhome.qaoa_xy import QAOASim, qiskit_circuit, solve   # noqa: E402
from qhome.qml import ZZKernel                      # noqa: E402
from qhome.scene import dish_prims, dishwasher_pose, make_layout, rack_slots, table_poses  # noqa: E402

OUT = ROOT / "results"
FIG = ROOT / "figures" / "circuits"
SUBMISSION = "qpu_submission.pkl"
CHANNEL = "ibm_quantum_platform"

# the three Heron r2 QPUs of the account, and their calibration snapshots in qiskit-ibm-runtime
QPUS = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
FAKE_TWIN = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh"}

# QPU time (IBM guide "Estimate job run time": about 2 s per job + (rep_delay + circuit) per shot)
QPU_SECONDS_LEFT = 6 * 60 + 51      # Open Plan time left on 2026-12-04; IBM's own figure is used when available
MAX_QPU_SECONDS = 240.0             # refuse a plan estimated above 4 min (raise with --max-qpu-s)
BUDGET_SAFETY = 1.5                 # the estimate x this must fit in the time left
JOB_OVERHEAD_S = 2.0                # per job: loading the payload into the control electronics
QUICK_S_PER_SHOT = 350e-6           # IBM's quick rule: 2 s + 0.35 ms per circuit execution (shot)
CAP_FACTOR = 1.6                    # max_execution_time of a job = 1.6 x its conservative estimate,
MIN_CAP_S, MIN_PROBE_CAP_S = 45, 15  # but at least this
ESP_TIE = 0.05                      # ESPs within 5 % count as a tie (the calibration drifts more than that)

PROFILES = {
    "showcase": dict(instances=6, shots=4096, kernel_pairs=40, depth="table,ik", cross="table,rack,ik",
                     cross_instances=3, probes=3, probe_shots=512),
    "lean": dict(instances=3, shots=1024, kernel_pairs=40, depth="none", cross="none",
                 cross_instances=3, probes=0, probe_shots=512),
}
WORKLOAD_INFO = {
    "table": "task plan, table side: which parking pose each dish is picked from",
    "rack": "task plan, rack side: which rack slot each dish goes to (and in which order)",
    "ik": "IK selection: one of 2 arm configurations at each of the 6 waypoints of a dish",
    "kernel": "quantum kernel of the residual GP: P(all 0) = |<phi(x')|phi(x)>|^2 (8-qubit ZZ map)",
}
BASELINE = {"table": "greedy pose", "rack": "greedy slot", "ik": "nearest IK"}
# how often the robot needs a fresh answer from each workload (README section 5):
# (what it decides, circuits per call, shots per circuit, period in s; 0 = in every decision step)
DECISIONS = {
    "table": ("task plan, table side", 1, 1024, 600.0),
    "rack": ("task plan, rack side", 1, 1024, 600.0),
    "ik": ("IK selection before each pick", 1, 512, 60.0),
    "kernel": ("residual-GP feed-forward, Nystrom kernel (6 joints x 16 circuits)", 96, 200, 0.0),
}
PERIOD_NAME = {0.0: "every decision step", 60.0: "once per dish trip (~60 s)", 600.0: "once per table layout"}
STEP_RATES_HZ = (100.0, 50.0, 25.0)  # decision-step rates of the project (the torque loop stays at 500 Hz)
DEFAULT_STEP_HZ = 50.0


# ------------------------------------------------------------------ IBM account (as in the Fall Fest main.py)
def save_account():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get("QISKIT_IBM_TOKEN") or getpass.getpass("IBM Quantum API key (input hidden): ").strip()
    instance = os.environ.get("QISKIT_IBM_INSTANCE")
    if not token:
        sys.exit("no API key given")
    QiskitRuntimeService.save_account(token=token, instance=instance, channel=CHANNEL, overwrite=True, set_as_default=True)
    print("account saved")


def connect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get("QISKIT_IBM_TOKEN")
    try:
        if token:
            return QiskitRuntimeService(channel=CHANNEL, token=token, instance=os.environ.get("QISKIT_IBM_INSTANCE"))
        return QiskitRuntimeService()
    except Exception as err:                                   # noqa: BLE001
        sys.exit(f"could not sign in to IBM Quantum: {err}\n  run `python main.py --save-account` once")


def qpu_ready(b):
    try:
        st = b.status()
        return bool(st.operational) and (st.status_msg or "") == "active", st.status_msg, st.pending_jobs
    except Exception as err:                                   # noqa: BLE001
        return False, str(err), "?"


def account_seconds_left(service):
    """QPU seconds left on the account according to IBM (None if it does not say)."""
    try:
        u = service.usage()
        left = u.get("usage_remaining_seconds")
        return None if left is None else float(left)
    except Exception:                                          # noqa: BLE001
        return None


def candidates(a):
    """The backends a plan may use, {name: dict(backend, pending, live)}, and the IBM service (or None)."""
    spec = a.backend
    if spec == "aer":
        from qiskit_aer import AerSimulator
        return {"aer_simulator": dict(backend=AerSimulator(), pending=0, live=False)}, None
    if spec.startswith("fake:"):
        import qiskit_ibm_runtime.fake_provider as fp
        b = getattr(fp, spec.split(":", 1)[1])()
        return {b.name: dict(backend=b, pending=0, live=False)}, None
    if not (spec in ("ibm", "fake") or spec.startswith("ibm:")):
        sys.exit(f"unknown --backend {spec}")
    names = [spec.split(":", 1)[1]] if spec.startswith("ibm:") else _csv(a.qpus)
    if a.dry_run or spec == "fake":                            # offline: calibration snapshots, no sign-in
        missing = [n for n in names if n not in FAKE_TWIN]
        if missing:
            sys.exit(f"no offline snapshot for {missing}; snapshots exist for {list(FAKE_TWIN)}")
        import qiskit_ibm_runtime.fake_provider as fp
        return {n: dict(backend=getattr(fp, FAKE_TWIN[n])(), pending=0, live=False) for n in names}, None
    service = connect()
    print("[qpu] status and calibration from IBM (no QPU time used):")
    out = {}
    for n in names:
        try:
            b = service.backend(n)
        except Exception as err:                               # noqa: BLE001
            print(f"  {n:14s} not available to this account: {err}")
            continue
        ok, msg, pend = qpu_ready(b)
        print(f"  {n:14s} {msg or '?'}, {pend} jobs queued" + ("" if ok else "  -> skipped"))
        if ok:
            out[n] = dict(backend=b, pending=pend if isinstance(pend, int) else 10 ** 6, live=True)
    if not out:
        sys.exit("none of the QPUs is online right now; nothing was submitted")
    return out, service


# ------------------------------------------------------------------ workloads
def _csv(s):
    return [] if not s or s.strip().lower() == "none" else [x.strip() for x in s.split(",") if x.strip()]


def _table_bits(prob, assign):
    N, K = prob.meta["N"], prob.meta["K"]
    b = np.zeros(prob.n, np.int8)
    for d, k in enumerate(assign):
        b[d * K + k] = 1
    for k in set(assign):
        b[N * K + k] = 1                                      # pose k is used
    return b


def _rack_bits(prob, slots_of):
    S = prob.meta["S"]
    b = np.zeros(prob.n, np.int8)
    for d, s in enumerate(slots_of):
        b[d * S + s] = 1
    return b


def _ik_candidates(dish, pose, rp, slot, chk_t, chk_r, M):
    """M candidates per waypoint; candidate 1 is the nearest-IK baseline's choice (as in E3)."""
    near = IK.nearest_ik(IK.waypoint_candidates(dish, pose, rp, slot, chk_t, chk_r, M=32), RB.Q_TUCK)
    if near is None:
        return None
    small = IK.waypoint_candidates(dish, pose, rp, slot, chk_t, chk_r, M=M)
    return {w: ([near[w]] + [c for c in small[w] if np.linalg.norm(U.wrap(c.q - near[w].q)) > 1e-3])[:M]
            for w in IK.WAYPOINTS}


def qubo_instances(kind, n_inst, M_ik=2):
    """Instances of one QUBO family (layouts 1000, 1001, ...): problem, trained p = 1 angles, and the
    course baseline's answer as a bitstring (greedy pose / greedy slot / nearest IK)."""
    out = []
    s = 0
    while len(out) < n_inst and s < 200:
        lay = make_layout(1000 + s, n_dishes=3)
        s += 1
        info = TP.table_info(lay, None)
        tq = TP.table_qubo(info)
        if kind == "table":
            prob, base = tq, _table_bits(tq, TP.greedy_table(info))
        else:
            assign = TP.decode_table(tq, tq.exact()[0])
            if kind == "rack":
                E, Bk = TP.rack_effort(lay), TP.blocking(lay, assign)
                prob = TP.rack_qubo(E, Bk)
                base = _rack_bits(prob, TP.greedy_rack(lay, assign, E, Bk))
            else:
                d = lay.dishes[0]
                pose = table_poses()[TP.POSES[assign[0]]]
                rp = dishwasher_pose()
                cand = _ik_candidates(d, pose, rp, rack_slots()[0],
                                      ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes, exclude=(0,))),
                                      ArmChecker(lay.world, rp), M_ik)
                prob = None if cand is None else IK.build_ik_qubo(cand)
                if prob is None or any(len(g) != M_ik for g in prob.groups):
                    continue
                base = np.zeros(prob.n, np.int8)
                base[[g[0] for g in prob.groups]] = 1
        r = solve(prob, p=1, shots=256, seed=s, restarts=4)
        out.append(dict(prob=prob, gammas=r.gammas, betas=r.betas, p_opt=r.p_opt, approx=r.approx_ratio,
                        layout=1000 + s - 1, seed=s, baseline_bits=base,
                        baseline_E=float(prob.energy_bits(base[None])[0])))
    return out


def bind(qc, gam, bet, g, b):
    return qc.assign_parameters({**{gam[i]: g[i] for i in range(len(g))}, **{bet[i]: b[i] for i in range(len(b))}})


def build_qaoa_workload(kind, n_inst, inst=None, p=1):
    """Bound QAOA circuits of a family; with `inst`, the same problems with angles trained for depth p."""
    if inst is None:
        inst = qubo_instances(kind, n_inst)
    if p != 1:
        inst = [dict(it) for it in inst]
        for it in inst:
            r = solve(it["prob"], p=p, shots=256, seed=it["seed"], restarts=4)
            it.update(gammas=r.gammas, betas=r.betas, p_opt=r.p_opt, approx=r.approx_ratio)
    circs = []
    for it in inst:
        qc, gam, bet = qiskit_circuit(it["prob"], p)
        circs.append(bind(qc, gam, bet, it["gammas"], it["betas"]))
    return dict(kind=kind if p == 1 else f"{kind}_p{p}", family=kind, p=p, instances=inst, circuits=circs)


def kernel_workload(n_pairs=40, seed=0):
    path = ROOT / "data" / "residual_gps.pkl"
    rng = np.random.default_rng(seed)
    if path.exists():
        with open(path, "rb") as f:
            m = pickle.load(f)["qk"].models[1]           # joint 2 (shoulder)
        zk = m["zk"]
        # half random pairs (small kernel values), half nearby pairs (the entries that carry
        # the GP's prediction), so the hardware estimate is tested over the whole range
        X = rng.uniform(0, 1, (n_pairs, 2, 8))
        X[n_pairs // 2:, 1] = np.clip(X[n_pairs // 2:, 0] + rng.normal(0, 0.08, (n_pairs - n_pairs // 2, 8)), 0, 1)
    else:
        zk = ZZKernel(8, reps=2, bandwidth=np.full(8, 0.2))
        X = rng.uniform(0, 1, (n_pairs, 2, 8))
    from qiskit.circuit.library import zz_feature_map
    fm = zz_feature_map(8, reps=zk.reps, entanglement="linear")
    circs, exact = [], []
    for a, b in X:
        xa, xb = zk.encode(a)[0], zk.encode(b)[0]
        qa = fm.assign_parameters(xa)
        qb = fm.assign_parameters(xb)
        qc = qa.compose(qb.inverse())
        qc.measure_all()
        circs.append(qc)
        Sa, Sb = zk.states(a[None]), zk.states(b[None])
        exact.append(float(np.abs(Sa.conj() @ Sb.T)[0, 0] ** 2))
    return dict(kind="kernel", family="kernel", p=None, circuits=circs, exact=np.array(exact), reps=zk.reps)


def readout_workload(n=8):
    """Readout calibration: every qubit prepared in 0, and every qubit in 1 (on the kernel's qubits)."""
    from qiskit import QuantumCircuit
    c0 = QuantumCircuit(n)
    c0.measure_all()
    c1 = QuantumCircuit(n)
    c1.x(range(n))
    c1.measure_all()
    return dict(kind="readout", family="kernel", p=None, circuits=[c0, c1])


def build_workloads(a):
    """All circuit sets of the run, checked against the exact simulators: {name: workload}."""
    W = {}
    for k in _csv(a.workloads):
        if k not in WORKLOAD_INFO:
            sys.exit(f"unknown workload {k}; choose from {list(WORKLOAD_INFO)}")
        W[k] = kernel_workload(a.kernel_pairs) if k == "kernel" else build_qaoa_workload(k, a.instances)
        print("[build]", verify(W[k]), flush=True)
    for k in _csv(a.depth):
        if k not in W or k == "kernel":
            sys.exit(f"--depth {k}: needs the {k} QAOA workload in --workloads")
        W[f"{k}_p2"] = build_qaoa_workload(k, a.instances, inst=W[k]["instances"], p=2)
        print("[build]", verify(W[f"{k}_p2"]), flush=True)
    if "kernel" in W and not a.no_readout_cal:
        W["readout"] = readout_workload(W["kernel"]["circuits"][0].num_qubits)
    return W


def verify(W):
    """Ideal statevector of each circuit == subspace simulator / exact kernel."""
    from qiskit.quantum_info import Statevector
    if W["kind"] == "kernel":
        for qc, k in zip(W["circuits"][:5], W["exact"][:5]):
            sv = Statevector(qc.remove_final_measurements(inplace=False)).probabilities()[0]
            assert abs(sv - k) < 1e-8, (sv, k)
        return f"kernel circuits == exact fidelity ({min(5, len(W['circuits']))} checked)"
    for it, qc in zip(W["instances"][:2], W["circuits"][:2]):
        prob = it["prob"]
        sim = QAOASim(prob)
        psi = sim.state(it["gammas"], it["betas"])
        sv = Statevector(qc.remove_final_measurements(inplace=False)).data
        _, X = prob.subspace()
        idx = (X.astype(np.int64) * (1 << np.arange(prob.n))).sum(1)
        assert np.allclose(sv[idx], psi, atol=1e-8)
    return f"{W['kind']}: circuits == subspace simulator ({min(2, len(W['circuits']))} checked, n = {W['instances'][0]['prob'].n})"


def gate_stats(isa):
    ops = isa.count_ops()
    two = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))
    return dict(two_qubit=int(two), depth=int(isa.depth()), qubits=isa.num_qubits)


# ------------------------------------------------------------------ analysis of the samples
def _samples(prob, counts):
    """Measured bitstrings (qubit i = bit i), their counts, one-hot feasibility and QUBO energy."""
    keys = list(counts)
    X = np.array([[int(b) for b in k.replace(" ", "")[::-1]] for k in keys], np.int8)
    cnt = np.array([counts[k] for k in keys], float)
    feas = np.ones(len(X), bool)
    for g in prob.groups:
        feas &= X[:, g].sum(1) == 1
    return X, cnt, feas, prob.energy_bits(X)


def qaoa_metrics(w, counts_list):
    """P(feasible), P(optimum) and approximation ratio of the feasible samples (per instance, mean),
    next to the ideal circuit and uniform sampling of the feasible set."""
    res = []
    for it, c in zip(w["instances"], counts_list):
        prob = it["prob"]
        X, cnt, feas, E = _samples(prob, c)
        Ef = prob.energies
        Emin, Emax = Ef.min(), Ef.max()
        opt = feas & np.isclose(E, Emin)
        mean_feas = (cnt[feas] @ E[feas]) / max(cnt[feas].sum(), 1)
        res.append(dict(p_feasible=float(cnt[feas].sum() / cnt.sum()), p_opt=float(cnt[opt].sum() / cnt.sum()),
                        p_opt_ideal=it["p_opt"], p_opt_uniform=float(np.isclose(Ef, Emin).mean()),
                        approx_feasible=float((Emax - mean_feas) / (Emax - Emin + 1e-12)),
                        approx_ideal=it["approx"], approx_uniform=float((Emax - Ef.mean()) / (Emax - Emin + 1e-12)),
                        best_sample_optimal=bool(opt.any())))
    keys = res[0].keys()
    return {k: float(np.mean([r[k] for r in res])) for k in keys} | dict(per_instance=res)


def _n95(p):
    """Samples needed to see the optimum at least once with 95 % probability."""
    if p <= 0:
        return None
    return 1 if p >= 1 else int(math.ceil(math.log(0.05) / math.log(1 - p)))


def decision_metrics(w, counts_list):
    """The decision the robot takes from the hardware samples (the lowest-cost feasible sample,
    the classical re-ranking solve() also does) against the course baseline and the optimum."""
    rows = []
    for it, c in zip(w["instances"], counts_list):
        prob = it["prob"]
        X, cnt, feas, E = _samples(prob, c)
        Ef = prob.energies
        Emin = float(Ef.min())
        scale = max(abs(Emin), 1e-9)
        best = float(E[feas].min()) if feas.any() else None
        base = it["baseline_E"]
        p_opt = float(cnt[feas & np.isclose(E, Emin)].sum() / cnt.sum())
        rows.append(dict(layout=it["layout"], optimum=Emin, baseline=base, qpu=best,
                         qpu_gap=None if best is None else (best - Emin) / scale, baseline_gap=(base - Emin) / scale,
                         qpu_optimal=best is not None and bool(np.isclose(best, Emin)),
                         baseline_optimal=bool(np.isclose(base, Emin)),
                         qpu_better=best is not None and best < base - 1e-9 * scale,
                         qpu_worse=best is None or best > base + 1e-9 * scale,
                         samples_for_95pct=_n95(p_opt), samples_for_95pct_uniform=_n95(float(np.isclose(Ef, Emin).mean()))))
    n = len(rows)
    better, worse = sum(r["qpu_better"] for r in rows), sum(r["qpu_worse"] for r in rows)
    gaps = [r["qpu_gap"] for r in rows if r["qpu_gap"] is not None]
    n95 = [r["samples_for_95pct"] for r in rows if r["samples_for_95pct"] is not None]
    summary = dict(instances=n, baseline=BASELINE.get(w["family"], "baseline"),
                   qpu_optimal=sum(r["qpu_optimal"] for r in rows), baseline_optimal=sum(r["baseline_optimal"] for r in rows),
                   qpu_better=better, qpu_equal=n - better - worse, qpu_worse=worse,
                   mean_qpu_gap=float(np.mean(gaps)) if gaps else None,
                   mean_baseline_gap=float(np.mean([r["baseline_gap"] for r in rows])),
                   median_samples_for_95pct=float(np.median(n95)) if n95 else None,
                   median_samples_for_95pct_uniform=float(np.median([r["samples_for_95pct_uniform"] for r in rows])))
    return dict(summary=summary, per_instance=rows)


def measure_map(isa):
    """Classical bit -> physical qubit of every measurement of a transpiled circuit."""
    out = {}
    for ins in isa.data:
        if ins.operation.name == "measure":
            out[isa.find_bit(ins.clbits[0]).index] = isa.find_bit(ins.qubits[0]).index
    return out


def _marginal(counts, i, bit):
    tot = sum(counts.values())
    return sum(c for k, c in counts.items() if k.replace(" ", "")[::-1][i] == bit) / tot


def readout_model(counts0, counts1, mm0, mm1):
    """Per physical qubit: (P(read 1 | prepared 0), P(read 0 | prepared 1)) from the two calibration circuits."""
    model = {}
    for i, q in mm0.items():
        if mm1.get(i) == q:
            model[q] = (_marginal(counts0, i, "1"), _marginal(counts1, i, "0"))
    return model


def mitigated_p0(counts, mm, model):
    """P(all 0) with independent readout errors inverted qubit by qubit (tensored mitigation)."""
    rows = []
    for i in range(len(mm)):
        if mm.get(i) not in model:
            return None
        e01, e10 = model[mm[i]]
        if 1 - e01 - e10 < 0.2:                               # readout too poor to invert
            return None
        rows.append(np.linalg.inv(np.array([[1 - e01, e10], [e01, 1 - e10]]))[0])
    tot = sum(counts.values())
    s = 0.0
    for k, c in counts.items():
        bits = k.replace(" ", "")[::-1]
        s += c * np.prod([rows[i][int(bits[i])] for i in range(len(rows))])
    return s / tot


def _kernel_stats(est, ex):
    big = ex > 0.1
    return dict(kernel_mae=float(np.mean(np.abs(est - ex))), mean_kernel=float(ex.mean()),
                kernel_mae_large=float(np.mean(np.abs(est[big] - ex[big]))) if big.any() else None,
                kernel_ratio_large=float(np.mean(est[big] / ex[big])) if big.any() else None,
                n_large=int(big.sum()), corr=float(np.corrcoef(est, ex)[0, 1]) if est.std() > 0 else None)


def kernel_metrics(w, counts_list, isas, model=None):
    ex = w["exact"][:len(counts_list)]
    n = w["circuits"][0].num_qubits
    raw = np.array([c.get("0" * n, 0) / sum(c.values()) for c in counts_list])
    out = _kernel_stats(raw, ex)
    pairs = [[float(e), float(r)] for e, r in zip(ex, raw)]
    if model:
        mit = [mitigated_p0(c, measure_map(isa), model) for c, isa in zip(counts_list, isas)]
        if all(m is not None for m in mit):
            mit = np.clip(np.array(mit, float), 0.0, 1.0)
            out["mitigated"] = _kernel_stats(mit, ex)
            pairs = [[float(e), float(r), float(m)] for e, r, m in zip(ex, raw, mit)]
    out["pairs"] = pairs                                    # [exact, hardware, hardware readout-mitigated]
    return out


# ------------------------------------------------------------------ choosing the QPUs and transpiling
def esp(isa, backend):
    """Estimated success probability: product of (1 - error) over every gate and readout of the
    transpiled circuit, with the backend's calibration (the transpiler's layout already avoids the
    worst qubits; ESP compares what is left between QPUs)."""
    target = getattr(backend, "target", None)
    if target is None:
        return 1.0
    logp = 0.0
    for ins in isa.data:
        name = ins.operation.name
        if name in ("barrier", "delay") or name not in target.operation_names:
            continue
        try:
            err = target[name][tuple(isa.find_bit(q).index for q in ins.qubits)].error
        except (KeyError, TypeError, AttributeError):
            continue
        if err:
            logp += math.log(max(1.0 - err, 1e-9))
    return math.exp(logp)


def rep_delay_s(backend, us=None):
    """Repetition delay between shots [s]: the backend default, or `us` microseconds if allowed."""
    d, rng = 250e-6, None
    try:
        cfg = backend.configuration()
        d = float(cfg.default_rep_delay)
        rng = [float(x) for x in cfg.rep_delay_range]
    except Exception:                                          # noqa: BLE001
        pass
    if d > 0.01:                                               # reported in microseconds
        d, rng = d * 1e-6, [x * 1e-6 for x in rng] if rng else None
    if us is None:
        return d
    r = us * 1e-6
    if rng and not rng[0] <= r <= rng[1]:
        sys.exit(f"--rep-delay-us {us}: {getattr(backend, 'name', backend)} allows {rng[0] * 1e6:.0f}-{rng[1] * 1e6:.0f} us")
    return r


def shot_seconds(isa, backend, rep):
    """Seconds per shot: repetition delay + qubit reset + circuit duration (IBM's timing model)."""
    t = getattr(backend, "target", None)
    init = dur = 0.0
    try:
        ds = [p.duration for p in t["reset"].values() if p is not None and p.duration]
        init = float(np.median(ds)) if ds else 0.0
    except Exception:                                          # noqa: BLE001
        pass
    try:
        dur = float(isa.estimate_duration(t))
    except Exception:                                          # noqa: BLE001
        pass
    return rep + init + dur


def _job_estimate(t_shots, shots, factor=CAP_FACTOR, min_cap=MIN_CAP_S):
    detailed = JOB_OVERHEAD_S + shots * sum(t_shots)
    quick = JOB_OVERHEAD_S + QUICK_S_PER_SHOT * shots * len(t_shots)
    cons = max(detailed, quick)
    return dict(circuits=len(t_shots), executions=shots * len(t_shots), detailed_s=detailed, quick_s=quick,
                conservative_s=cons, cap_s=int(max(min_cap, math.ceil(factor * cons))))


def make_plan(W, cands, a):
    """Choose the QPU of every workload, decide what else runs where (p = 2 next to p = 1, the
    cross-check on the other QPUs, the readout calibration next to the kernel), transpile, group
    the circuits into one job per QPU and estimate the QPU time. Returns (plan, pass managers)."""
    from qiskit.transpiler import generate_preset_pass_manager

    def pm_for(backend, layout=None):
        return generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7,
                                            initial_layout=layout)

    pms = {n: pm_for(c["backend"]) for n, c in cands.items()}
    fixed = dict(kv.split("=", 1) for kv in _csv(a.assign))
    for k, q in fixed.items():
        if q not in cands:
            sys.exit(f"--assign {k}={q}: {q} is not among {list(cands)}")
    fams = [k for k, w in W.items() if w["family"] == k]       # table, rack, ik, kernel
    first, score, stats = {}, {}, {}
    for k in fams:                                             # instance 1 of every family on every QPU
        first[k] = {n: pms[n].run(W[k]["circuits"][0]) for n in cands}
        score[k] = {n: esp(first[k][n], cands[n]["backend"]) for n in cands}
        stats[k] = {n: gate_stats(first[k][n]) for n in cands}
    load = {n: 0 for n in cands}
    assign = {}
    for k in sorted(fams, key=lambda k: -min(s["two_qubit"] for s in stats[k].values())):
        if k in fixed:
            assign[k] = fixed[k]
        else:
            best = max(score[k].values())
            near = [n for n in cands if score[k][n] >= (1 - ESP_TIE) * best]
            assign[k] = min(near, key=lambda n: (load[n], cands[n]["pending"], -score[k][n]))
        load[assign[k]] += 1
    runs = {(k, assign[w["family"]]): len(w["circuits"]) for k, w in W.items()}
    for fam in _csv(a.cross):
        if fam not in assign:
            sys.exit(f"--cross {fam}: the {fam} workload is not in --workloads")
        for q in cands:
            if q != assign[fam] and a.cross_instances > 0:
                runs[(fam, q)] = min(a.cross_instances, len(W[fam]["circuits"]))
    pmk, kq = None, assign.get("kernel")
    if kq:                                                     # kernel + readout calibration on the same qubits
        lay = first["kernel"][kq].layout
        pmk = pm_for(cands[kq]["backend"], lay.initial_index_layout(filter_ancillas=True) if lay else None)
    isa = {}
    for (k, q), m in runs.items():
        circs = W[k]["circuits"][:m]
        if W[k]["family"] == "kernel" and q == kq:
            isa[(k, q)] = [pmk.run(c) for c in circs]
        else:
            isa[(k, q)] = [first[k][q] if (k in first and i == 0) else pms[q].run(c) for i, c in enumerate(circs)]
    jobs = {}
    for (k, q) in runs:
        jobs.setdefault(q, []).extend((k, i) for i in range(len(isa[(k, q)])))
    rep = {n: rep_delay_s(cands[n]["backend"], a.rep_delay_us) for n in cands}
    t_shot = {kq_: [shot_seconds(c, cands[kq_[1]]["backend"], rep[kq_[1]]) for c in v] for kq_, v in isa.items()}
    run_esp = {kq_: [esp(c, cands[kq_[1]]["backend"]) for c in v] for kq_, v in isa.items()}
    est = {q: _job_estimate([t_shot[(k, q)][i] for k, i in items], a.shots) for q, items in jobs.items()}
    probe = None
    if a.probes > 0 and "ik" in W:
        q = assign["ik"]
        probe = dict(kind="ik", qpu=q, calls=a.probes, shots=a.probe_shots,
                     **_job_estimate([t_shot[("ik", q)][0]], a.probe_shots, min_cap=MIN_PROBE_CAP_S))
    plan = dict(assign=assign, esp=score, stats=stats, runs=runs, isa=isa, jobs=jobs, t_shot=t_shot, run_esp=run_esp,
                rep_delay=rep, est=est, probe=probe, family={k: w["family"] for k, w in W.items()},
                qpus=list(cands), shots=a.shots, snapshot=not any(c["live"] for c in cands.values()))
    return plan, pms


def plan_totals(plan):
    """(expected, conservative) QPU seconds of the whole plan, probes included."""
    lo = sum(e["detailed_s"] for e in plan["est"].values())
    hi = sum(e["conservative_s"] for e in plan["est"].values())
    pr = plan.get("probe")
    if pr:
        lo, hi = lo + pr["calls"] * pr["detailed_s"], hi + pr["calls"] * pr["conservative_s"]
    return lo, hi


def _runs_text(plan, q):
    parts = []
    for (k, q2), m in plan["runs"].items():
        if q2 == q:
            fam = plan["family"][k]
            tag = " (readout cal.)" if k == "readout" else " (cross-check)" if plan["assign"][fam] != q else ""
            parts.append(f"{k} x{m}{tag}")
    return ", ".join(parts)


def _span(lo, hi):
    a, b = round(lo), round(hi)
    return f"{a}" if a == b else f"{a}-{b}"


def print_plan(plan, cands):
    qs = plan["qpus"]
    src = "offline calibration snapshots" if plan["snapshot"] else "today's calibration"
    print(f"[assign] estimated success probability of instance 1 on each QPU ({src}); higher is better")
    print("  workload" + "".join(f"{q:>24s}" for q in qs) + "   -> runs on")
    for k in plan["assign"]:
        cells = "".join(f"{plan['esp'][k][q]:>15.3f} ({plan['stats'][k][q]['two_qubit']:>3d} CZ)" for q in qs)
        print(f"  {k:8s}{cells}   -> {plan['assign'][k]}")
    print(f"[jobs] one Sampler job per QPU, {plan['shots']} shots per circuit:")
    for q, items in plan["jobs"].items():
        e = plan["est"][q]
        print(f"  {q:14s} {e['circuits']:3d} circuits  about {_span(e['detailed_s'], e['conservative_s'])} QPU-s: "
              f"{_runs_text(plan, q)}")
        if not plan["snapshot"] and cands[q]["pending"]:
            print(f"  {'':14s} {cands[q]['pending']} jobs ahead in the queue")
    pr = plan.get("probe")
    if pr:
        print(f"  {pr['qpu']:14s} then the IK decision {pr['calls']}x as its own job ({pr['shots']} shots), each "
              f"submitted when the previous answer is back: about {_span(pr['detailed_s'], pr['conservative_s'])} QPU-s each")
    lo, hi = plan_totals(plan)
    worst = sum(e["cap_s"] for e in plan["est"].values()) + (pr["calls"] * pr["cap_s"] if pr else 0)
    print(f"  total: about {_span(lo, hi)} QPU-seconds (IBM model: 2 s per job + about "
          f"{1e6 * np.mean([t for v in plan['t_shot'].values() for t in v]):.0f}-350 us per shot); "
          f"worst case, if every job ran until IBM stops it: {worst} s")


# ------------------------------------------------------------------ circuit pictures
def overview(w):
    """Instance 1 of a workload with its gates grouped into labelled blocks. The block circuit is
    checked against the gate-level circuit (identical statevector) before it is drawn."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    src = w["circuits"][0]
    body = QuantumCircuit(src.num_qubits, global_phase=src.global_phase)
    for ins in src.data:                                    # build order (remove_final_measurements reorders)
        if ins.operation.name not in ("barrier", "measure"):
            body.append(ins.operation, [src.find_bit(q).index for q in ins.qubits])
    ops = list(body.data)

    def idx(ins):
        return [body.find_bit(q).index for q in ins.qubits]

    keys = []
    if w["family"] == "kernel":
        from qiskit.circuit.library import zz_feature_map
        n_fm = sum(1 for ins in zz_feature_map(body.num_qubits, reps=w["reps"], entanglement="linear").data
                   if ins.operation.name != "barrier")
        keys = [("map",) if j < n_fm else ("inverse",) for j in range(len(ops))]
    else:
        prob = w["instances"][0]["prob"]
        grp = {q: gi for gi, g in enumerate(prob.groups) for q in g}
        stage, layer = "prep", 0
        for ins in ops:
            g0 = grp.get(idx(ins)[0], "free")
            if ins.operation.name in ("rz", "rzz"):
                layer += stage == "mix"
                stage = "cost"
                keys.append(("cost", layer))
            elif stage == "prep":
                keys.append(("prep", g0))
            else:
                stage = "mix"
                keys.append(("mix", layer, g0))
    blocks = []                                             # consecutive instructions with the same key
    for key, ins in zip(keys, ops):
        if blocks and blocks[-1][0] == key:
            blocks[-1][1].append(ins)
        else:
            blocks.append((key, [ins]))
    ov = QuantumCircuit(body.num_qubits)
    ov.global_phase = body.global_phase
    for key, insts in blocks:
        qs = sorted({q for ins in insts for q in idx(ins)})
        loc = {q: i for i, q in enumerate(qs)}
        sub = QuantumCircuit(len(qs))
        for ins in insts:
            sub.append(ins.operation, [loc[q] for q in idx(ins)])
        ov.append(sub.to_gate(label=_block_label(w, key, insts, len(qs))), qs)
    assert Statevector(ov).equiv(Statevector(body)), f"{w['kind']}: block view differs from the circuit"
    return ov


def _block_label(w, key, insts, n):
    if key[0] == "map":
        return "ZZ feature map U(x)"
    if key[0] == "inverse":
        return "inverse map U(x')†"
    it = w["instances"][0]
    if key[0] == "cost":
        n_rz = sum(1 for i in insts if i.operation.name == "rz")
        return f"cost layer {key[1] + 1} exp(-iγC), γ = {it['gammas'][key[1]]:.3f}: {n_rz} RZ + {len(insts) - n_rz} RZZ"
    if key[0] == "mix":
        b = it["betas"][key[1]]
        return f"RX(2β) mixer, β = {b:.3f}" if key[2] == "free" else f"XY ring mixer, β = {b:.3f}"
    g = key[1]                                              # state preparation
    if g == "free":
        return "pose-used bits z: RY to |+>"
    what = {"table": f"dish {g}: W state over {n} poses", "rack": f"dish {g}: W state over {n} slots",
            "ik": f"waypoint {IK.WAYPOINTS[g] if g < len(IK.WAYPOINTS) else g}: W state over {n} IK solutions"}
    return what.get(w["family"], f"group {g}: W state")


def draw_circuits(W, plan, fig_dir):
    """Three pictures per workload: block overview, gate-level logical circuit, transpiled circuit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    snap = " (offline calibration snapshot)" if plan["snapshot"] else ""
    saved = []
    for k, w in W.items():
        if k == "readout":
            continue
        qc, q = w["circuits"][0], plan["assign"][w["family"]]
        isa = plan["isa"][(k, q)][0]
        st = gate_stats(isa)
        ops = ", ".join(f"{v} {g}" for g, v in qc.count_ops().items() if g not in ("barrier", "measure"))
        us, rep_us = 1e6 * (plan["t_shot"][(k, q)][0] - plan["rep_delay"][q]), 1e6 * plan["rep_delay"][q]
        info = WORKLOAD_INFO[w["family"]] + (f" (QAOA p = {w['p']})" if w["p"] else "")
        for old in fig_dir.glob(f"{k}_3_isa_*.png"):           # picture of an earlier assignment
            old.unlink()
        pics = [
            (overview(w), f"{k}_1_overview.png", dict(fold=-1),
             f"{k}: {info}\nblock view of instance 1 ({qc.num_qubits} qubits); "
             f"each block is a group of gates of {k}_2_logical.png; at the end every qubit is measured"),
            (qc, f"{k}_2_logical.png", dict(fold=30),
             f"{k}: gate-level circuit of instance 1 ({qc.num_qubits} qubits: {ops})"),
            (isa, f"{k}_3_isa_{q}.png", dict(fold=48, idle_wires=False),
             f"{k}: what {q} runs{snap}: native gates, {st['two_qubit']} CZ, depth {st['depth']}; one shot = "
             f"{us:.1f} µs (reset + gates + readout) + {rep_us:.0f} µs repetition delay\n"
             f"q_i ↦ n: logical qubit i sits on physical qubit n"),
        ]
        for circ, name, kw, title in pics:
            fig = circ.draw(output="mpl", scale=0.7, **kw)
            fig.axes[0].set_title(title, loc="left", fontsize=12, pad=22)
            fig.savefig(fig_dir / name, dpi=110, bbox_inches="tight")
            plt.close(fig)
            saved.append(fig_dir / name)
    print(f"[draw] {len(saved)} circuit pictures in {fig_dir}")
    return saved


# ------------------------------------------------------------------ decision rate
def decision_rates(plan, timing=None, probes=None):
    """For each quantum decision of the robot: seconds per call on its QPU (per-job overhead +
    circuits x shots x seconds per shot, or measured directly by the probes), the fastest repeat
    rate, and the loop it fits in. Without measurements, estimates from the calibration."""
    rows = {}
    for k, (what, n_circ, shots, period) in DECISIONS.items():
        if k not in plan["assign"]:
            continue
        q = plan["assign"][k]
        t_shot, over, queue, src = float(np.mean(plan["t_shot"][(k, q)])), JOB_OVERHEAD_S, None, "estimate"
        tm = (timing or {}).get(q) or {}
        if tm.get("qpu_seconds"):
            t_shot *= tm.get("shot_scale", 1.0)
            over, queue, src = tm["overhead_s"], tm.get("queue_s"), "measured in the main job"
        lat = over + n_circ * shots * t_shot
        wall = None
        if k == "ik" and probes:
            qs = [p["qpu_seconds"] for p in probes if p.get("qpu_seconds")]
            ws = [p["wall_s"] for p in probes if p.get("wall_s")]
            if qs:
                lat, src = float(np.mean(qs)), f"measured: {len(qs)} single-decision jobs"
            if ws:
                wall = float(np.mean(ws))
        step = next((r for r in STEP_RATES_HZ if lat <= 1.0 / r), None)
        if period == 0.0:
            runs_hz = step
            verdict = (f"on the QPU inside a {step:g} Hz decision step" if step else
                       f"stays classical in the decision step (the QPU could refresh it every {lat:.1f} s at most)")
        elif lat <= period:
            runs_hz = 1.0 / period
            verdict = f"on the QPU {PERIOD_NAME[period]}: {lat:.1f} s of the {period:.0f} s available"
        else:
            runs_hz = 1.0 / lat
            verdict = f"too slow for {PERIOD_NAME[period]}: one call takes {lat:.0f} s"
        rows[k] = dict(decision=what, qpu=q, circuits=n_circ, shots=shots, seconds_per_call=lat, overhead_s=over,
                       seconds_per_shot=t_shot, max_rate_hz=1.0 / lat, queue_s=queue, wall_s_per_call=wall,
                       max_rate_hz_wall_clock=None if wall is None else 1.0 / wall,
                       fits_step={f"{r:g} Hz": lat <= 1.0 / r for r in STEP_RATES_HZ}, needed=PERIOD_NAME[period],
                       runs_at_hz=runs_hz, verdict=verdict, source=src)
    if not rows:
        return rows, {}
    fastest = max(r["max_rate_hz"] for r in rows.values())
    step = next((r for r in STEP_RATES_HZ if r <= fastest), None)
    if step:
        why = f"the fastest QPU call ({1 / fastest * 1e3:.0f} ms) fits a {step:g} Hz step"
    else:
        slowest_step = STEP_RATES_HZ[-1]
        why = (f"the fastest QPU call takes {1 / fastest:.2f} s ({fastest:.2f} Hz), {slowest_step / fastest:.0f}x "
               f"a {slowest_step:g} Hz step ({1e3 / slowest_step:.0f} ms): the decision step stays classical at "
               f"{DEFAULT_STEP_HZ:g} Hz and the QPU answers asynchronously (task plan, IK selection) at most at {fastest:.2f} Hz")
    summary = dict(fastest_quantum_call_hz=fastest, fastest_call_s=1.0 / fastest,
                   decision_step_hz=step or DEFAULT_STEP_HZ, qpu_inside_decision_step=step is not None, reason=why,
                   source="measured" if any(r["source"] != "estimate" for r in rows.values()) else "estimate")
    ws = [p["wall_s"] for p in (probes or []) if p.get("wall_s")]
    if ws:
        summary["closed_loop"] = dict(calls=len(ws), wall_s=float(sum(ws)), decisions_per_minute=60.0 * len(ws) / sum(ws),
                                      note="IK decision submitted again as soon as the previous answer arrived "
                                           "(submit -> answer, queue included): what the robot would get")
    return rows, summary


def print_rates(rows, summary):
    if not rows:
        return
    print(f"[decision rate] QPU-locked seconds per call ({summary['source']}); a shared-queue wait comes on top:")
    print(f"  {'workload':8s} {'QPU':14s} {'circuits x shots':>16s} {'s/call':>7s} {'max Hz':>7s}  "
          f"{'fits 100/50/25 Hz':17s}  -> runs")
    for k, r in rows.items():
        fits = "/".join("yes" if v else "no" for v in r["fits_step"].values())
        extra = f"   (wall clock {r['wall_s_per_call']:.0f} s per call)" if r.get("wall_s_per_call") else (
            f"   (queue {r['queue_s']:.0f} s)" if r.get("queue_s") is not None else "")
        call = f"{r['circuits']} x {r['shots']}"
        print(f"  {k:8s} {r['qpu']:14s} {call:>16s} {r['seconds_per_call']:>7.2f} {r['max_rate_hz']:>7.2f}  "
              f"{fits:17s}  {r['verdict']}{extra}")
    if summary.get("closed_loop"):
        cl = summary["closed_loop"]
        print(f"  closed loop: {cl['calls']} IK decisions in {cl['wall_s']:.0f} s of wall-clock time (submit -> answer, "
              f"queue included) = {cl['decisions_per_minute']:.1f} decisions per minute")
    print(f"  => decision step {summary['decision_step_hz']:g} Hz: {summary['reason']}")


# ------------------------------------------------------------------ QPU-time guard
def check_budget(plan, a, service):
    """Refuse plans that could use too much QPU time and set every job's max_execution_time so that,
    together, they fit in the time left. Returns the seconds left on the account."""
    lo, hi = plan_totals(plan)
    left, src = a.budget_s, "--budget-s"
    if left is None:
        left, src = account_seconds_left(service), "IBM account"
    if left is None:
        left, src = float(QPU_SECONDS_LEFT), "6 min 51 s noted on 2026-12-04"
    if hi > a.max_qpu_s:
        sys.exit(f"estimate {hi:.0f} s is above --max-qpu-s {a.max_qpu_s:.0f}; nothing was submitted")
    if BUDGET_SAFETY * hi > left:
        sys.exit(f"not enough QPU time left for a safe run ({BUDGET_SAFETY:g} x {hi:.0f} s > {left:.0f} s): buy more "
                 f"time or use --profile lean / lower --shots; nothing was submitted")
    pr = plan.get("probe")
    entries = [(e, 1) for e in plan["est"].values()] + ([(pr, pr["calls"])] if pr else [])

    def worst(key="cap_s"):
        return sum(n * e[key] for e, n in entries)

    for e, _ in entries:                                       # a cap never goes below 1.3 x the job's estimate
        e["floor_s"] = int(math.ceil(1.3 * e["conservative_s"]))
    room = 0.9 * left
    if worst() > room:                                         # move every cap from its wish towards its floor
        F, D = worst("floor_s"), worst()
        t = min(max((room - F) / (D - F), 0.0), 1.0) if D > F else 0.0
        for e, _ in entries:
            e["cap_s"] = int(e["floor_s"] + t * (e["cap_s"] - e["floor_s"]))
    if worst() > left:
        sys.exit(f"the jobs' safety caps ({worst()} s) do not fit in the {left:.0f} s left; nothing was submitted")
    print(f"[budget] this run: about {_span(lo, hi)} QPU-s; left on the account: {left:.0f} s ({src}); "
          f"after the run about {left - hi:.0f} s. Worst case, if every job ran to its cap: {worst()} s")
    return left


# ------------------------------------------------------------------ running the jobs
def make_sampler(backend, a, shots, cap=None):
    if a.sampler == "executor":
        from qiskit_ibm_runtime.executor_sampler import Sampler
    else:
        from qiskit_ibm_runtime import SamplerV2 as Sampler
    s = Sampler(mode=backend)
    o = s.options
    o.default_shots = shots
    o.dynamical_decoupling.enable = not a.no_dd
    o.twirling.enable_gates = False                     # twirling multiplies the circuits (QPU time)
    o.twirling.enable_measure = False
    if a.rep_delay_us is not None:
        o.execution.rep_delay = a.rep_delay_us * 1e-6
    if cap:
        o.max_execution_time = int(cap)
    return s


def run_job(backend, a, circs, shots, cap, label):
    """Submit one Sampler job (if IBM refuses the cap, again without it: a refused job uses no QPU time)."""
    try:
        return make_sampler(backend, a, shots, cap).run(circs, shots=shots), cap
    except Exception as err:                                   # noqa: BLE001
        if not (cap and "max_execution_time" in str(err)):
            raise
        print(f"[submit] {label}: IBM refused max_execution_time={cap} ({err}); submitting without it")
        return make_sampler(backend, a, shots).run(circs, shots=shots), None


def submit(plan, cands, a, report, save_to=None, W=None):
    """One Sampler job per QPU with all of its circuits. Job ids are saved right away."""
    jobs = {}
    for q, items in plan["jobs"].items():
        circs = [plan["isa"][(k, q)][i] for k, i in items]
        try:
            job, cap = run_job(cands[q]["backend"], a, circs, plan["shots"],
                               plan["est"][q]["cap_s"] if cands[q]["live"] else None, q)
        except BaseException:
            if jobs and save_to:
                print(f"[submit] {q} failed; the jobs already submitted ({', '.join(jobs)}) are saved in {save_to}: "
                      f"collect them with python main.py --retrieve")
            raise
        jobs[q] = job
        report["jobs"][q].update(job_id=job.job_id(), cap_qpu_s=cap, submitted=datetime.now().isoformat(timespec="seconds"))
        print(f"[submit] {q}: job {job.job_id()}  ({len(circs)} circuits x {plan['shots']} shots"
              + (f", stopped by IBM after {cap} QPU-s)" if cap else ")"), flush=True)
        if save_to:
            save_to.parent.mkdir(parents=True, exist_ok=True)
            with open(save_to, "wb") as f:
                pickle.dump(dict(plan=plan, W=W, report=report, tag=report["tag"]), f)
    if save_to:
        print(f"[submit] job ids saved in {save_to}; if this window closes, collect with: python main.py --retrieve")
    return jobs


def wait_for(job, label, poll=10.0):
    """Block until the job is final, printing each status change (queue, running, done)."""
    t1, last = time.time(), None
    while True:
        try:
            st = str(job.status()).split(".")[-1].upper()
        except Exception:                                      # noqa: BLE001
            st = "UNKNOWN"
        if st != last:
            print(f"[wait] {label}: {st.lower()} ({time.time() - t1:.0f} s)", flush=True)
            last = st
        if st in ("DONE", "ERROR", "CANCELLED", "FAILED", "UNKNOWN"):
            return job.result()
        time.sleep(poll)


def _ts(v):
    if v is None or isinstance(v, datetime):
        return v
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def _dt(a, b):
    try:
        return (b - a).total_seconds()
    except TypeError:
        return None


def _spans(res):
    for path in (("execution", "execution_spans"), ("executor", "execution_spans"), ("execution_spans",)):
        v = res.metadata
        try:
            for p in path:
                v = v[p]
            if len(v):
                return v
        except (KeyError, TypeError):
            continue
    return None


def _usage(job):
    """(QPU seconds charged or None, job metrics)."""
    m = {}
    try:
        m = job.metrics() or {}
    except Exception:                                          # noqa: BLE001
        pass
    qpu_s = None
    try:
        qpu_s = float(job.usage() or 0) or None
    except Exception:                                          # noqa: BLE001
        pass
    if not qpu_s:
        u = m.get("usage") or {}
        qpu_s = u.get("quantum_seconds") or u.get("qpu_charge_time_seconds") or None
    return qpu_s, m


def job_timing(job, res, t_shots, shots, live=False):
    """QPU seconds charged, queue time, execution window and per-job overhead of a finished job."""
    qpu_s, m = _usage(job)
    for _ in range(6 if live else 0):                          # IBM finalises the usage shortly after the job
        if qpu_s:
            break
        time.sleep(5)
        qpu_s, m = _usage(job)
    ts = {k: _ts((m.get("timestamps") or {}).get(k)) for k in ("created", "running", "finished")}
    model_exec = shots * sum(t_shots)
    out = dict(qpu_seconds=qpu_s, queue_s=_dt(ts["created"], ts["running"]), run_s=_dt(ts["running"], ts["finished"]),
               model_exec_s=model_exec, **{k: (v.isoformat() if v else None) for k, v in ts.items()})
    spans = _spans(res)
    exec_s = n_exec = None
    if spans is not None:
        try:
            exec_s = float(sum(s.duration for s in spans))
            n_exec = int(sum(s.size for s in spans))
            out.update(exec_s=exec_s, executed_shots=n_exec)
        except Exception:                                      # noqa: BLE001
            exec_s = None
    if qpu_s:
        if exec_s:
            per_shot = exec_s / max(n_exec or shots * len(t_shots), 1)
            out["overhead_s"] = max(qpu_s - exec_s, 0.0)
            out["shot_scale"] = float(np.clip(per_shot / (model_exec / (shots * len(t_shots))), 0.2, 5.0))
        else:
            out["overhead_s"] = max(qpu_s - model_exec, 0.0)
            out["shot_scale"] = 1.0
    return out


def collect(jobs, plan, report, live):
    """Wait for the jobs; returns the counts {(workload, qpu): [counts per instance]}, the timing of
    every job and whether all jobs were waited for (False after Ctrl+C)."""
    counts = {kq: [None] * len(v) for kq, v in plan["isa"].items()}
    timing = {}
    try:
        for q, job in jobs.items():
            items = plan["jobs"][q]
            print(f"[wait] {q}: job {job.job_id()} (Ctrl+C stops waiting, not the job)", flush=True)
            t1 = time.time()
            try:
                res = wait_for(job, q, 10.0 if live else 0.5)
                got = [r.data.meas.get_counts() for r in res]
            except KeyboardInterrupt:
                raise
            except Exception as err:                           # noqa: BLE001
                print(f"[error] {q}: job {job.job_id()} gave no samples: {err}")
                report["jobs"][q]["error"] = str(err)
                continue
            for (k, i), c in zip(items, got):
                counts[(k, q)][i] = c
            timing[q] = job_timing(job, res, [plan["t_shot"][(k, q)][i] for k, i in items], plan["shots"], live)
            report["jobs"][q].update(timing[q], waited_s=time.time() - t1)
            tq = timing[q]
            print(f"[done] {q}: " + (f"{tq['qpu_seconds']:.1f} QPU-s charged (estimated "
                                     f"{plan['est'][q]['detailed_s']:.1f}), queue {tq['queue_s'] or 0:.0f} s"
                                     if tq.get("qpu_seconds") else "local simulation"), flush=True)
    except KeyboardInterrupt:
        print("\n[stop] stopped waiting. The jobs keep running on IBM (and use QPU time as planned); "
              "collect them later with: python main.py --retrieve")
        return counts, timing, False
    return counts, timing, True


def run_probes(plan, cands, a, report, live, W):
    """The IK decision as the robot would call it: one job, wait for the answer, decode the chain,
    next job. Measures QPU seconds and wall-clock seconds per decision, and whether the chain the
    QPU returned is the optimal one."""
    pr = plan.get("probe")
    if not pr:
        return []
    q = pr["qpu"]
    isa = plan["isa"][("ik", q)][0]
    first = dict(family="ik", instances=W["ik"]["instances"][:1])
    out = []
    try:
        for c in range(pr["calls"]):
            label = f"{q} IK decision {c + 1}/{pr['calls']}"
            t1 = time.time()
            job, cap = run_job(cands[q]["backend"], a, [isa], pr["shots"], pr["cap_s"] if live else None, label)
            res = wait_for(job, label, 2.0 if live else 0.5)
            wall = time.time() - t1
            dec = decision_metrics(first, [res[0].data.meas.get_counts()])["per_instance"][0]
            tm = job_timing(job, res, [plan["t_shot"][("ik", q)][0]], pr["shots"], live)
            row = dict(call=c + 1, job_id=job.job_id(), wall_s=wall, qpu_seconds=tm.get("qpu_seconds"),
                       queue_s=tm.get("queue_s"), cap_qpu_s=cap, chain_optimal=dec["qpu_optimal"],
                       chain_gap=dec["qpu_gap"], baseline_gap=dec["baseline_gap"])
            report["probes"].append(row)
            out.append(row)
            print(f"[probe] {label}: answer after {wall:.1f} s"
                  + (f" ({tm['qpu_seconds']:.1f} QPU-s, queue {tm['queue_s'] or 0:.0f} s)" if tm.get("qpu_seconds") else "")
                  + f"; chain {'optimal' if dec['qpu_optimal'] else 'not optimal'}", flush=True)
    except KeyboardInterrupt:
        print("\n[stop] probes stopped; no further probe job was submitted")
    return out


def analyse_all(W, plan, counts, report):
    """Fill the report: per-workload metrics, the robot's decisions, depth study, QPU cross-check, kernel."""
    A = plan["assign"]

    def full(k, q, m=None):
        cl = counts.get((k, q))
        if not cl or any(c is None for c in cl[:m]):
            return None
        return cl[:m]

    model = None
    kq = A.get("kernel")
    if "readout" in W and kq and full("readout", kq):
        c0, c1 = full("readout", kq)
        i0, i1 = plan["isa"][("readout", kq)]
        model = readout_model(c0, c1, measure_map(i0), measure_map(i1))
        report["kernel_readout"] = {str(q): dict(p_read1_prep0=e01, p_read0_prep1=e10) for q, (e01, e10) in model.items()}
    for k, w in W.items():
        if k == "readout":
            continue
        q = A[w["family"]]
        cl = full(k, q)
        if not cl:
            continue
        if w["family"] == "kernel":
            report["workloads"][k].update(kernel_metrics(w, cl, plan["isa"][(k, q)], model))
        else:
            report["workloads"][k].update(qaoa_metrics(w, cl))
            if w["p"] == 1:
                report["decisions"][k] = decision_metrics(w, cl)
    for k, w in W.items():                                     # depth: p = 2 next to p = 1 on the same QPU
        if w.get("p") == 2 and "p_opt" in report["workloads"].get(k, {}) and "p_opt" in report["workloads"].get(w["family"], {}):
            keys = ("p_feasible", "p_opt", "p_opt_ideal", "approx_feasible", "approx_ideal", "two_qubit_mean", "esp")
            report["depth_study"][w["family"]] = {f"p={p}": {x: report["workloads"][kk].get(x) for x in keys}
                                                  for p, kk in ((1, w["family"]), (2, k))}
    cross_fams = {plan["family"][k] for (k, q) in plan["runs"] if k != "readout" and q != A[plan["family"][k]]}
    for fam in cross_fams:                                     # the same instances on every QPU
        m = min(v for (k, _q), v in plan["runs"].items() if k == fam)
        rows = {}
        for q in plan["qpus"]:
            cl = full(fam, q, m) if (fam, q) in plan["runs"] else None
            if not cl:
                continue
            if fam == "kernel":
                met = kernel_metrics(W[fam], cl, plan["isa"][(fam, q)][:m])
                score = -met["kernel_mae"]
            else:
                met = qaoa_metrics(W[fam], cl)
                score = met["p_feasible"]
            met.pop("per_instance", None)
            met.pop("pairs", None)
            rows[q] = dict(esp=float(np.mean(plan["run_esp"][(fam, q)][:m])), home=q == A[fam],
                           two_qubit_mean=float(np.mean([gate_stats(c)["two_qubit"] for c in plan["isa"][(fam, q)][:m]])),
                           measured_score=score, **met)
        if len(rows) > 1:
            by_esp = sorted(rows, key=lambda q: -rows[q]["esp"])
            by_meas = sorted(rows, key=lambda q: -rows[q]["measured_score"])
            report["cross_qpu"][fam] = dict(instances=m, per_qpu=rows, ranked_by_esp=by_esp, ranked_by_measurement=by_meas,
                                            measured_by="p_feasible" if fam != "kernel" else "kernel_mae",
                                            same_best_qpu=by_esp[0] == by_meas[0], same_order=by_esp == by_meas)


def _f(x, fmt=".3f"):
    return "n/a" if x is None else format(x, fmt)


def print_results(report):
    for k, m in report["workloads"].items():
        if "p_feasible" in m:
            print(f"[result] {k} on {m['qpu']}: P(feasible) {m['p_feasible']:.3f}, P(optimum) {m['p_opt']:.4f} "
                  f"(ideal {m['p_opt_ideal']:.4f}, uniform {m['p_opt_uniform']:.4f}), approx. ratio "
                  f"{m['approx_feasible']:.3f} (ideal {m['approx_ideal']:.3f}, uniform {m['approx_uniform']:.3f})")
        elif "kernel_mae" in m:
            s = f"[result] kernel on {m['qpu']}: MAE {m['kernel_mae']:.4f}, corr {_f(m['corr'])}"
            if m.get("mitigated"):
                s += f"; readout-mitigated MAE {m['mitigated']['kernel_mae']:.4f}, corr {_f(m['mitigated']['corr'])}"
            print(s)
    for k, d in report["decisions"].items():
        s = d["summary"]
        print(f"[decision] {k}: plan from the QPU samples is optimal in {s['qpu_optimal']}/{s['instances']} layouts "
              f"({s['baseline']}: {s['baseline_optimal']}/{s['instances']}); QPU better / equal / worse than "
              f"{s['baseline']}: {s['qpu_better']}/{s['qpu_equal']}/{s['qpu_worse']}")
    for fam, d in report["depth_study"].items():
        a, b = d["p=1"], d["p=2"]
        print(f"[depth] {fam}: P(optimum) {a['p_opt']:.4f} at p=1 -> {b['p_opt']:.4f} at p=2 on the QPU "
              f"(ideal {a['p_opt_ideal']:.4f} -> {b['p_opt_ideal']:.4f}); P(feasible) {a['p_feasible']:.3f} -> "
              f"{b['p_feasible']:.3f}; {a['two_qubit_mean']:.0f} -> {b['two_qubit_mean']:.0f} CZ")
    for fam, d in report["cross_qpu"].items():
        print(f"[QPU choice] {fam}: predicted {' > '.join(d['ranked_by_esp'])}; measured ({d['measured_by']}) "
              f"{' > '.join(d['ranked_by_measurement'])} -> "
              + ("same order" if d["same_order"] else "same best QPU" if d["same_best_qpu"] else "different best QPU"))


def finish(report, plan, timing, probes, out, service=None):
    """Decision rates, QPU time used, save."""
    rows, summary = decision_rates(plan, timing, probes)
    report["decision_rates"] = dict(per_workload=rows, summary=summary)
    print_rates(rows, summary)
    used = sum(t.get("qpu_seconds") or 0.0 for t in timing.values()) + sum(p.get("qpu_seconds") or 0.0 for p in probes)
    report["qpu_seconds_used"] = used
    if used:
        left = account_seconds_left(service) if service is not None else None
        report["qpu_seconds_left_after"] = left
        print(f"[usage] this run used {used:.1f} QPU-s" + (f"; IBM says {left:.0f} s are left" if left is not None else ""))
        _save(dict(created=report["created"], qpus=report["assignment"], per_workload=rows, summary=summary,
                   probes=report["probes"]), "qpu_decision_rates.json", out)
    report["total_wall"] = time.time() - report.get("_t0", time.time())
    _save(report, f"hardware_{report['tag']}.json", out)
    return report


def base_report(W, plan, a, tag):
    rep = dict(tag=tag, profile=a.profile, created=datetime.now().isoformat(timespec="seconds"), shots=a.shots,
               calibration="offline snapshot" if plan["snapshot"] else "live", qpus=plan["qpus"],
               assignment=plan["assign"], dynamical_decoupling=not a.no_dd, twirling=False,
               rep_delay_us={q: v * 1e6 for q, v in plan["rep_delay"].items()},
               workloads={}, decisions={}, depth_study={}, cross_qpu={}, jobs={}, probes=[])
    for k, w in W.items():
        if k == "readout":
            continue
        q = plan["assign"][w["family"]]
        st = [gate_stats(c) for c in plan["isa"][(k, q)]]
        rep["workloads"][k] = dict(qpu=q, p=w["p"], instances=len(st), qubits=w["circuits"][0].num_qubits,
                                   two_qubit_mean=float(np.mean([s["two_qubit"] for s in st])),
                                   depth_mean=float(np.mean([s["depth"] for s in st])),
                                   esp=float(np.mean(plan["run_esp"][(k, q)])))
        if k == w["family"]:
            rep["workloads"][k].update(esp_by_qpu=plan["esp"][k],
                                       two_qubit_by_qpu={n: s["two_qubit"] for n, s in plan["stats"][k].items()})
    for q in plan["jobs"]:
        e = plan["est"][q]
        rep["jobs"][q] = dict(runs=_runs_text(plan, q), circuits=e["circuits"], est_qpu_s=e["detailed_s"],
                              est_qpu_s_conservative=e["conservative_s"], cap_qpu_s=e["cap_s"])
    lo, hi = plan_totals(plan)
    rep["estimated_qpu_seconds"], rep["estimated_qpu_seconds_conservative"] = lo, hi
    rows, summary = decision_rates(plan)
    rep["decision_rates"] = dict(per_workload=rows, summary=summary)
    return rep


def retrieve(path, out):
    """Collect the jobs of an earlier submission (nothing is resubmitted, no new QPU time)."""
    if not path.exists():
        sys.exit(f"no submission saved at {path}")
    with open(path, "rb") as f:
        sub = pickle.load(f)
    service = connect()
    report, plan, W = sub["report"], sub["plan"], sub["W"]
    report["_t0"] = time.time()
    jobs = {}
    for q, j in report["jobs"].items():
        if j.get("job_id"):
            jobs[q] = service.job(j["job_id"])
            print(f"[retrieve] {q}: job {j['job_id']} is {jobs[q].status()}")
    counts, timing, done = collect(jobs, plan, report, live=True)
    if not done:
        _save(report, f"hardware_{report['tag']}.json", out)
        return report
    analyse_all(W, plan, counts, report)
    print_results(report)
    return finish(report, plan, timing, report.get("probes", []), out, service)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _save(obj, name, out):
    out.mkdir(parents=True, exist_ok=True)
    obj = {k: v for k, v in obj.items() if not k.startswith("_")}
    with open(out / name, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    print("saved", out / name)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="ibm", help="ibm (the QPUs in --qpus) | ibm:<name> | fake | fake:<FakeName> | aer")
    ap.add_argument("--qpus", default=",".join(QPUS))
    ap.add_argument("--profile", choices=tuple(PROFILES), default="showcase",
                    help="showcase: the hardware study (about 2 QPU-min); lean: the minimal run (about 25 QPU-s)")
    ap.add_argument("--save-account", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="offline: snapshots of the QPUs, nothing is submitted")
    ap.add_argument("--plan", action="store_true", help="like --dry-run with today's calibration (signs in, no QPU time)")
    ap.add_argument("--retrieve", nargs="?", const="", default=None, help="collect a saved submission (no new QPU time)")
    ap.add_argument("--yes", action="store_true", help="do not ask before submitting")
    ap.add_argument("--workloads", default="table,rack,ik,kernel")
    ap.add_argument("--shots", type=int, default=None, help="shots per circuit (profile: 4096 / 1024)")
    ap.add_argument("--instances", type=int, default=None, help="instances per QAOA workload (profile: 6 / 3)")
    ap.add_argument("--kernel-pairs", type=int, default=None)
    ap.add_argument("--depth", default=None, help="QAOA workloads also run at p = 2, e.g. table,ik or none")
    ap.add_argument("--cross", default=None, help="workloads also run on the other QPUs, e.g. table,rack,ik or none")
    ap.add_argument("--cross-instances", type=int, default=None)
    ap.add_argument("--probes", type=int, default=None, help="IK decisions as their own jobs, in a row (0 = none)")
    ap.add_argument("--probe-shots", type=int, default=None)
    ap.add_argument("--no-readout-cal", action="store_true", help="no readout calibration for the kernel")
    ap.add_argument("--assign", default="", help="override the choice, e.g. rack=ibm_kingston,kernel=ibm_fez")
    ap.add_argument("--max-qpu-s", type=float, default=MAX_QPU_SECONDS, help="refuse plans estimated above this")
    ap.add_argument("--budget-s", type=float, default=None, help="QPU seconds left (default: from IBM, else 411)")
    ap.add_argument("--rep-delay-us", type=float, default=None, help="repetition delay between shots (default: backend's)")
    ap.add_argument("--no-dd", action="store_true", help="switch off dynamical decoupling")
    ap.add_argument("--sampler", choices=("v2", "executor"), default="v2",
                    help="v2: SamplerV2 (default); executor: the client-side Sampler of qiskit-ibm-runtime >= 0.50")
    ap.add_argument("--no-draw", action="store_true")
    ap.add_argument("--fig-dir", default=str(FIG))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--full", action="store_true", help="also build/transpile the full-size circuits (24-36 qubits)")
    a = ap.parse_args()
    for k, v in PROFILES[a.profile].items():                   # profile defaults, unless given explicitly
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.save_account:
        return save_account()
    out, fig_dir = Path(a.out), Path(a.fig_dir)
    if a.retrieve is not None:
        return retrieve(Path(a.retrieve) if a.retrieve else out / SUBMISSION, out)
    live = a.backend == "ibm" or a.backend.startswith("ibm:")
    if a.plan and not live:
        a.dry_run = True
    t0 = time.time()
    W = build_workloads(a)
    cands, service = candidates(a)
    plan, pms = make_plan(W, cands, a)
    print_plan(plan, cands)
    if a.full:
        prob = TP.table_qubo(TP.table_info(make_layout(5), None))
        qc, gam, bet = qiskit_circuit(prob, 1)
        q0 = plan["qpus"][0]
        print("[full] table_full (N=5) on", q0, dict(qubits=prob.n, **gate_stats(pms[q0].run(bind(qc, gam, bet, [0.5], [0.4])))))
    if not a.no_draw:
        draw_circuits(W, plan, fig_dir)
    if a.dry_run:
        tag = "dryrun"
    elif a.plan:
        tag = "plan"
    elif live:
        tag = "qpu" if len(cands) > 1 else next(iter(cands))
    else:
        tag = "fake_qpus" if a.backend == "fake" else next(iter(cands))
    report = base_report(W, plan, a, tag)
    report["_t0"] = t0
    print_rates(report["decision_rates"]["per_workload"], report["decision_rates"]["summary"])
    if a.dry_run or a.plan:
        _save(report, f"hardware_{tag}.json", out)
        print("nothing was submitted")
        return report
    if live:
        check_budget(plan, a, service)
        for q in plan["jobs"]:
            report["jobs"][q]["cap_qpu_s"] = plan["est"][q]["cap_s"]
        prev = out / SUBMISSION
        if prev.exists():
            print(f"[note] an earlier submission ({(time.time() - prev.stat().st_mtime) / 3600:.1f} h ago) is saved in "
                  f"{prev}; `python main.py --retrieve` collects its results without new QPU time")
        if not a.yes and input(f"submit {len(plan['jobs'])} job(s) to {', '.join(plan['jobs'])}"
                               + (f" and then {plan['probe']['calls']} IK decision jobs" if plan.get("probe") else "")
                               + "? [y/N] ").strip().lower() != "y":
            print("nothing was submitted")
            return report
    jobs = submit(plan, cands, a, report, out / SUBMISSION if live else None, W)
    counts, timing, done = collect(jobs, plan, report, live)
    if not done:
        _save(report, f"hardware_{report['tag']}.json", out)
        return report
    analyse_all(W, plan, counts, report)
    print_results(report)
    _save(report, f"hardware_{report['tag']}.json", out)       # results are safe before the probes start
    probes = run_probes(plan, cands, a, report, live, W)
    return finish(report, plan, timing, probes, out, service)


if __name__ == "__main__":
    main()
