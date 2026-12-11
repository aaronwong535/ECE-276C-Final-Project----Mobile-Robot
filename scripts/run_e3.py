"""E3: the QAOA solvers on the 20 E1-style layouts.

Part A (full size, XY-mixer QAOA, exact subspace simulation):
  table QUBO (UFL), rack QUBO (slot + order), IK-selection QUBO per dish.
  QAOA p = 1, 2 with uniform one-hot init and with LP warm start; greedy / nearest
  baselines; exact optimum by enumeration of the feasible subspace.
Part B (reduced size, N = 3 dishes / M = 2 IK candidates): penalty QAOA (standard X mixer,
  one-hot constraints as penalties, full 2^n statevector) versus XY-mixer QAOA.
Part C (downstream IK): for every dish, plan the three arm segments of its trip with the
  waypoints chosen by nearest-IK / QAOA / exact, with RRT-Connect, and compare planner
  success, joint path length, and wrist flips.

Output: results/e3.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qhome import iksel as IK
from qhome import planning as PL
from qhome import robot as RB
from qhome import taskplan as TP
from qhome.collision import ArmChecker
from qhome.qaoa_xy import OneHotQUBO, QAOASim, lp_warm_start, solve, train, cvar
from qhome.scene import dish_prims, dishwasher_pose, make_layout, rack_slots, table_poses


def qaoa_stats(prob, p, warm, seed, shots=1024):
    t0 = time.time()
    r = solve(prob, p=p, shots=shots, warm=lp_warm_start(prob) if warm else None, seed=seed, restarts=4)
    E = prob.energies
    Emin, Emax = E.min(), E.max()
    return dict(p=p, warm=warm, p_opt=r.p_opt, p_opt_uniform=r.p_opt_uniform, approx=r.approx_ratio,
                best_gap=(r.best_E - Emin) / max(abs(Emin), 1e-9), best_is_opt=bool(np.isclose(r.best_E, Emin)),
                time=time.time() - t0, gammas=list(map(float, r.gammas)), betas=list(map(float, r.betas)))


def _cached(name, s, fn):
    p = ROOT / "results" / "e3_cache" / f"{name}_{s}.json"
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        return json.load(open(p))
    r = fn()
    json.dump(r, open(p, "w"), default=float)
    return json.load(open(p))


def part_a(layouts):
    return [_cached("A", s, lambda s=s: _part_a_one(s)) for s in layouts]


def _part_a_one(s):
    if True:
        lay = make_layout(s)
        info = TP.table_info(lay, lay.diner_chair)
        rec = dict(layout=s, n_dishes=lay.n_dishes)
        # table side
        prob = TP.table_qubo(info)
        bits, Eex = prob.exact()
        g = TP.greedy_table(info)
        rec["table"] = dict(n=prob.n, subspace=len(prob.energies), exact=TP.table_cost(info, TP.decode_table(prob, bits)),
                            greedy=TP.table_cost(info, g), runs=[qaoa_stats(prob, p, w, s) for p in (1, 2) for w in (False, True)])
        for r in rec["table"]["runs"]:
            pass
        assign = TP.decode_table(prob, bits)
        # rack side (with the exact table assignment)
        E = TP.rack_effort(lay)
        Bk = TP.blocking(lay, assign)
        rp = TP.rack_qubo(E, Bk)
        bits_r, Er = rp.exact()
        gr = TP.greedy_rack(lay, assign, E, Bk)
        rec["rack"] = dict(n=rp.n, subspace=len(rp.energies), exact=TP.rack_cost(E, Bk, TP.decode_rack(rp, bits_r)),
                           greedy=TP.rack_cost(E, Bk, gr), blocking_pairs=int(Bk.sum()),
                           runs=[qaoa_stats(rp, p, w, s) for p in (1, 2) for w in (False, True)])
        # IK selection per dish (exact plan)
        slots_of = TP.decode_rack(rp, bits_r)
        rec["ik"] = []
        rpose = dishwasher_pose()
        chk_r = ArmChecker(lay.world, rpose)
        for d in lay.dishes:
            pose = table_poses()[TP.POSES[assign[d.idx]]]
            chk_t = ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes, exclude=(d.idx,)))
            slot = rack_slots()[slots_of[d.idx]]
            cand = IK.candidates_with_nearest(d, pose, rpose, slot, chk_t, chk_r, M=4)
            pq = IK.build_ik_qubo(cand, IK.make_difficulty(d, chk_t, chk_r))
            if pq is None:
                continue
            bk, Ek = pq.exact()
            cand32 = IK.waypoint_candidates(d, pose, rpose, slot, chk_t, chk_r, M=32)
            near = IK.nearest_ik(cand32, RB.Q_TUCK)
            rr = dict(dish=d.idx, n=pq.n, exact=Ek, runs=[qaoa_stats(pq, p, False, s * 10 + d.idx, 512) for p in (1, 2)])
            if near is not None:
                rr["nearest_chain_cost"] = _chain_cost(near)
                rr["nearest_metrics"] = IK.chain_metrics(near)
            ex = IK.decode(pq, bk, cand)
            rr["exact_chain_cost"] = _chain_cost(ex)
            rr["exact_metrics"] = IK.chain_metrics(ex)
            rec["ik"].append(rr)
        print(f"layout {s}: table n={rec['table']['n']} rack n={rec['rack']['n']} ik={len(rec['ik'])}", flush=True)
        return rec


def _chain_cost(sel):
    W = IK.WAYPOINTS
    c = sum(IK.unary_cost(sel[w]) for w in W)
    c += sum(IK.pair_cost(sel[a].q, sel[b].q) for a, b in zip(W[:-1], W[1:]))
    c += IK.g_cost(sel["G1"].q, sel["L1"].q)
    return float(c)


# ------------------------------------------------------------------ part B: penalty vs XY mixer
def penalty_qaoa(prob: OneHotQUBO, p, seed, P=None):
    """Standard QAOA (|+>^n, X mixer) on the full 2^n space with one-hot penalties."""
    n = prob.n
    idx = np.arange(2 ** n)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)
    E = prob.energy_bits(X)
    feas = np.ones(len(X), bool)
    for g in prob.groups:
        feas &= X[:, g].sum(1) == 1
    Ef = E[feas]
    P = P or 2.0 * (Ef.max() - Ef.min() + 1)
    pen = sum((X[:, g].sum(1) - 1) ** 2 for g in prob.groups)
    H = E + P * pen
    from scipy.optimize import minimize
    Hn = (H - H.mean()) / (np.abs(H - H.mean()).max())

    def state(gs, bs):
        psi = np.full(2 ** n, 2 ** (-n / 2), complex)
        for gm, bt in zip(gs, bs):
            psi = psi * np.exp(-1j * gm * Hn * 4)
            c, s_ = np.cos(bt), -1j * np.sin(bt)
            for i in range(n):
                v = psi.reshape(-1, 2, 2 ** i)
                a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
                v[:, 0, :] = c * a0 + s_ * a1
                v[:, 1, :] = s_ * a0 + c * a1
                psi = v.reshape(-1)
        return np.abs(psi) ** 2

    lo, hi = H.min(), H.max()
    Hs = (H - lo) / (hi - lo)
    rng = np.random.default_rng(seed)
    best = None
    for x0 in [np.r_[np.linspace(0.2, 0.8, p), np.linspace(0.6, 0.2, p)]] + [np.r_[rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)] for _ in range(3)]:
        r = minimize(lambda x: cvar(state(x[:p], x[p:]), Hs, 0.2), x0, method="COBYLA", options=dict(maxiter=200))
        if best is None or r.fun < best.fun:
            best = r
    pr = state(best.x[:p], best.x[p:])
    Emin = Ef.min()
    opt = feas & np.isclose(E, Emin)
    return dict(p_opt=float(pr[opt].sum()), p_feasible=float(pr[feas].sum()),
                p_opt_uniform=float(opt.mean()), approx_feasible=float((Ef.max() - (pr[feas] @ E[feas]) / max(pr[feas].sum(), 1e-12)) / (Ef.max() - Emin + 1e-12)))


def part_b(layouts):
    out = []
    for s in layouts:
        lay = make_layout(s, n_dishes=3)
        info = TP.table_info(lay, None)
        prob = TP.table_qubo(info)                       # 3x4 + 4 = 16 qubits
        rec = dict(layout=s, n=prob.n)
        for p in (1, 2):
            rec[f"penalty_p{p}"] = penalty_qaoa(prob, p, s)
            r = solve(prob, p=p, shots=1024, seed=s, restarts=4)
            rec[f"xy_p{p}"] = dict(p_opt=r.p_opt, p_feasible=1.0, p_opt_uniform=r.p_opt_uniform, approx_feasible=r.approx_ratio)
        out.append(rec)
        print("part B", s, {k: (round(v["p_opt"], 4), round(v["p_feasible"], 3)) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    return out


# ------------------------------------------------------------------ part C: downstream effect of IK selection
def part_c(layouts, rng_seed=0):
    out = []
    for s in layouts:
        out += _cached("C", s, lambda s=s: _part_c_one(s, np.random.default_rng(rng_seed + s)))
    return out


def _part_c_one(s, rng):
    out = []
    if True:
        lay = make_layout(s)
        info = TP.table_info(lay, None)
        assign = TP.decode_table(TP.table_qubo(info), TP.table_qubo(info).exact()[0])
        rpose = dishwasher_pose()
        chk_r = ArmChecker(lay.world, rpose)
        for d in lay.dishes:
            pose = table_poses()[TP.POSES[assign[d.idx]]]
            chk_t = ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes, exclude=(d.idx,)))
            slot = rack_slots()[min(d.idx, 4)]
            cand = IK.candidates_with_nearest(d, pose, rpose, slot, chk_t, chk_r, M=4)
            pq = IK.build_ik_qubo(cand, IK.make_difficulty(d, chk_t, chk_r))
            if pq is None:
                continue
            sels = {"exact": IK.decode(pq, pq.exact()[0], cand)}
            r = solve(pq, p=1, shots=512, seed=s * 10 + d.idx, restarts=4)
            sels["qaoa"] = IK.decode(pq, r.best_bits, cand)
            near = IK.nearest_ik(IK.waypoint_candidates(d, pose, rpose, slot, chk_t, chk_r, M=32), RB.Q_TUCK)
            if near is not None:
                sels["nearest"] = near
            held = IK.held_spec(d)
            for m, sel in sels.items():
                segs = [("free", RB.Q_TUCK, sel["G0"].q, pose, chk_t, None),
                        ("carry", sel["G2"].q, sel["C"].q, pose, chk_t, held),
                        ("carry", sel["C"].q, sel["L0"].q, rpose, chk_r, held)]
                ok, L, tt = True, 0.0, 0.0
                for kind, a, b, ps, chk, h in segs:
                    sp = PL.ArmSpace(chk, held=h, level=(kind == "carry"))
                    sp.set_bounds(a, b)
                    t0 = time.time()
                    P, _ = PL.rrt_connect(sp, a, b, rng, time_limit=3.0)
                    tt += time.time() - t0
                    if P is None:
                        ok = False
                    else:
                        L += PL.path_length(sp, P)
                met = IK.chain_metrics(sel)
                out.append(dict(layout=s, dish=d.idx, method=m, success=ok, path_len=L, plan_time=tt,
                                chain_cost=_chain_cost(sel), **{k: float(v) for k, v in met.items()}))
        print("part C", s, flush=True)
    return out


def main():
    res = {}
    t0 = time.time()
    import os
    nA, nB, nC = (int(x) for x in os.environ.get("E3_N", "20,10,20").split(","))
    res["A"] = part_a(range(0, nA))
    print(f"A done {time.time() - t0:.0f}s", flush=True)
    res["B"] = part_b(range(0, nB))
    print(f"B done {time.time() - t0:.0f}s", flush=True)
    res["C"] = part_c(range(0, nC))
    print(f"C done {time.time() - t0:.0f}s", flush=True)
    with open(ROOT / "results" / "e3.json", "w") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
