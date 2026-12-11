"""Task plan (stage 1): which parking pose each dish is picked from, which rack slot it
goes to, and the trip order. One dish per trip: the robot grasps exactly one dish,
carries it in the gripper over its own deck, places it, and comes back.

Two QUBOs (as in the proposal), each solved by XY-mixer QAOA:

Table side (uncapacitated facility location). x_dk = 1 if dish d is picked from pose k,
z_k = 1 if pose k is used at all:
  min sum_k c_k z_k + sum_dk (2 b_k + a_dk + h_k) x_dk + P sum_dk x_dk (1 - z_k)
  c_k  docking cost of using pose k (approach, fine alignment, re-localisation)
  b_k  base travel time dishwasher <-> pose k (one way; every trip is a round trip)
  a_dk arm time for dish d from pose k (IK: joint travel, manipulability; unreachable = big)
  h_k  social cost per trip of parking next to a seated person
  one pose per dish: XY mixer (no penalty)

Rack side (assignment + order). w_ds = 1 if dish d goes to slot s; slots are numbered in
their mandatory fill order (back row first), so slot order = trip order:
  min sum e_ds w_ds + P_b sum_{d' blocks d} sum_{s < s'} w_ds w_d's' + P_c sum_s sum_{d<d'} w_ds w_d's
  e_ds  placement effort + slot compatibility (cups -> small slot preferred; bowls/plates
        cannot go in the small slot)
  d' blocks d: from d's parking pose the arm's approach to d passes over d', so d' must
        be taken first
  one slot per dish: XY mixer; at most one dish per slot: penalty P_c
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import iksel as IK
from . import robot as RB
from .agents import NavGrid
from .collision import ArmChecker
from .qaoa_xy import OneHotQUBO, lp_warm_start, solve
from .scene import DISH_TYPES, SLOT_KIND, dish_prims, dishwasher_pose, rack_slots, table_poses

POSES = ["E", "N", "S", "W"]
V_NOM = 0.5           # m/s nominal base speed for travel-time costs
W_NOM = 0.8           # rad/s nominal joint speed for arm-time costs
DOCK_COST = 5.0       # s per parking pose used
SOCIAL_COST = 6.0     # s-equivalent per trip next to a seated person
UNREACH = 60.0


@dataclass
class TableInfo:
    reach: np.ndarray      # (N, K) bool
    a: np.ndarray          # (N, K) arm time (s)
    b: np.ndarray          # (K,) one-way base travel time (s)
    h: np.ndarray          # (K,) social cost per trip
    path_len: np.ndarray   # (K,) one-way path length (m)


def base_travel(layout):
    nav = NavGrid(layout.world_floor, inflate=0.33, res=0.05)
    D = dishwasher_pose()
    L = []
    for k in POSES:
        P = nav.astar(D[:2], table_poses()[k][:2])
        L.append(np.inf if P is None else float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    return np.array(L)


def table_info(layout, occupied_chair=None):
    tp = table_poses()
    rp = dishwasher_pose()
    N, K = layout.n_dishes, len(POSES)
    reach = np.zeros((N, K), bool)
    a = np.full((N, K), UNREACH)
    chk_r = ArmChecker(layout.world, rp)
    for ki, kname in enumerate(POSES):
        pose = tp[kname]
        for d in layout.dishes:
            chk = ArmChecker(layout.world, pose, extra=dish_prims(layout.dishes, exclude=(d.idx,)))
            o = RB.arm_T(pose)[:3, 3]
            y0 = IK.natural_yaw(o, d.xy)
            best = None
            for y in [y0 + j * np.pi / 2 for j in range(4)]:
                t = IK.tcp_targets_grasp(d, y)
                c0 = IK.candidates_for(pose, chk, [(y, t["G0"])], None, None, 8)
                c1 = IK.candidates_for(pose, chk, [(y, t["G1"])], None, None, 8, min_clear=0.0)
                c2 = IK.candidates_for(pose, chk, [(y, t["G2"])], IK.held_spec(d), None, 8)
                if not (c0 and c1 and c2):
                    continue
                for cc in c0:
                    tr = np.linalg.norm(IK.JW * (cc.q - RB.Q_TUCK)) * 2
                    cost = tr / W_NOM + 0.3 / max(cc.manip, 0.02)
                    if best is None or cost < best:
                        best = cost
            if best is not None:
                reach[d.idx, ki] = True
                a[d.idx, ki] = best
    L = base_travel(layout)
    blocked = ~np.isfinite(L)
    reach[:, blocked] = False                  # clutter cuts the pose off: unreachable
    a[:, blocked] = UNREACH
    L = np.where(blocked, 30.0, L)
    b = L / V_NOM
    h = np.zeros(K)
    if occupied_chair is not None:
        cx, cy, _ = layout.chairs[occupied_chair]
        for ki, kname in enumerate(POSES):
            if np.linalg.norm(tp[kname][:2] - np.array([cx, cy])) < 1.1:
                h[ki] = SOCIAL_COST
    return TableInfo(reach, a, b, h, L)


def table_qubo(info: TableInfo):
    N, K = info.reach.shape
    n = N * K + K
    xi = lambda d, k: d * K + k
    zi = lambda k: N * K + k
    hl = np.zeros(n)
    J = np.zeros((n, n))
    unit = np.where(info.reach, 2 * info.b[None, :] + info.a + info.h[None, :], UNREACH + 2 * info.b[None, :])
    P = 2.0 * (unit[info.reach].max() if info.reach.any() else UNREACH)
    for d in range(N):
        for k in range(K):
            hl[xi(d, k)] += unit[d, k] + P
            J[xi(d, k), zi(k)] -= P
    for k in range(K):
        hl[zi(k)] += DOCK_COST
    groups = [[xi(d, k) for k in range(K)] for d in range(N)]
    free = [zi(k) for k in range(K)]
    return OneHotQUBO(n, groups, free, hl, J, 0.0, meta=dict(N=N, K=K, P=P))


def decode_table(prob, bits):
    N, K = prob.meta["N"], prob.meta["K"]
    return [int(np.argmax(bits[d * K:(d + 1) * K])) for d in range(N)]


def table_cost(info, assign):
    """True cost of an assignment (z_k implied)."""
    used = set(assign)
    c = DOCK_COST * len(used)
    for d, k in enumerate(assign):
        c += (2 * info.b[k] + info.a[d, k] + info.h[k]) if info.reach[d, k] else UNREACH + 2 * info.b[k]
    return c


def greedy_table(info):
    """Course baseline: nearest reachable parking pose (by base travel) for every dish."""
    N, K = info.reach.shape
    out = []
    for d in range(N):
        ks = [k for k in np.argsort(info.b) if info.reach[d, k]]
        out.append(int(ks[0]) if ks else int(np.argmin(info.b)))
    return out


# ------------------------------------------------------------------ rack side
def blocking(layout, assign):
    """B[d, d'] = 1 if d' lies in the arm's approach corridor to d from d's pose."""
    tp = table_poses()
    N = layout.n_dishes
    B = np.zeros((N, N), bool)
    for d in layout.dishes:
        o = RB.arm_T(tp[POSES[assign[d.idx]]])[:3, 3][:2]
        v = d.xy - o
        L = np.linalg.norm(v)
        u = v / L
        for e in layout.dishes:
            if e.idx == d.idx:
                continue
            w = e.xy - o
            s = w @ u
            lat = abs(w[0] * u[1] - w[1] * u[0])
            if 0.05 < s < L - 0.02 and lat < e.r + 0.07:
                B[d.idx, e.idx] = True
    return B


def rack_effort(layout):
    rp = dishwasher_pose()
    slots = rack_slots()
    chk = ArmChecker(layout.world, rp)
    N, S = layout.n_dishes, len(slots)
    E = np.zeros((N, S))
    for d in layout.dishes:
        kinds = DISH_TYPES[d.kind]["kinds"]
        for s in range(S):
            if SLOT_KIND[s] not in kinds:
                E[d.idx, s] = UNREACH
                continue
            o = RB.arm_T(rp)[:3, 3]
            ys = IK._yaws(IK.natural_yaw(o, slots[s][:2]))
            tps = [(y, IK.tcp_targets_place(d, slots[s], y)) for y in ys]
            # the same feasibility test as the IK selection: some yaw must give a valid final
            # place pose and a valid pre-place pose (a plate in a back-row slot, for example,
            # brings the gripper body onto the tine row from every side)
            c = IK.candidates_for(rp, chk, [(y, t["L1"]) for y, t in tps], IK.held_spec(d), None, 8, min_clear=-0.004,
                                  min_clear_arm=0.025)
            c0 = IK.candidates_for(rp, chk, [(y, t["L0"]) for y, t in tps], IK.held_spec(d), None, 8)
            if not c or not c0:
                E[d.idx, s] = UNREACH
                continue
            best = min(np.linalg.norm(IK.JW * (cc.q - RB.Q_TUCK)) for cc in c)
            pref = 0.0 if (d.kind != "cup" or SLOT_KIND[s] == "small") else 2.0
            E[d.idx, s] = 2 * best / W_NOM + pref + 0.3 * s / S   # slight preference for filling from the back
    return E


def rack_qubo(E, Bk, Pb=25.0):
    N, S = E.shape
    n = N * S
    wi = lambda d, s: d * S + s
    h = np.zeros(n)
    J = np.zeros((n, n))
    Pc = 2.0 * max(E[E < UNREACH].max() if np.any(E < UNREACH) else 1.0, Pb)
    for d in range(N):
        for s in range(S):
            h[wi(d, s)] += E[d, s]
    for s in range(S):
        for d in range(N):
            for e in range(d + 1, N):
                J[wi(d, s), wi(e, s)] += Pc
    for d in range(N):
        for e in range(N):
            if Bk[d, e]:                 # e must be before d: penalise slot(d) < slot(e)
                for s in range(S):
                    for s2 in range(s + 1, S):
                        i, j = wi(d, s), wi(e, s2)
                        J[min(i, j), max(i, j)] += Pb
    groups = [[wi(d, s) for s in range(S)] for d in range(N)]
    return OneHotQUBO(n, groups, [], h, J, 0.0, meta=dict(N=N, S=S, Pc=Pc, Pb=Pb))


def decode_rack(prob, bits):
    N, S = prob.meta["N"], prob.meta["S"]
    return [int(np.argmax(bits[d * S:(d + 1) * S])) for d in range(N)]


def rack_cost(E, Bk, slots_of, Pb=25.0):
    c = sum(E[d, s] for d, s in enumerate(slots_of))
    N = len(slots_of)
    if len(set(slots_of)) < N:
        c += 1e3 * (N - len(set(slots_of)))
    for d in range(N):
        for e in range(N):
            if Bk[d, e] and slots_of[d] < slots_of[e]:
                c += Pb
    return c


def greedy_rack(layout, assign, E, Bk):
    """Course baseline: nearest dish first among those not blocked, back-to-front slots."""
    tp = table_poses()
    left = set(range(layout.n_dishes))
    free = list(range(len(SLOT_KIND)))
    slots_of = [None] * layout.n_dishes
    while left:
        cand = [d for d in left if not any(Bk[d, e] for e in left)] or list(left)
        def dist(d):
            o = RB.arm_T(tp[POSES[assign[d]]])[:3, 3][:2]
            return np.linalg.norm(layout.dishes[d].xy - o)
        d = min(cand, key=dist)
        ok = [s for s in free if E[d, s] < UNREACH] or free
        s = ok[0]
        slots_of[d] = s
        free.remove(s)
        left.remove(d)
    return slots_of


# ------------------------------------------------------------------ full plan
@dataclass
class TaskPlan:
    poses: list            # pose index per dish
    slots: list            # slot per dish
    order: list            # dish indices in trip order
    table_cost: float
    rack_cost: float
    stats: dict


def make_plan(layout, method="qaoa", p=1, shots=1024, seed=0, occupied_chair=None, info=None):
    info = info or table_info(layout, occupied_chair)
    stats = {}
    if method == "greedy":
        assign = greedy_table(info)
    else:
        prob = table_qubo(info)
        bits_ex, E_ex = prob.exact()
        if method == "exact":
            assign = decode_table(prob, bits_ex)
        else:
            warm = lp_warm_start(prob)
            r = solve(prob, p=p, shots=shots, warm=warm, seed=seed)
            assign = decode_table(prob, r.best_bits)
            stats["table"] = dict(n=prob.n, p_opt=r.p_opt, p_opt_uniform=r.p_opt_uniform, approx=r.approx_ratio,
                                  gap=(r.best_E - E_ex) / max(abs(E_ex), 1e-9))
    tc = table_cost(info, assign)
    E = rack_effort(layout)
    Bk = blocking(layout, assign)
    if method == "greedy":
        slots_of = greedy_rack(layout, assign, E, Bk)
    else:
        prob = rack_qubo(E, Bk)
        bits_ex, E_ex = prob.exact()
        if method == "exact":
            slots_of = decode_rack(prob, bits_ex)
        else:
            warm = lp_warm_start(prob)
            r = solve(prob, p=p, shots=shots, warm=warm, seed=seed)
            slots_of = decode_rack(prob, r.best_bits)
            stats["rack"] = dict(n=prob.n, p_opt=r.p_opt, p_opt_uniform=r.p_opt_uniform, approx=r.approx_ratio,
                                 gap=(r.best_E - E_ex) / max(abs(E_ex), 1e-9))
            if len(set(slots_of)) < len(slots_of):   # sample violated the slot constraint: repair greedily
                slots_of = _repair_slots(slots_of, E)
    rc = rack_cost(E, Bk, slots_of)
    order = sorted(range(layout.n_dishes), key=lambda d: slots_of[d])
    stats.update(blocking_pairs=int(Bk.sum()), poses_used=len(set(assign)))
    return TaskPlan(assign, slots_of, order, tc, rc, stats)


def _repair_slots(slots_of, E):
    used, out = set(), list(slots_of)
    for d in np.argsort([E[d, s] for d, s in enumerate(slots_of)]):
        if out[d] in used:
            free = [s for s in range(E.shape[1]) if s not in used and s not in out]
            out[d] = min(free, key=lambda s: E[d, s])
        used.add(out[d])
    return out
