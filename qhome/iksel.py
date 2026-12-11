"""IK candidates per waypoint and the IK-selection QUBO (stage 2).

One dish = one trip (the robot never holds or carries two dishes). Its W = 6 arm
waypoints, each with up to M = 4 joint-space candidates:

  G0 pre-grasp (10 cm above the rim)  G1 grasp (rim pinch)   G2 lift (12 cm up)
  C  carry (tucked over the base deck, dish level; the arm holds it during the drive)
  L0 pre-place (12 cm above the slot) L1 place (dish on the rack floor)

Candidates = 8 analytic UR5e solutions x 4 grasp/place yaws, minus those outside the
joint limits or in collision, ranked by manipulability. QUBO:
  min sum u_wc x_wc + sum t_{w,cc'} x_wc x_{w+1,c'} + gamma sum g_cc' x_{G1,c} x_{L1,c'}
with one-hot constraints per waypoint enforced by the XY mixer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import robot as RB
from . import ur5e as U
from .collision import ArmChecker
from .qaoa_xy import OneHotQUBO
from .scene import DISH_TYPES, RACK_FLOOR_Z, TABLE_Z

WAYPOINTS = ["G0", "G1", "G2", "C", "L0", "L1"]
JW = np.array([1.0, 1.0, 1.0, 0.6, 0.6, 0.4])        # joint-travel weights (wrist joints cheaper)
CARRY_TCP = [np.array([-0.30, -0.10, 0.30]), np.array([-0.28, 0.0, 0.32]), np.array([-0.30, 0.08, 0.30]),
             np.array([-0.24, -0.06, 0.34])]
MAX_PROTRUSION = 0.0      # the carried dish and the arm stay above the deck (plan view)


def held_spec(dish):
    return dict(r=dish.r, h=dish.h)


def natural_yaw(arm_origin_w, dish_xy):
    """Rim point closest to the arm (gripper closes radially, x_tcp from centre to rim)."""
    v = arm_origin_w[:2] - dish_xy
    return float(np.arctan2(v[1], v[0]))


def tcp_targets_grasp(dish, yaw):
    u = np.array([np.cos(yaw), np.sin(yaw)])
    top = TABLE_Z + dish.h
    g = np.r_[dish.xy + dish.r * u, top - RB.grasp_depth(dish.h)]
    return {"G0": g + [0, 0, 0.10], "G1": g, "G2": g + [0, 0, 0.12]}


def tcp_targets_place(dish, slot_xyz, yaw):
    u = np.array([np.cos(yaw), np.sin(yaw)])
    top = slot_xyz[2] + dish.h + 0.004
    l1 = np.r_[slot_xyz[:2] + dish.r * u, top - RB.grasp_depth(dish.h)]
    return {"L0": l1 + [0, 0, 0.17], "L1": l1}     # dish bottom ~5 cm above the 12 cm rack walls


@dataclass
class Candidate:
    q: np.ndarray
    yaw: float
    manip: float
    clearance: float
    margin: float
    k: int = 0              # yaw index (0 = natural yaw: rim point nearest the arm)


def solve_world_tcp(pose, p_world, yaw_world):
    """All IK solutions for a world TCP position with the tool pointing down."""
    T = RB.arm_T(pose)
    p_arm = (p_world - T[:3, 3]) @ T[:3, :3]
    yaw_arm = yaw_world - pose[2]
    return RB.ik_tcp(RB.tcp_frame_down(p_arm, yaw_arm))


def floorless(chk: ArmChecker):
    """The same checker without the rack floor: the fingertips of a rim grasp on a flat plate
    are 1-2 cm above the floor when it is set down, but must stay clear of walls, pegs and
    tines."""
    from .geometry import World
    if not hasattr(chk, "_floorless"):
        w = World([b for b in chk.world.boxes if b.name != "rack_floor"], list(chk.world.cyls))
        chk._floorless = ArmChecker(w, chk.pose)
    return chk._floorless


def candidates_for(pose, checker: ArmChecker, targets_by_yaw, held=None, dyn=None, M=4, min_clear=0.01,
                   min_clear_arm=None):
    """targets_by_yaw: list of (yaw_world, p_world). Returns up to M Candidates.
    min_clear applies to the arm together with the held dish; min_clear_arm (if given) is a
    separate, stricter bound for the robot's own links (a dish may touch the rack when it is
    set down, the gripper must not)."""
    C = []
    for kk, (yaw, pw) in enumerate(targets_by_yaw):
        Q = solve_world_tcp(pose, pw, yaw)
        if len(Q) == 0:
            continue
        Q = U.wrap(Q)
        ok = checker.in_limits(Q)
        Q = Q[ok]
        if len(Q) == 0:
            continue
        cl = checker.clearance(Q, held=held, dyn_caps=dyn)
        if min_clear_arm is not None:
            cl_arm = floorless(checker).clearance(Q, held=None, dyn_caps=dyn)
            cl = np.where(cl_arm > min_clear_arm, cl, -1.0)
        man = RB.manipulability(Q)
        mar = np.min(np.minimum(Q - U.Q_MIN, U.Q_MAX - Q), 1)
        for q, c, m, mg in zip(Q, cl, man, mar):
            if c > min_clear:
                C.append(Candidate(q, yaw, float(m), float(c), float(mg), kk))
    # rank by manipulability and by closeness to the tucked pose (compact, easy-to-reach
    # configurations), so the M kept candidates are not all stretched-out high-manipulability ones
    C.sort(key=lambda c: 0.15 / max(c.manip, 0.02) + 0.12 * float(np.linalg.norm(JW * U.wrap(c.q - RB.Q_TUCK))))
    out = []
    for c in C:
        if all(np.linalg.norm(U.wrap(c.q - o.q)) > 1e-3 for o in out):
            out.append(c)
        if len(out) == M:
            break
    return out


def _yaws(base_yaw):
    return [base_yaw + k * np.pi / 2 for k in range(4)]


def waypoint_candidates(dish, table_pose, rack_pose, slot_xyz, chk_table: ArmChecker, chk_rack: ArmChecker,
                        other_dishes_caps=None, M=4):
    """Candidates for all six waypoints of one dish trip."""
    held = held_spec(dish)
    o_t = RB.arm_T(table_pose)[:3, 3]
    o_r = RB.arm_T(rack_pose)[:3, 3]
    y0 = natural_yaw(o_t, dish.xy)
    yg = _yaws(y0)
    tg = [(y, tcp_targets_grasp(dish, y)) for y in yg]
    cand = {}
    # the dish itself is not an obstacle while grasping; other dishes are. The approach
    # (G0 -> G1) and the lift (G1 -> G2) are straight Cartesian moves that keep the tool yaw,
    # so G0 is only offered at yaws for which G1 and G2 are also feasible (same for L0 / L1).
    cand["G1"] = candidates_for(table_pose, chk_table, [(y, t["G1"]) for y, t in tg], None, other_dishes_caps, 2 * M,
                                min_clear=0.0)
    cand["G2"] = candidates_for(table_pose, chk_table, [(y, t["G2"]) for y, t in tg], held, other_dishes_caps, 2 * M)
    ok_g = [(y, t) for y, t in tg if _has_yaw(cand["G1"], y) and _has_yaw(cand["G2"], y)]
    cand["G0"] = candidates_for(table_pose, chk_table, [(y, t["G0"]) for y, t in ok_g], None, other_dishes_caps, M)
    cand["G1"] = _keep_yaws(cand["G1"], cand["G0"], M)
    cand["G2"] = _keep_yaws(cand["G2"], cand["G0"], M)
    # carry pose: relative to the base (same joint configuration at the table and at the rack)
    Cc = []
    for p_arm in CARRY_TCP:
        for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False):
            Q = RB.ik_tcp(RB.tcp_frame_down(p_arm, yaw))
            if len(Q) == 0:
                continue
            Q = Q[chk_table.in_limits(Q)]
            Q = Q[RB.footprint_protrusion(Q, held) <= MAX_PROTRUSION] if len(Q) else Q
            if len(Q) == 0:
                continue
            cl = np.minimum(chk_table.clearance(Q, held=held), chk_rack.clearance(Q, held=held))
            man = RB.manipulability(Q)
            for q, c, m in zip(Q, cl, man):
                if c > 0.02:
                    Cc.append(Candidate(q, yaw + table_pose[2], float(m), float(c), 1.0))
    Cc.sort(key=lambda c: float(np.linalg.norm(JW * U.wrap(c.q - RB.Q_TUCK))) + 0.5 * np.exp(-c.clearance / 0.03))
    cand["C"] = []
    for c in Cc:
        if all(np.linalg.norm(c.q - o.q) > 1e-3 for o in cand["C"]):
            cand["C"].append(c)
        if len(cand["C"]) == M:
            break
    yr = _yaws(natural_yaw(o_r, slot_xyz[:2]))
    tp = [(y, tcp_targets_place(dish, slot_xyz, y)) for y in yr]
    cand["L1"] = candidates_for(rack_pose, chk_rack, [(y, t["L1"]) for y, t in tp], held, None, 2 * M, min_clear=-0.004,
                                min_clear_arm=0.025)
    ok_l = [(y, t) for y, t in tp if _has_yaw(cand["L1"], y)]
    cand["L0"] = candidates_for(rack_pose, chk_rack, [(y, t["L0"]) for y, t in ok_l], held, None, M)
    cand["L1"] = _keep_yaws(cand["L1"], cand["L0"], M)
    return cand


def _same_yaw(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi) < 1e-6


def _has_yaw(C, y):
    return any(_same_yaw(c.yaw, y) for c in C)


def _keep_yaws(C, ref, M):
    """Candidates of C whose yaw appears in ref, at most M."""
    return [c for c in C if _has_yaw(ref, c.yaw)][:M]


# ------------------------------------------------------------------ costs and QUBO
def branch(q):
    """(shoulder, elbow, wrist) branch signature used to count flips."""
    return (np.sign(np.sin(q[1] + 1e-9)), np.sign(q[2] + 1e-9), np.sign(np.sin(q[4]) + 1e-9))


def unary_cost(c: Candidate):
    return 0.15 / max(c.manip, 0.02) + 0.5 * np.exp(-c.clearance / 0.03) + 0.3 * np.exp(-c.margin / 0.3)


def pair_cost(qa, qb, difficulty=None):
    d = U.wrap(qb - qa)
    travel = float(np.sqrt(np.sum((JW * d) ** 2)))
    flips = sum(a != b for a, b in zip(branch(qa), branch(qb)))
    cost = travel + 1.5 * flips
    if difficulty is not None:
        cost += difficulty(qa, qb)
    return cost


def g_cost(q_grasp, q_place):
    """Wrist-3 wrap between grasp and place (cable wrap / dish spin), non-adjacent waypoints."""
    return 0.8 * max(0.0, abs(q_place[5] - q_grasp[5]) - np.pi / 2)


def straight_line_difficulty(checkers, n=12, weight=8.0, probe=("G2", "C", "L0"), probe_time=0.15, seed=0):
    """Planning difficulty of a pair of consecutive waypoints: fraction of the first edge
    every planner tries (straight joint-space segment; for the carrying arm its projection
    onto the level manifold) that is in collision, times a weight; for the carrying-arm
    transitions (G2->C, C->L0), if that edge is invalid, a short projection RRT-Connect probe
    (0.15 s) adds a large cost when it finds no path. checkers[(w_from, w_to)] = (ArmChecker,
    held spec or None)."""
    from .planning import ArmSpace, rrt_connect
    spaces = {k: ArmSpace(chk, held=h, level=h is not None) for k, (chk, h) in checkers.items()}
    rng = np.random.default_rng(seed)

    def f(w_from, w_to, qa, qb):
        sp = spaces.get((w_from, w_to))
        if sp is None:
            return 0.0
        X = sp.interp(qa, qb, n)
        bad = float((~sp.valid(X)).mean())
        cost = weight * bad
        if bad > 0 and w_from in probe and w_to in ("C", "L0") and sp.level:
            P, _ = rrt_connect(sp, qa, qa + sp.diff(qa, qb[None])[0], rng, time_limit=probe_time, smooth=False)
            if P is None:
                cost += 20.0
        return cost
    return f


def build_ik_qubo(cand, difficulty=None, gamma=1.0):
    W = WAYPOINTS
    Ms = [len(cand[w]) for w in W]
    if min(Ms) == 0:
        return None
    off = np.cumsum([0] + Ms[:-1])
    n = int(sum(Ms))
    h = np.zeros(n)
    J = np.zeros((n, n))
    for wi, w in enumerate(W):
        for c, cd in enumerate(cand[w]):
            h[off[wi] + c] = unary_cost(cd)
    for wi in range(len(W) - 1):
        for a, ca in enumerate(cand[W[wi]]):
            for b, cb in enumerate(cand[W[wi + 1]]):
                dif = None if difficulty is None else (lambda qa, qb, w0=W[wi], w1=W[wi + 1]: difficulty(w0, w1, qa, qb))
                J[off[wi] + a, off[wi + 1] + b] += pair_cost(ca.q, cb.q, dif)
                # while the dish is held it must stay level: a wrist flip (sign of sin q5) is
                # not reachable on the level manifold, so it is effectively forbidden
                if W[wi] in ("G2", "C", "L0") and np.sign(np.sin(ca.q[4])) != np.sign(np.sin(cb.q[4])):
                    J[off[wi] + a, off[wi + 1] + b] += 20.0
                # approach, lift and set-down keep the tool yaw: a yaw change there is not executable
                if (W[wi], W[wi + 1]) in (("G0", "G1"), ("G1", "G2"), ("L0", "L1")) and not _same_yaw(ca.yaw, cb.yaw):
                    J[off[wi] + a, off[wi + 1] + b] += 20.0
    gi, li = W.index("G1"), W.index("L1")
    for a, ca in enumerate(cand["G1"]):
        for b, cb in enumerate(cand["L1"]):
            J[off[gi] + a, off[li] + b] += gamma * g_cost(ca.q, cb.q)
    groups = [list(range(off[i], off[i] + Ms[i])) for i in range(len(W))]
    return OneHotQUBO(n, groups, [], h, J, 0.0, meta=dict(off=off, Ms=Ms))


def decode(prob, bits, cand):
    out = {}
    for wi, w in enumerate(WAYPOINTS):
        g = prob.groups[wi]
        k = int(np.argmax(bits[g]))
        out[w] = cand[w][k]
    return out


def candidates_with_nearest(dish, table_pose, rack_pose, slot_xyz, chk_t, chk_r, M=4, q_start=None):
    """Per waypoint: the configuration the nearest-IK baseline would use, plus the M-1 best
    other candidates. The QUBO can therefore always reproduce the baseline chain, and any
    difference comes from optimising the whole chain jointly."""
    big = waypoint_candidates(dish, table_pose, rack_pose, slot_xyz, chk_t, chk_r, M=32)
    near = nearest_ik(big, RB.Q_TUCK if q_start is None else q_start)
    small = waypoint_candidates(dish, table_pose, rack_pose, slot_xyz, chk_t, chk_r, M=M)
    if near is None:
        return small
    out = {}
    for w in WAYPOINTS:
        lst = [near[w]] + [c for c in small[w] if np.linalg.norm(U.wrap(c.q - near[w].q)) > 1e-3]
        out[w] = lst[:M]
    return out


def make_difficulty(dish, chk_t, chk_r):
    held = held_spec(dish)
    return straight_line_difficulty({("G0", "G1"): (chk_t, None), ("G1", "G2"): (chk_t, None),
                                     ("G2", "C"): (chk_t, held), ("C", "L0"): (chk_r, held), ("L0", "L1"): (chk_r, held)})


def nearest_ik(cand_all, q_start):
    """Baseline (damped least squares from the current configuration converges to the
    nearest solution): walk the waypoints in order, natural yaw first, nearest config."""
    out, q = {}, q_start
    for w in WAYPOINTS:
        C = cand_all[w]
        if not C:
            return None
        # keep the previous waypoint's yaw on the Cartesian moves; otherwise natural yaw first
        prev = out.get({"G1": "G0", "G2": "G1", "L1": "L0"}.get(w, ""))
        pool = [c for c in C if prev is not None and _same_yaw(c.yaw, prev.yaw)]
        if not pool:
            kmin = min(c.k for c in C)
            pool = [c for c in C if c.k == kmin]
        best = min(pool, key=lambda c: np.linalg.norm(U.wrap(c.q - q)))
        out[w] = best
        q = best.q
    return out


def chain_metrics(sel, q_start=None):
    W = WAYPOINTS
    qs = [sel[w].q for w in W]
    travel = sum(float(np.linalg.norm(JW * U.wrap(b - a))) for a, b in zip(qs[:-1], qs[1:]))
    flips = sum(sum(x != y for x, y in zip(branch(a), branch(b))) for a, b in zip(qs[:-1], qs[1:]))
    wrap = abs(sel["L1"].q[5] - sel["G1"].q[5])
    return dict(travel=travel, flips=flips, wrist_wrap=wrap)


def selection_cost(prob, sel_bits):
    return float(prob.energy_bits(sel_bits[None])[0])


def bits_of(prob, cand, sel):
    b = np.zeros(prob.n, np.int8)
    for wi, w in enumerate(WAYPOINTS):
        k = next(i for i, c in enumerate(cand[w]) if c is sel[w])
        b[prob.groups[wi][k]] = 1
    return b
