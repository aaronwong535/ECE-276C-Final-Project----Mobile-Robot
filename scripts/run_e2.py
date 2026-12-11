"""E2: path planning benchmark on held-out layouts (seeds 200+, never used for training).

Settings
  base_static   docking pre-pose queries (dishwasher <-> the 4 table poses, dock -> dishwasher)
  base_dynamic  kinematic base runs among 1-2 walking people (slow 0.5-0.8 / fast 1.0-1.5 m/s,
                paths unknown to the robot), replanning at 10 Hz with the planner's real latency,
                directional speed-and-separation monitoring at 50 Hz
  arm_pick      free arm, tuck -> pre-grasp among the other dishes (half with a reaching hand)
  carry         carrying arm on the level-dish manifold: lift -> carry pose, carry -> pre-place
  arm_random    free arm, random valid start-goal pairs (no task structure)
Planners: rrtstar, rrtc (for carry: projection-based constrained RRT-Connect), mpnet,
ariadne (plain), proposed, and the ablations ab_nobeacon / ab_noobst / ab_nofallback / ab_nocorr.
Output: results/e2.json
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
from qhome import planners as PLN
from qhome import planning as PL
from qhome import robot as RB
from qhome import safety as SF
from qhome.agents import NavGrid, POI, Walker, Tracker
from qhome.collision import ArmChecker, BaseChecker
from qhome.executive import Run
from qhome.scene import DOCK_POSE, dish_prims, dishwasher_pose, make_layout, rack_slots, table_poses

METHODS = ["rrtstar", "rrtc", "mpnet", "ariadne", "proposed", "ab_nobeacon", "ab_noobst", "ab_nofallback", "ab_nocorr"]
LAYOUTS = list(range(200, 206))


class _R:
    pre_pose = staticmethod(Run.pre_pose)


def docking(sp, pose):
    r = _R(); r.base_space = sp
    return Run.docking_pre(r, pose)


def record(res, key, method, P, info, sp, t_override=None):
    ok = P is not None
    clr = float(np.min(sp.clearance(PL.densify(sp, P, 0.05)))) if ok else np.nan
    res.setdefault(key, {}).setdefault(method, []).append(dict(
        success=ok, learned_only=bool(ok and (info.get("learned_ok") or info.get("neural_ok") or method in ("rrtc", "rrtstar"))),
        fallback=bool(info.get("fallback", False)), time=float(t_override or info.get("time", np.nan)),
        length=PL.path_length(sp, P) if ok else np.nan, clearance=clr))


def base_static(res, rng):
    for s in LAYOUTS:
        lay = make_layout(s)
        sp = PL.BaseSpace(BaseChecker(lay.world_floor))
        D = docking(sp, dishwasher_pose())
        qs = [(DOCK_POSE, D)] + [(D, docking(sp, v)) for v in table_poses().values()]
        for a, b in qs:
            if a is None or b is None:
                continue
            for m in METHODS:
                P, info = PLN.plan(m, sp, a, b, rng, "base", dict(layout=lay, context="E"))
                record(res, "base_static", m, P, info, sp)
        print("base_static", s, flush=True)


def base_dynamic(res, rng, methods=("rrtstar", "rrtc", "mpnet", "proposed"), episodes=3):
    hz = 50.0
    for s in LAYOUTS:
        lay = make_layout(s)
        sp = PL.BaseSpace(BaseChecker(lay.world_floor))
        nav = NavGrid(lay.world_floor, 0.26)
        D = docking(sp, dishwasher_pose())
        goals = [docking(sp, v) for v in table_poses().values()]
        for ep in range(episodes):
            n_mov = 1 + ep % 2
            fast = (ep // 2) % 2 == 1
            goal = goals[(s + ep) % 4]
            for m in methods:
                erng = np.random.default_rng(1000 * s + ep)
                walkers = []
                for k in range(n_mov):
                    w = Walker(f"w{k}", np.random.default_rng(erng.integers(1 << 30)), nav,
                               start=["fridge", "island_s", "hallway", "sink"][(ep + k) % 4])
                    w.speed_rng = (1.0, 1.5) if fast else (0.5, 0.8)
                    walkers.append(w)
                out = _episode(m, lay, sp, D, goal, walkers, hz, np.random.default_rng(ep))
                res.setdefault("base_dynamic", {}).setdefault(m, []).append(dict(**out, movers=n_mov, fast=fast))
        print("base_dynamic", s, flush=True)


def _episode(method, lay, sp, start, goal, walkers, hz, rng, t_max=60.0):
    """Kinematic holonomic base: follow the path (path-velocity decomposition), directional SSM,
    replanning at 10 Hz when the path ahead is invalid; a new plan is used only after its
    measured compute time has elapsed."""
    from qhome.trajectory import BasePath
    tracker = Tracker(rng)
    dt = 1.0 / hz
    pose = start.copy(); v = 0.0
    t = 0.0
    predict = method == "proposed"

    def disks(shapes, pose):
        d = SF.runtime_disks(shapes, predict=predict, horizons=(0.0, 0.6, 1.2))
        out = []
        for c, r in d:
            dd = float(RB.footprint_dist_to_points(pose, c[None])[0])
            if dd - r < 0.04:
                r = dd - 0.04
                if r < 0.05:
                    continue
            out.append((c, r))
        return out

    for w in walkers:                                       # walkers start moving
        w.step(0.0, 0.01, None)
    shapes = tracker.observe([w.shape() for w in walkers], 0.0)
    sp.set_runtime(disks(shapes, pose))
    P, info = PLN.plan(method, sp, pose, goal, rng, "base", dict(layout=lay, context="E"), time_limit=1.0)
    lat, n_plan, n_rep, fails = [info["time"]], 1, 0, 0
    path = BasePath(P) if P is not None else None
    pending = None
    s_prog = 0.0
    min_sep = np.inf
    contacts = 0
    stopped = 0.0
    next_check = 0.1
    while t < t_max:
        ctx = dict(robot_xy=pose[:2].copy(), robot_speed=v, robot_yaw=pose[2], carrying_food=False)
        for w in walkers:
            for _ in range(int(round(dt / 0.01))):
                w.step(t, 0.01, ctx)
        t += dt
        true = [w.shape() for w in walkers]
        shapes = tracker.observe(true, t)
        for sh in true:
            d = float(RB.footprint_dist_to_points(pose, sh.xy[None])[0] - sh.r2d)
            min_sep = min(min_sep, d)
            if d < 0 and v > 0.05:
                contacts += 1
        if pending is not None and t >= pending[1]:
            path, s_prog, pending = BasePath(pending[0]), 0.0, None
        if path is None and pending is None and t >= next_check:
            next_check = t + 0.5
            sp.set_runtime(disks(shapes, pose))
            P, info = PLN.plan(method, sp, pose, goal, rng, "base", dict(layout=lay, context="E"), time_limit=0.6)
            lat.append(info["time"]); n_plan += 1
            if P is not None:
                pending = (P, t + info["time"])
            else:
                fails += 1
        if path is None:
            continue
        if t >= next_check and pending is None:
            next_check = t + 0.1
            ahead = path.at(np.linspace(s_prog, min(s_prog + 2.5, path.L), 25))
            dk = disks(shapes, pose)
            if np.any(sp.chk.clearance(ahead, dk) < 0):
                sp.set_runtime(dk)
                P, info = PLN.plan(method, sp, pose, goal, rng, "base", dict(layout=lay, context="E"), time_limit=0.6)
                lat.append(info["time"]); n_plan += 1; n_rep += 1
                if P is not None:
                    pending = (P, t + info["time"])
                else:
                    fails += 1; next_check = t + 0.5
        # speed: directional SSM
        tan = path.at(min(s_prog + 0.15, path.L))[:2] - path.at(s_prog)[:2]
        tan = tan / (np.linalg.norm(tan) + 1e-9)
        v_lim = 0.6
        for sh in shapes:
            d = float(RB.footprint_dist_to_points(pose, sh.xy[None])[0] - sh.r2d)
            u = sh.xy - pose[:2]; u = u / (np.linalg.norm(u) + 1e-9)
            c = tan @ u
            if c <= 0 and d > 0.15:
                continue
            v_lim = min(v_lim, SF.ssm_speed(d, sh.cls, hz) / max(c, 0.3))
        v_lim = min(v_lim, np.sqrt(max(path.L - s_prog, 0)) + 0.03)
        v = min(v_lim, v + 0.8 * dt) if v_lim > v else v_lim
        if v < 0.02:
            stopped += dt
        s_prog = min(path.L, s_prog + v * dt)
        pose = path.at(s_prog)
        if np.linalg.norm(pose[:2] - goal[:2]) < 0.05 and s_prog >= path.L - 1e-6:
            break
    reached = bool(np.linalg.norm(pose[:2] - goal[:2]) < 0.06)
    return dict(success=reached, time=t, contacts=contacts, min_sep=float(min_sep), stop_time=stopped,
                plans=n_plan, replans=n_rep, plan_fail=fails, latency_median=float(np.median(lat)),
                latency_max=float(np.max(lat)))


def arm_queries(res, rng, n_layouts=3):
    rp = dishwasher_pose()
    for s in LAYOUTS[:n_layouts]:
        lay = make_layout(s)
        chk_r = ArmChecker(lay.world, rp)
        for kname, pose in table_poses().items():
            for d in lay.dishes:
                chk = ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes, exclude=(d.idx,)))
                cand = IK.waypoint_candidates(d, pose, rp, rack_slots()[1], chk, chk_r)
                if min(len(c) for c in cand.values()) == 0:
                    continue
                others = [o for o in lay.dishes if o.idx != d.idx]
                held = IK.held_spec(d)
                # a reaching hand from the side of the table (snapshot), every other query
                hand = None
                if (d.idx + s) % 2 == 0:
                    tgt = np.r_[d.xy + rng.normal(0, 0.12, 2), 0.82]
                    sh = tgt + np.r_[rng.normal(0, 0.1, 2) + 0.5 * np.sign(rng.normal(size=2)), 0.3]
                    hand = [(sh, tgt, 0.06)]
                queries = [("arm_pick", "free", pose, kname, chk, None, RB.Q_TUCK, cand["G0"][0].q, hand),
                           ("carry", "carry", pose, kname, chk, held, cand["G2"][0].q, cand["C"][0].q, None),
                           ("carry", "carry", rp, "D", chk_r, held, cand["C"][0].q, cand["L0"][0].q, None)]
                for key, kind, ps, ctxk, ck, h, a, b, caps in queries:
                    sp = PL.ArmSpace(ck, held=h, level=(kind == "carry"))
                    if caps:
                        sp.set_runtime(caps)
                    ctx = dict(layout=lay, context=ctxk, pose=ps, dishes=others if ctxk != "D" else [], held=h)
                    for m in METHODS:
                        P, info = PLN.plan(m, sp, a, b, rng, kind, ctx)
                        record(res, key, m, P, info, sp)
        # random pairs (free arm)
        for kname, pose in table_poses().items():
            chk = ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes))
            sp = PL.ArmSpace(chk)
            X = sp.sample(rng, 400)
            X = X[sp.valid(X)]
            for i in range(0, min(len(X) - 1, 6), 2):
                ctx = dict(layout=lay, context=kname, pose=pose, dishes=lay.dishes)
                for m in METHODS:
                    P, info = PLN.plan(m, sp, X[i], X[i + 1], rng, "free", ctx)
                    record(res, "arm_random", m, P, info, sp)
        print("arm", s, flush=True)


def summarize(res):
    S = {}
    for key, per in res.items():
        S[key] = {}
        for m, rows in per.items():
            r = rows
            f = lambda k: [x[k] for x in r if k in x]
            d = dict(n=len(r), success=float(np.mean(f("success"))))
            if key == "base_dynamic":
                d.update(collisions=int(np.sum(f("contacts"))), min_sep=float(np.min(f("min_sep"))),
                         time=float(np.mean([x["time"] for x in r if x["success"]])) if any(f("success")) else None,
                         latency_median=float(np.median(f("latency_median"))), latency_max=float(np.max(f("latency_max"))),
                         replans=float(np.mean(f("replans"))), stop_time=float(np.mean(f("stop_time"))))
            else:
                d.update(learned_only=float(np.mean(f("learned_only"))), fallback=float(np.mean(f("fallback"))),
                         time_median=float(np.nanmedian(f("time"))), time_p90=float(np.nanpercentile(f("time"), 90)),
                         length=float(np.nanmean(f("length"))), clearance=float(np.nanmean(f("clearance"))))
            S[key][m] = d
    return S


def main():
    rng = np.random.default_rng(0)
    res = {}
    t0 = time.time()
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["static", "arm", "dynamic"]
    if "static" in parts:
        base_static(res, rng); print(f"static done {time.time() - t0:.0f}s", flush=True)
    if "arm" in parts:
        arm_queries(res, rng); print(f"arm done {time.time() - t0:.0f}s", flush=True)
    if "dynamic" in parts:
        base_dynamic(res, rng); print(f"dynamic done {time.time() - t0:.0f}s", flush=True)
    tag = "_".join(parts)
    with open(ROOT / "results" / f"e2_{tag}_raw.json", "w") as f:
        json.dump(res, f, default=float)
    with open(ROOT / "results" / f"e2_{tag}.json", "w") as f:
        json.dump(summarize(res), f, indent=1)
    print(json.dumps(summarize(res), indent=1))


if __name__ == "__main__":
    main()
