"""Full-task executive: clear the dining table into the dishwasher, one dish per trip,
in PyBullet with people and pets around.

Per dish: drive to its parking pose -> free-arm path to pre-grasp -> PBVS approach and
rim grasp (force-closure check) -> lift -> carrying-arm path to the tucked carry pose
(dish level, over the base deck) -> drive to the dishwasher (Slotine-Li carry control,
optional residual GP) -> carrying-arm path to pre-place -> impedance descent into the
slot and release -> retreat -> free-arm path to tuck.

Rates: physics 1 kHz, torque loop 500 Hz, decision step cfg.step_hz (100/50/25 Hz),
agents 100 Hz (world clock, independent of the robot), metrics 100 Hz.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import iksel as IK
from . import planners as PLN
from . import planning as PL
from . import robot as RB
from . import safety as SF
from . import taskplan as TP
from . import ur5e as U
from .agents import DT_WORLD, Household, Tracker
from .collision import ArmChecker, BaseChecker
from .control import (ARM_NOM, LINK_MASS_TRUE_SCALE, BaseMPC, SlotineLi, Slosh, gate, gp_features, plant_disturbance)
from .pbworld import PBWorld
from .qaoa_xy import lp_warm_start, solve
from .scene import DOCK_POSE, dish_prims, dishwasher_pose, rack_slots, table_poses
from .trajectory import BasePath, JointTrajectory

CONFIGS = {
    "B": dict(taskplan="greedy", iksel="nearest", planner="rrtstar", residual="none"),
    "N": dict(taskplan="greedy", iksel="nearest", planner="mpnet", residual="none"),
    "P": dict(taskplan="greedy", iksel="nearest", planner="proposed", residual="none"),
    "Q1": dict(taskplan="qaoa", iksel="qaoa", planner="rrtstar", residual="none"),
    "Q2": dict(taskplan="greedy", iksel="nearest", planner="rrtstar", residual="qk"),
    "F": dict(taskplan="qaoa", iksel="qaoa", planner="proposed", residual="qk"),
    "R": dict(taskplan="exact", iksel="exact", planner="proposed", residual="rbf"),
}


@dataclass
class RunConfig:
    name: str = "F"
    taskplan: str = "qaoa"
    iksel: str = "qaoa"
    planner: str = "proposed"
    residual: str = "qk"            # none | qk | rbf | model
    step_hz: float = 50.0
    base_speed: float = 0.6
    slosh: bool = True
    agents: tuple = ("walker", "diner", "sink", "dog", "cat", "vacuum", "child")
    record_every: float = 0.0
    record_size: tuple = (640, 400)
    max_time: float = 480.0
    seed: int = 0
    log_residuals: bool = False
    gp: object = None
    gating: bool = True
    gp_input: str = "ref"      # "ref": GP inputs from the reference (pure feed-forward); "meas": measured state
    qaoa_p: int = 1
    verbose: bool = False
    max_dishes: int = 99

    @classmethod
    def make(cls, name, **kw):
        d = dict(CONFIGS[name]); d.update(kw)
        return cls(name=name, **d)


class Run:
    def __init__(self, layout, cfg: RunConfig):
        self.lay, self.cfg = layout, cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.W = PBWorld(layout, link_mass_scale=LINK_MASS_TRUE_SCALE, dt=0.002)
        for d in layout.dishes:                    # dry mass in the body, liquid via the slosh model
            import pybullet as p
            if d.liquid > 0:
                p.changeDynamics(self.W.dish_ids[d.idx], -1, mass=d.mass, physicsClientId=self.W.cid)
        self.hh = Household(layout, enable=set(cfg.agents), t_offset=3.0)
        self.tracker = Tracker(np.random.default_rng(cfg.seed + 11))
        self.base_chk = BaseChecker(layout.world_floor)
        self.base_space = PL.BaseSpace(self.base_chk)
        self.dt = 0.002
        self.step_every = int(round(1.0 / (cfg.step_hz * self.dt)))
        self.world_every = int(round(DT_WORLD / self.dt))
        self.dtc = 0.002
        import pybullet as p
        self.W.set_state(DOCK_POSE, RB.Q_TUCK)
        Mfull = np.array(p.calculateMassMatrix(self.W.robot, list(DOCK_POSE) + list(RB.Q_TUCK), physicsClientId=self.W.cid))
        self.sl = SlotineLi(dtc=self.dtc, M_diag=np.diag(Mfull)[3:9])
        self.mpc = [BaseMPC(1.0 / cfg.step_hz) for _ in range(3)]
        self.t = 0.0
        self.held = None
        self.held_dish = None
        self.slosh = None
        self.q_cable0 = RB.Q_TUCK.copy()
        self.W.set_state(DOCK_POSE, RB.Q_TUCK)
        self.base_cmd = np.zeros(3)
        self.base_vel_applied = np.zeros(3)
        self.arm_mode = "joint"
        self.q_d = RB.Q_TUCK.copy(); self.qd_d = np.zeros(6); self.qdd_d = np.zeros(6)
        self.ref_prev = (self.q_d.copy(), np.zeros(6), np.zeros(6))
        self.res_ff = np.zeros(6)
        self.tau = np.zeros(6)
        self.qd_f = np.zeros(6)
        self.q_prev_meas = RB.Q_TUCK.copy()
        self.vb_prev = np.zeros(3); self.ab_f = np.zeros(3)
        self.shapes_obs = []
        self.frames = []
        self.events = []
        self.M = dict(collisions_agent=0, collisions_static=0, min_sep={}, intrusion_time={}, stops=0,
                      stop_time=0.0, wait_time=0.0, replans=0, plan_time=0.0, plan_calls=0, fallbacks=0,
                      plan_fail=0, tilt_max=0.0, slosh_max=0.0, spills=0, dishes_done=0, place_err=[],
                      place_force=[], tcp_err_acc=[], tcp_err_all=[], base_travel=0.0, reparks=0,
                      wrist_flips=0, gp_evals=0, ik_stats=[], arm_travel=0.0, grasp_fail=0)
        self._contact_prev = set()
        self.log = []
        self.res_log = dict(X=[], Y=[], acc=[])
        self.pending_plan = None
        self.carrying_food = False

    # ================================================================ helpers
    def state(self):
        bp, bv, q, qd = self.W.state()
        return bp, bv, q, qd

    def ctx_agents(self, bp, bv):
        return dict(robot_xy=bp[:2].copy(), robot_speed=float(np.linalg.norm(bv[:2])), robot_yaw=float(bp[2]),
                    carrying_food=self.carrying_food, dishes_xy=[d.xy for d in self.lay.dishes
                                                                   if d.idx not in self.done_set])

    def log_event(self, msg):
        self.events.append((round(self.t, 2), msg))
        if self.cfg.verbose:
            print(f"[{self.t:7.2f}] {msg}", flush=True)

    # ================================================================ planning wrappers
    def _ctx(self, kind, context, pose, held=None, exclude=()):
        dishes = [] if context == "D" else [d for d in self.lay.dishes if d.idx not in self.done_set and d.idx not in exclude]
        return dict(layout=self.lay, context=context, pose=pose, dishes=dishes, held=held)

    def _clear_start(self, disks, pose, margin=0.04):
        """Shrink runtime disks that overlap the robot's own pose (otherwise no plan can
        start); a disk that overlaps the goal is kept, so the robot waits for the person."""
        out = []
        for c, r in disks:
            d = float(RB.footprint_dist_to_points(pose, c[None])[0])
            if d - r < margin:
                r = d - margin
                if r < 0.05:
                    continue
            out.append((c, r))
        return out

    _base_tl = 2.0

    @staticmethod
    def pre_pose(pose, back=None):
        """Docking: parking poses are approached straight from behind them (from beyond
        the chairs for the N/S poses between two chairs)."""
        if back is None:
            from .scene import TABLE_C
            between_chairs = abs(abs(pose[2]) - np.pi / 2) < 0.1 and abs(pose[0] - TABLE_C[0]) < 0.1
            back = 0.75 if between_chairs else 0.45
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return np.array([pose[0] - back * c, pose[1] - back * s, pose[2]])

    def docking_pre(self, pose):
        """Longest straight docking segment (0.75 .. 0.2 m) that is free in the static scene."""
        keep = self.base_space.disks
        self.base_space.set_runtime([])
        out = None
        for back in (0.75, 0.6, 0.45, 0.35, 0.25):
            pre = self.pre_pose(pose, back)
            if self.base_space.valid(pre)[0] and self.base_space.edge_valid(pose, pre):
                out = pre
                break
        self.base_space.set_runtime(keep)
        return out

    def _is_parking(self, pose):
        cands = list(table_poses().values()) + [dishwasher_pose()]
        return any(np.linalg.norm(np.asarray(pose)[:2] - c[:2]) < 0.06 for c in cands)

    def plan_base(self, start, goal):
        """Plan between docking pre-poses, with straight docking / undocking segments."""
        s_eff, g_eff = start, goal
        head, tail = [], []
        if self._is_parking(start):
            pre = self.docking_pre(start)
            if pre is not None:
                s_eff, head = pre, [start]
        if self._is_parking(goal):
            pre = self.docking_pre(goal)
            if pre is not None:
                g_eff, tail = pre, [goal]
        if not self.base_space.valid(s_eff)[0]:
            # tracking error left the base too close to furniture: start from a nearby valid pose
            keep = self.base_space.disks
            near = s_eff + np.c_[self.rng.normal(0, 0.06, (60, 2)), self.rng.normal(0, 0.15, 60)]
            ok = self.base_space.valid(near)
            self.base_space.set_runtime(keep)
            if ok.any():
                cand = near[ok]
                s_new = cand[np.argmin(np.linalg.norm(cand[:, :2] - s_eff[:2], axis=1))]
                head = head + [s_eff]
                s_eff = s_new
        P, w = self._plan_base(s_eff, g_eff)
        if P is None:
            return None, w
        P = self._smooth_yaw(P)
        P = np.concatenate([np.array(head).reshape(-1, 3), P, np.array(tail).reshape(-1, 3)], 0)
        return P, w

    def _smooth_yaw(self, P):
        """The footprint is almost square, so yaw is nearly free: replace the planner's yaw by
        a smooth start->goal interpolation where that stays collision-free (no spinning)."""
        P = np.array(P, float)
        if len(P) < 3:
            return P
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
        if d[-1] < 1e-6:
            return P
        dy = PL.angdiff(P[0, 2], P[-1, 2])
        Q = P.copy()
        Q[:, 2] = P[0, 2] + dy * d / d[-1]
        Qd = PL.densify(self.base_space, Q, 0.05)
        return Q if np.all(self.base_space.valid(Qd)) else P

    def _plan_base(self, start, goal):
        predict = self.cfg.planner == "proposed"
        disks = SF.runtime_disks(self.shapes_obs, predict=predict, horizons=(0.0, 0.4))
        disks = self._clear_start(disks, start)
        self.base_space.set_runtime(disks)
        t0 = time.time()
        P, info = PLN.plan(self.cfg.planner, self.base_space, start, goal, self.rng, "base",
                           dict(layout=self.lay, context="E"), time_limit=self._base_tl)
        w = time.time() - t0
        if P is None and disks and getattr(self, "_squeeze", False):
            # blocked for a while: plan with the agents' bodies + 8 cm only (SSM still limits speed)
            sq = [(c, r * 0.0 + rr) for (c, r), rr in zip([(s.xy, s.r2d) for s in self.shapes_obs if s.r2d > 0],
                                                         [s.r2d + 0.08 for s in self.shapes_obs if s.r2d > 0])]
            self.base_space.set_runtime(self._clear_start(sq, start))
            P, info = PLN.plan(self.cfg.planner, self.base_space, start, goal, self.rng, "base",
                               dict(layout=self.lay, context="E"), time_limit=1.0)
            w = time.time() - t0
        if P is None and disks:
            # people standing in the corridor: retry with the snapshot only (yield behind them)
            self.base_space.set_runtime(self._clear_start(SF.runtime_disks(self.shapes_obs, predict=False), start))
            P, info = PLN.plan(self.cfg.planner, self.base_space, start, goal, self.rng, "base",
                               dict(layout=self.lay, context="E"), time_limit=1.0)
            w = time.time() - t0
        self._plan_stats(info, w, P)
        return P, w

    def arm_space(self, pose, context, held=None, level=False, exclude=()):
        extra = [] if context == "D" else dish_prims(self.lay.dishes, exclude=tuple(self.done_set) + tuple(exclude))
        chk = ArmChecker(self.lay.world, pose, extra=extra)
        sp = PL.ArmSpace(chk, held=held, level=level)
        return sp

    def plan_arm(self, sp, start, goal, kind, context, pose, held=None, exclude=()):
        predict = self.cfg.planner == "proposed"
        caps = SF.runtime_caps([s for s in self.shapes_obs if s.cls in ("adult_seated", "cat", "bottle", "adult", "child")],
                               predict=predict, horizons=(0.0, 0.5, 1.0) if predict else (0.0,))
        caps = [c for c in caps if np.linalg.norm(0.5 * (c[0] + c[1])[:2] - RB.arm_T(pose)[:3, 3][:2]) < 1.6]
        sp.set_runtime(caps)
        t0 = time.time()
        P, info = PLN.plan(self.cfg.planner, sp, start, goal, self.rng, kind,
                           self._ctx(kind, context, pose, held, exclude), time_limit=1.5)
        w = time.time() - t0
        if P is None and caps:
            sp.set_runtime([])     # plan for the static scene; the arm SSM pauses for the person / cat
            P, info = PLN.plan(self.cfg.planner, sp, start, goal, self.rng, kind,
                               self._ctx(kind, context, pose, held, exclude), time_limit=3.0)
            w = time.time() - t0
        self._plan_stats(info, w, P)
        return P, w

    def _plan_stats(self, info, w, P):
        self.M["plan_calls"] += 1
        self.M["plan_time"] += w
        if info.get("fallback"):
            self.M["fallbacks"] += 1
        if P is None:
            self.M["plan_fail"] += 1

    # ================================================================ task plan + IK selection
    def prepare(self):
        t0 = time.time()
        occ = self.lay.diner_chair if "diner" in self.cfg.agents else None
        self.plan_info = TP.table_info(self.lay, occ)
        self.plan = TP.make_plan(self.lay, self.cfg.taskplan, p=self.cfg.qaoa_p, seed=self.cfg.seed,
                                 occupied_chair=occ, info=self.plan_info)
        self.M["taskplan"] = dict(poses=[TP.POSES[k] for k in self.plan.poses], slots=self.plan.slots,
                                  order=self.plan.order, table_cost=self.plan.table_cost, rack_cost=self.plan.rack_cost,
                                  stats=self.plan.stats, compute_s=time.time() - t0)
        self.done_set = set()
        self.bad_pose = {}

    def select_ik(self, dish, pose, slot_xyz):
        rp = dishwasher_pose()
        chk_t = ArmChecker(self.lay.world, pose, extra=dish_prims(self.lay.dishes, exclude=tuple(self.done_set) + (dish.idx,)))
        chk_r = ArmChecker(self.lay.world, rp)
        method = self.cfg.iksel
        if method == "nearest":
            cand = IK.waypoint_candidates(dish, pose, rp, slot_xyz, chk_t, chk_r, M=32)
            sel = IK.nearest_ik(cand, RB.Q_TUCK)
            info = dict(method="nearest")
        else:
            cand = IK.candidates_with_nearest(dish, pose, rp, slot_xyz, chk_t, chk_r, M=4)
            prob = IK.build_ik_qubo(cand, IK.make_difficulty(dish, chk_t, chk_r))
            if prob is None:
                return None, {}
            bits, E = prob.exact()
            info = dict(method=method, n=prob.n, exact=E)
            if method == "qaoa":
                r = solve(prob, p=self.cfg.qaoa_p, shots=512, seed=self.cfg.seed + dish.idx, restarts=4)
                bits = r.best_bits
                info.update(p_opt=r.p_opt, p_opt_uniform=r.p_opt_uniform, best=r.best_E, approx=r.approx_ratio)
            sel = IK.decode(prob, bits, cand)
        if sel is None:
            return None, info
        self._cand = cand
        info.update(IK.chain_metrics(sel))
        return sel, info

    # ================================================================ low level: physics + torque loop
    def physics_step(self):
        cfg = self.cfg
        k = int(round(self.t / self.dt))
        bp, bv, q, qd = self.state()
        # 500 Hz torque loop (classical), every physics step
        if True:
            q_m = q + 2e-5 * self.rng.standard_normal(6)
            vel = (q_m - self.q_prev_meas) / self.dtc
            self.q_prev_meas = q_m
            a = 1 - np.exp(-2 * np.pi * 60.0 * self.dtc)
            self.qd_f = self.qd_f + a * (vel - self.qd_f)
            frac = (k % self.step_every) / self.step_every
            q0, qd0, qdd0 = self.ref_prev
            qr = q0 + frac * (self.q_d - q0) if self.arm_mode == "joint" else self.q_d
            qdr = qd0 + frac * (self.qd_d - qd0)
            qddr = qdd0 + frac * (self.qdd_d - qdd0)
            off = RB.held_offset(self.held) if self.held is not None else np.zeros(3)
            if self.arm_mode == "impedance":
                self.tau = self.impedance_torque(q_m, self.qd_f, off)
            else:
                ba = None
                if cfg.residual == "model":
                    ba = self.ab_arm
                self.tau, _ = self.sl.torque(q_m, self.qd_f, qr, qdr, qddr, off, self.held is not None,
                                             self.res_ff if cfg.residual in ("qk", "rbf") else None, ba)
        # plant: friction, cable drag, gear ripple
        tau_apply = self.tau - plant_disturbance(q, qd, self.q_cable0)
        # base velocity command, rate-limited at 1 kHz
        amax = np.array([0.7, 0.7, 1.2]) if self.held is not None else np.array([1.0, 1.0, 1.6])
        dv = np.clip(self.base_cmd - self.base_vel_applied, -amax * self.dt, amax * self.dt)
        self.base_vel_applied = self.base_vel_applied + dv
        self.W.command(self.base_vel_applied, [4000, 4000, 2000], tau_apply)
        # slosh: driven by the base acceleration (the dominant excitation while carrying; the arm
        # holds the dish still in the tucked pose). Using the base IMU signal instead of the
        # measured dish/TCP acceleration avoids an artificial algebraic loop (the liquid force
        # would otherwise feed back into its own input within one physics step).
        if self.slosh is not None and self.held_dish is not None:
            pos, _ = self.W.dish_pose(self.held_dish.idx)
            a_h = np.clip(self.ab_f[:2], -3, 3) if hasattr(self, "ab_f") else np.zeros(2)
            f = self.slosh.step(a_h, self.dt)
            self.W.apply_dish_force(self.held_dish.idx, f, pos)
        for d in self.lay.dishes:          # liquid weight of dishes still on the table / in the rack
            if d.liquid > 0 and (self.held_dish is None or d.idx != self.held_dish.idx):
                pos, _ = self.W.dish_pose(d.idx)
                self.W.apply_dish_force(d.idx, [0, 0, -d.liquid * 9.81], pos)
        self.W.step()
        self.t += self.dt

    def impedance_torque(self, q, qd, off):
        """Cartesian impedance (L6): tau = J^T (K e - D v) + gravity/payload compensation."""
        T = RB.fk_tcp(q)[0]
        Jv, Jw = U.jacobian(q[None])
        J = np.concatenate([Jv[0], Jw[0]], 0)
        v = J @ qd
        e_p = self.imp_target - T[:3, 3]
        R_d = self.imp_R
        e_r = 0.5 * (np.cross(T[:3, 0], R_d[:, 0]) + np.cross(T[:3, 1], R_d[:, 1]) + np.cross(T[:3, 2], R_d[:, 2]))
        K = np.r_[self.imp_K, 250.0, 250.0, 120.0]
        D = np.r_[self.imp_D, 12.0, 12.0, 6.0]
        F = K * np.r_[e_p, e_r] - D * v
        F[:3] += getattr(self, "imp_I", np.zeros(3))
        tau_g, Yp = RB.model_terms(q[None], qd[None], np.zeros((1, 6)), np.zeros((1, 6)), np.zeros(1), off, np.zeros(6))
        tau = J.T @ F + tau_g[0] + Yp[0] * self.sl.m_hat - 1.5 * qd * np.array([1, 1, 1, 0.3, 0.3, 0.3])
        tau = tau + getattr(self, "imp_bias", np.zeros(6))
        return np.clip(tau, -U.TAU_MAX, U.TAU_MAX)

    def advance(self, until_fn, timeout, on_step):
        """Run physics until until_fn() is true; on_step() every decision step."""
        t_end = self.t + timeout
        while self.t < t_end and self.t < self.cfg.max_time:
            k = int(round(self.t / self.dt))
            if k % self.world_every == 0:
                self.world_tick()
            if k % self.step_every == 0:
                self.decision_common()
                on_step()
                if until_fn():
                    return True
            self.physics_step()
        return False

    # ================================================================ 100 Hz world clock: agents + metrics
    def world_tick(self):
        bp, bv, q, qd = self.state()
        self.hh.advance_to(self.t + DT_WORLD, self.ctx_agents(bp, bv))
        shapes = self.hh.shapes()
        self.true_shapes = shapes
        self.W.update_agents(shapes) if (self.cfg.record_every > 0) else None
        # metrics: separation and contact
        now = set()
        sep_people, sep_pets = np.inf, np.inf
        for s in shapes:
            if s.cls == "bottle":
                continue
            db = SF.base_agent_distance(bp, s)
            da = SF.arm_agent_distance(bp, q[None], s, self.held)
            d = min(db, da)
            if s.cls in ("adult", "adult_seated", "child"):
                sep_people = min(sep_people, d)
            elif s.cls in ("dog", "cat"):
                sep_pets = min(sep_pets, d)
            key = s.cls
            self.M["min_sep"][key] = min(self.M["min_sep"].get(key, np.inf), d)
            if d < 0.5:
                self.M["intrusion_time"][key] = self.M["intrusion_time"].get(key, 0.0) + DT_WORLD
            if d < 0.0:
                now.add(s.name)
                if s.name not in self._contact_prev:
                    self.M["collisions_agent"] += 1
                    speed = float(np.linalg.norm(bv[:2]))
                    Jv, _ = U.jacobian(q[None])
                    arm_speed = float(np.linalg.norm(Jv[0] @ qd))        # TCP speed (m/s)
                    if speed > 0.05 or arm_speed > 0.05:
                        self.M["collisions_robot_moving"] = self.M.get("collisions_robot_moving", 0) + 1
                    self.log_event(f"CONTACT with {s.name} ({s.cls}), base speed {speed:.2f} m/s, TCP speed {arm_speed:.2f} m/s")
        self._contact_prev = now
        # static collision check (base footprint)
        if self.base_chk.clearance(bp[None])[0] < -0.02:
            if not getattr(self, "_in_static_contact", False):
                self.M["collisions_static"] += 1
                self.log_event(f"base touches furniture at {np.round(bp, 2).tolist()} during {getattr(self, 'phase', '')} "
                               f"(cmd {np.round(self.base_cmd, 2).tolist()})")
            self._in_static_contact = True
        else:
            self._in_static_contact = False
        # dish tilt / slosh / spills
        if self.held_dish is not None:
            _, qq = self.W.dish_pose(self.held_dish.idx)
            import pybullet as p
            R = np.array(p.getMatrixFromQuaternion(qq)).reshape(3, 3)
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            if getattr(self, "phase", "") != "place":
                self.M["tilt_max"] = max(self.M["tilt_max"], tilt)
            sl = np.degrees(self.slosh.angle) if self.slosh is not None else 0.0
            self.M["slosh_max"] = max(self.M["slosh_max"], sl)
            if (tilt > 10.0 or sl + tilt > 25.0) and not self._spilled and getattr(self, "phase", "") != "place":
                self._spilled = True
                self.M["spills"] += 1
                self.log_event(f"spill: tilt {tilt:.1f} deg, slosh {sl:.1f} deg (phase {getattr(self, 'phase', '?')})")
        # recording
        if self.cfg.record_every > 0 and (len(self.frames) == 0 or self.t - self.frames[-1][0] >= self.cfg.record_every - 1e-9):
            self.W.update_agents(shapes)
            img = self.W.render(*self.cfg.record_size)
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(np.asarray(img, np.uint8)[..., :3]).save(buf, "JPEG", quality=88)
            img = buf.getvalue()                     # JPEG bytes: a 10-minute run fits in memory
            self.frames.append((self.t, img, dict(phase=getattr(self, "phase", ""), dish=getattr(self, "cur_dish", None),
                                                    base=bp.copy(), shapes=[(s.cls, s.xy.copy()) for s in shapes])))
        self.log.append((self.t, bp.copy(), bv.copy(), getattr(self, "phase", ""), sep_people, sep_pets,
                         float(np.linalg.norm(self.base_cmd[:2])), self.held_dish.idx if self.held_dish is not None else -1))

    # ================================================================ decision step (f_step)
    def decision_common(self):
        bp, bv, q, qd = self.state()
        self.ref_prev = (self.q_d.copy(), self.qd_d.copy(), self.qdd_d.copy())
        self.shapes_obs = self.tracker.observe(getattr(self, "true_shapes", []), self.t)
        # base acceleration (IMU-like, filtered), in the arm frame
        dtc = 1.0 / self.cfg.step_hz
        ab = (bv - self.vb_prev) / dtc
        self.vb_prev = bv.copy()
        self.ab_f = 0.6 * self.ab_f + 0.4 * ab
        c, s = np.cos(bp[2]), np.sin(bp[2])
        self.ab_arm = np.array([c * self.ab_f[0] + s * self.ab_f[1], -s * self.ab_f[0] + c * self.ab_f[1], 0.0])
        # residual GP feed-forward (the quantum part that runs every decision step)
        if self.cfg.gp_input == "meas":
            # measured joint state (the residual model then sits inside the feedback loop and
            # sees lam * velocity error through the reference acceleration)
            qdd_r = self.qdd_d - self.sl.lam * (self.qd_f - self.qd_d)
            X = gp_features(q, self.qd_f, qdd_r, self.ab_arm, bv[2], self.ab_f[2], self.sl.m_hat)
        else:
            # reference joint state + the base IMU: a pure feed-forward, held for one decision step
            X = gp_features(self.q_d, self.qd_d, self.qdd_d, self.ab_arm, bv[2], self.ab_f[2], self.sl.m_hat)
        if self.cfg.residual in ("qk", "rbf") and self.cfg.gp is not None and self.arm_mode == "joint":
            mu, var = self.cfg.gp.predict(X, return_var=True)
            g = gate(var) if self.cfg.gating else 1.0
            self.res_ff = np.clip((g * mu)[0], -25, 25)
            self.M["gp_evals"] += 1
        else:
            self.res_ff = np.zeros(6)
        if self.cfg.log_residuals and self.arm_mode == "joint":
            self._log_residual(q, X)
        # tracking error metrics
        if self.arm_mode == "joint":
            T = RB.fk_tcp(np.stack([q, self.q_d]))
            e = float(np.linalg.norm(T[0, :3, 3] - T[1, :3, 3]))
            self.M["tcp_err_all"].append(e)
            if self.held is not None and np.linalg.norm(self.ab_f[:2]) > 0.15:
                self.M["tcp_err_acc"].append(e)

    def _log_residual(self, q, X):
        if not hasattr(self, "_qd_prev_log"):
            self._qd_prev_log = self.qd_f.copy()
        dtc = 1.0 / self.cfg.step_hz
        qdd_meas = (self.qd_f - self._qd_prev_log) / dtc + 0.3 * self.rng.standard_normal(6)
        self._qd_prev_log = self.qd_f.copy()
        off = RB.held_offset(self.held) if self.held is not None else np.zeros(3)
        tau_mod, Yp = RB.model_terms(q[None], self.qd_f[None], self.qd_f[None], qdd_meas[None], np.zeros(1), off, ARM_NOM)
        r = self.tau - tau_mod[0] - Yp[0] * self.sl.m_hat
        if self.cfg.residual in ("qk", "rbf"):
            r = r - self.res_ff
        self.res_log["X"].append(X[0]); self.res_log["Y"].append(r)
        self.res_log["acc"].append(float(np.linalg.norm(self.ab_f[:2])))

    # ================================================================ actions
    def pose_blocked(self, pose):
        """A parking pose is unusable if a person is (or sits) within 0.35 m of it: the
        robot would intrude on them and SSM would stop it anyway. Pets move on, so they do
        not block a pose."""
        for s in self.shapes_obs:
            if s.r2d <= 0 or s.cls not in ("adult", "adult_seated", "child"):
                continue
            d = float(RB.footprint_dist_to_points(np.asarray(pose), s.xy[None])[0] - s.r2d)
            if d < 0.35:
                return True
        return False

    def choose_table_pose(self, d_idx, skip=()):
        """Planned pose first; if a person occupies it, the next reachable pose by cost."""
        info = self.plan_info
        order = [self.plan.poses[d_idx]] + [k for k in np.argsort(2 * info.b + info.a[d_idx] + info.h)
                                             if info.reach[d_idx, k] and k != self.plan.poses[d_idx]]
        order = [k for k in order if k not in skip and k not in self.bad_pose.get(d_idx, ())]
        for k in order:
            if not self.pose_blocked(table_poses()[TP.POSES[k]]):
                if k != self.plan.poses[d_idx] and self.plan.poses[d_idx] not in skip \
                        and self.plan.poses[d_idx] not in self.bad_pose.get(d_idx, ()):
                    self.M["reparks"] += 1
                    self.log_event(f"pose {TP.POSES[self.plan.poses[d_idx]]} occupied by a person -> using {TP.POSES[k]}")
                return k
        return None

    def _yield_cmd(self, bp):
        """Deadlock with a person or pet right next to the robot: move slowly away from it
        (never towards anyone) if the static scene allows it."""
        rep = np.zeros(2)
        for s in self.shapes_obs:
            if s.r2d <= 0:
                continue
            d = float(RB.footprint_dist_to_points(bp, s.xy[None])[0] - s.r2d)
            if d < 0.6:
                u = bp[:2] - s.xy
                rep += u / (np.linalg.norm(u) + 1e-9) / max(d, 0.05)
        if np.linalg.norm(rep) < 1e-6:
            return np.zeros(3)
        u = rep / np.linalg.norm(rep)
        nxt = np.r_[bp[:2] + 0.15 * u, bp[2]]
        if self.base_chk.clearance(nxt[None])[0] < 0.03:
            return np.zeros(3)
        for s in self.shapes_obs:            # never move towards anyone (1 s prediction)
            if s.r2d <= 0:
                continue
            fut = s.xy + s.vel * 1.0
            if (RB.footprint_dist_to_points(nxt, fut[None])[0] < RB.footprint_dist_to_points(bp, fut[None])[0]
                    and RB.footprint_dist_to_points(bp, fut[None])[0] - s.r2d < 0.8):
                return np.zeros(3)
        self.M["yields"] = self.M.get("yields", 0) + 1
        return np.r_[0.10 * u, 0.0]

    def act_nav(self, goal, carrying=False):
        self.phase = "nav_carry" if carrying else "nav"
        bp, bv, _, _ = self.state()
        start_pose = bp.copy()
        path, w = self.plan_base(bp, goal)
        tries = 0
        while path is None and tries < 20:
            self.M["wait_time"] += 0.5
            self.base_cmd = np.zeros(3)
            self.advance(lambda: False, 0.5, lambda: None)
            bp, _, _, _ = self.state()
            path, w = self.plan_base(bp, goal)
            tries += 1
        if path is None:
            near = [f"{s.name}({s.cls}) {min(np.linalg.norm(s.xy - bp[:2]), np.linalg.norm(s.xy - goal[:2])):.2f} m"
                    for s in self.shapes_obs if s.r2d > 0 and min(np.linalg.norm(s.xy - bp[:2]), np.linalg.norm(s.xy - goal[:2])) < 1.2]
            self.log_event("base planning failed; agents near start/goal: " + (", ".join(near) or "none"))
            return False
        bpath = BasePath(path)
        st = dict(s=0.0, path=bpath, next_check=self.t + 0.1, pending=None, blocked_since=None, v=0.0)
        vmax = self.cfg.base_speed * (0.75 if carrying else 1.0)
        a_brake = 0.7 if carrying else 1.0

        def on_step():
            bp, bv, q, _ = self.state()
            dt = 1.0 / self.cfg.step_hz
            P = st["path"]
            # pending replanned path becomes available after its compute latency
            if st["pending"] is not None and self.t >= st["pending"][1]:
                st["path"] = BasePath(st["pending"][0]); st["pending"] = None
                P = st["path"]
                st["s"] = P.project(bp[:2], 0.0, window=2.5)      # the robot moved during the planning latency
            # speed and separation monitoring (+ class-specific margins)
            v_lim = vmax
            tan = P.at(min(st["s"] + 0.15, P.L))[:2] - P.at(st["s"])[:2]
            tan = tan / (np.linalg.norm(tan) + 1e-9)
            for s in self.shapes_obs:
                if s.r2d <= 0:
                    continue
                d = float(RB.footprint_dist_to_points(bp, s.xy[None])[0] - s.r2d)
                u = s.xy - bp[:2]; u = u / (np.linalg.norm(u) + 1e-9)
                closing = tan @ u
                agent_closing = float(-(s.vel @ u))
                if closing <= 0.0 and agent_closing < 0.2 and d > SF.CLASS_PARAMS.get(s.cls, SF.CLASS_PARAMS["adult"])["C"] + SF.Z_SENSE:
                    continue        # moving away from an agent that is not coming closer (directional SSM)
                v_h = SF.closing_speed_bound(s.cls, s.vel, u)
                v = SF.ssm_speed(d, s.cls, self.cfg.step_hz, a_brake, v_h=v_h)
                v_lim = min(v_lim, v / max(closing, 0.3))
            v_ssm = v_lim
            remaining = P.L - st["s"]
            v_lim = min(v_lim, np.sqrt(2 * 0.5 * max(remaining, 0)) + 0.03, P.curvature_speed(st["s"], vmax))
            if v_ssm < 0.02:
                if st["blocked_since"] is None:
                    st["blocked_since"] = self.t
                    self.M["stops"] += 1
                self.M["stop_time"] += dt
            else:
                st["blocked_since"] = None
            # replanning at 10 Hz when the path ahead is invalid (or blocked for > 2.5 s)
            if self.t >= st["next_check"] and st["pending"] is None:
                st["next_check"] = self.t + 0.1
                ahead = P.at(np.linspace(st["s"], min(st["s"] + 2.5, P.L), 25))
                disks = self._clear_start(SF.runtime_disks(self.shapes_obs, predict=False), bp)
                cl = self.base_chk.clearance(ahead, disks)
                near_bad = np.any(cl[:15] < 0.0)            # someone stands on the next ~1.5 m of the path
                bad = near_bad and self.t - st.get("last_replan", -9) > 2.0 and v_ssm < 0.05
                blocked = st["blocked_since"] is not None and self.t - st["blocked_since"] > 2.0
                if bad or blocked:
                    st["last_replan"] = self.t
                    self._base_tl = 0.6
                    self._squeeze = st["blocked_since"] is not None and self.t - st["blocked_since"] > 6.0
                    newp, w = self.plan_base(bp, goal)
                    self._squeeze = False
                    self._base_tl = 2.0
                    self.M["replans"] += 1
                    if newp is not None:
                        st["pending"] = (newp, self.t + w)
                        if blocked:
                            st["blocked_since"] = self.t
                    else:
                        st["next_check"] = self.t + 0.5      # back off; SSM keeps the robot safe meanwhile
            # time-based progress along the path (path-velocity decomposition); hold the
            # reference if the base lags more than 15 cm
            ref_now = P.at(st["s"])
            lag = np.linalg.norm(ref_now[:2] - bp[:2])
            if lag > 0.25:
                st["s"] = P.project(bp[:2], st["s"], window=1.0)
                ref_now = P.at(st["s"]); lag = np.linalg.norm(ref_now[:2] - bp[:2])
            if v_lim > st["v"]:
                st["v"] = min(v_lim, st["v"] + 0.8 * a_brake * dt)
            else:
                st["v"] = max(v_lim, st["v"] - 2.0 * a_brake * dt) if v_ssm >= 0.02 else 0.0
            if lag < 0.15:
                st["s"] = min(P.L, st["s"] + st["v"] * dt)
            if getattr(self, "_debug_nav", False) and int(round(self.t * 50)) % 50 == 0:
                print(f"     dbg t={self.t:.1f} v_ssm={v_ssm:.2f} v_lim={v_lim:.2f} v={st['v']:.2f} s={st['s']:.2f}/{P.L:.2f} lag={lag:.2f} pending={st['pending'] is not None}")
            H = self.mpc[0].H
            s_ref = np.minimum(st["s"] + st["v"] * dt * np.arange(1, H + 1), P.L)
            refp = P.at(s_ref)
            refv = np.gradient(refp, dt, axis=0)
            cmd = np.zeros(3)
            for ax in range(3):
                x0 = bp[ax]
                rp_ax = refp[:, ax]
                if ax == 2:
                    rp_ax = x0 + np.array([PL.angdiff(x0, r) for r in rp_ax])
                acc = self.mpc[ax].accel(x0, bv[ax], rp_ax, refv[:, ax])
                cmd[ax] = bv[ax] + acc * dt * 3.0
            sp = np.linalg.norm(cmd[:2])
            vcap = max(v_ssm, 0.0) if v_ssm < vmax else vmax
            if sp > vcap + 1e-6:
                cmd[:2] *= vcap / sp
            if v_ssm < 0.02:
                cmd[:] = 0.0
                if st["blocked_since"] is not None and self.t - st["blocked_since"] > 4.0:
                    cmd = self._yield_cmd(bp)
            cmd[2] = np.clip(cmd[2], -0.8, 0.8)
            self.base_cmd = cmd

        def done():
            bp, bv, _, _ = self.state()
            return (np.linalg.norm(bp[:2] - goal[:2]) < 0.03 and abs(PL.angdiff(bp[2], goal[2])) < 0.04
                    and np.linalg.norm(bv) < 0.03)

        ok = self.advance(done, 120.0, on_step)
        self.base_cmd = np.zeros(3)
        self.advance(lambda: False, 0.3, lambda: None)
        bp, _, _, _ = self.state()
        self.M["base_travel"] += bpath.L
        if not ok:
            # accept a slightly worse final pose rather than fail (fine alignment tolerance 6 cm)
            ok = np.linalg.norm(bp[:2] - goal[:2]) < 0.06
            self.log_event(f"nav ended {'near' if ok else 'FAILED'} goal (err {np.linalg.norm(bp[:2] - goal[:2]):.3f} m)")
        return ok

    def adapt_goal(self, q_goal, nominal, pose):
        """Joint goal selected at the nominal parking pose -> the same world TCP pose from the
        pose the base actually parked at (a few cm off), same IK branch."""
        if nominal is None or np.linalg.norm(np.asarray(nominal)[:2] - np.asarray(pose)[:2]) < 1e-4:
            return q_goal
        T_w = RB.arm_T(nominal) @ RB.fk_tcp(q_goal)[0]
        Q = RB.ik_tcp(np.linalg.inv(RB.arm_T(pose)) @ T_w)
        if len(Q) == 0:
            return q_goal
        Q = q_goal + U.wrap(np.asarray(Q) - q_goal)
        k = int(np.argmin(np.linalg.norm(Q - q_goal, axis=1)))
        return Q[k] if np.linalg.norm(Q[k] - q_goal) < 0.4 else q_goal

    def arm_to_waypoint(self, sel, w, kind, context, pose, held=None, exclude=(), nominal=None):
        """Move to waypoint w; if no path to the selected configuration is found, try the
        waypoint's other IK candidates (same TCP target, different arm configuration).
        `nominal` = the parking pose the waypoint was selected for (world-located waypoints)."""
        if self.act_arm_path(self.adapt_goal(sel[w].q, nominal, pose), kind, context, pose, held, exclude):
            return True
        others = [c for c in getattr(self, "_cand", {}).get(w, []) if c is not sel[w]]
        q_now = self.state()[2]
        # the wrist branch cannot change while the dish is held level: an alternative grasp
        # must match the carry pose's branch, an alternative carry / pre-place pose the
        # current one
        ws = lambda q: np.sign(np.sin(q[4]))
        if w == "G0" and "C" in sel:
            others = [c for c in others if ws(c.q) == ws(sel["C"].q)]
        elif w in ("C", "L0"):
            others = [c for c in others if ws(c.q) == ws(q_now)]
        same_yaw = lambda c: abs(PL.angdiff(c.yaw, sel[w].yaw)) < 1e-3
        for c in sorted(others, key=lambda c: (not same_yaw(c), np.linalg.norm(U.wrap(c.q - q_now))))[:3]:
            self.log_event(f"retrying {w} with another IK solution")
            if self.act_arm_path(self.adapt_goal(c.q, nominal, pose), kind, context, pose, held, exclude):
                sel[w] = c
                return True
        return False

    def act_arm_path(self, goal_q, kind, context, pose, held=None, exclude=(), vmax=None):
        self.phase = f"arm_{kind}"
        _, _, q, _ = self.state()
        sp = self.arm_space(pose, context, held, level=(kind == "carry"), exclude=exclude)
        cands = [self.q_d.copy(), q.copy()]
        if kind == "carry":
            cands = [sp.project(c)[0] for c in cands]
        start = next((c for c in cands if sp.valid(c)[0]), cands[0])
        if not sp.valid(start)[0]:
            # just after a grasp / lift / release the arm can sit a few mm closer to the table or
            # the rack than the planning margin: relax the margin for this query (never below -5 mm)
            cl0 = float(sp.clearance(start[None])[0])
            in_box = bool(np.all((start >= sp.vlo) & (start <= sp.vhi)))
            tilt_ok = (not sp.level) or PL.tool_tilt(start[None])[0] < sp.tilt_tol
            if in_box and tilt_ok and cl0 > -0.005:
                sp.margin = min(sp.margin, cl0 - 0.002)
        if not sp.valid(start)[0]:
            cl, parts = sp.chk.clearance(start[None], held, return_parts=True)
            self.log_event(f"arm start invalid ({kind}): clearance {float(cl[0]):.3f} "
                           f"static {float(parts['static'][0]):.3f} self {float(parts['self'][0]):.3f} "
                           f"tilt {np.degrees(PL.tool_tilt(start[None])[0]):.1f} deg")
            # move straight up 3 cm (Cartesian) and try again
            T = RB.fk_tcp(start)[0]
            Q = RB.ik_tcp(np.r_[np.c_[T[:3, :3], T[:3, 3] + [0, 0, 0.03]], [[0, 0, 0, 1]]])
            if len(Q):
                Q = start + np.array([sp.diff(start, x[None])[0] for x in Q])
                k = int(np.argmin(np.linalg.norm(Q - start, axis=1)))
                if sp.valid(Q[k])[0]:
                    start = Q[k]
        cl_g = float(sp.clearance(goal_q[None])[0])
        if 0.003 < cl_g < sp.margin and bool(np.all((goal_q >= sp.vlo) & (goal_q <= sp.vhi))):
            sp.margin = min(sp.margin, cl_g - 0.001)     # marginal goal (base parked a little off)
        P, w = self.plan_arm(sp, start, goal_q, kind, context, pose, held, exclude)
        tries = 0
        while P is None and tries < 3:
            self.advance(lambda: False, 0.5, lambda: None)
            P, w = self.plan_arm(sp, start, goal_q, kind, context, pose, held, exclude)
            tries += 1
        if P is None:
            sp.set_runtime([])
            gq = start + sp.diff(start, goal_q[None])[0]
            vs, vg = bool(sp.valid(start)[0]), bool(sp.valid(gq)[0])
            if not vg:
                self.log_event(f"   goal {np.round(gq, 3).tolist()} start {np.round(start, 3).tolist()} "
                               f"in box {bool(np.all((gq >= sp.vlo) & (gq <= sp.vhi)))} tilt {np.degrees(PL.tool_tilt(gq[None])[0]):.2f}")
            cl, parts = sp.chk.clearance(np.array([start, goal_q]), held, return_parts=True)
            self.log_event(f"arm planning failed ({kind}): start valid {vs}, goal valid {vg}, clearance "
                           f"{np.round(cl, 3).tolist()}, static {np.round(parts['static'], 3).tolist()}, "
                           f"self {np.round(parts['self'], 3).tolist()}, tilt {np.round(np.degrees(PL.tool_tilt(np.array([start, goal_q]))), 1).tolist()}")
            return False
        if kind == "carry":
            # keep the reference on the level manifold between the planner's nodes as well
            D = PL.densify(sp, np.asarray(P), 0.04)
            Dp = sp.project(D)
            Dp = PL.unwrap_path(Dp, sp)
            ok_p = (PL.tool_tilt(Dp) < np.deg2rad(2.0)) & (np.linalg.norm(Dp - D, axis=1) < 0.15)
            P = np.where(ok_p[:, None], Dp, D)
            P[0], P[-1] = D[0], D[-1]
        traj = JointTrajectory(P, vmax=vmax or (0.6 if kind == "carry" else 0.9), amax=1.2,
                               valid_fn=lambda X: sp.valid(X))
        self.M["arm_travel"] += traj.L
        st = dict(tau=-w, blocked_since=None)        # planning latency: the arm waits w seconds

        def on_step():
            bp, _, q, _ = self.state()
            dt = 1.0 / self.cfg.step_hz
            # arm speed and separation monitoring (hand, cat, bottle, people)
            scale = 1.0
            Tr = SF.reaction_time(self.cfg.step_hz)
            for s in self.shapes_obs:
                if s.cls in ("vacuum", "dog"):
                    continue
                d = SF.arm_agent_distance(bp, q[None], s, held)
                v_h = 1.0 if s.cls in ("adult_seated", "adult", "child") else (2.0 if s.cls == "cat" else 0.3)
                d_stop = 0.05 + v_h * Tr
                scale = min(scale, float(np.clip((d - d_stop) / 0.20, 0, 1)))
            if scale <= 0:
                if st["blocked_since"] is None:
                    st["blocked_since"] = self.t
                    self.M["stops"] += 1
                self.M["stop_time"] += dt
            else:
                st["blocked_since"] = None
            st["tau"] += scale * dt
            qd_, qdd_ = traj.at(max(st["tau"], 0))[1:]
            self.q_d, self.qd_d, self.qdd_d = traj.at(max(st["tau"], 0))[0], qd_ * scale, qdd_ * scale

        def done():
            _, _, q, qd = self.state()
            if st["tau"] < traj.T:
                return False
            e = np.linalg.norm(q - self.q_d)
            return e < 0.03 or (st["tau"] > traj.T + 1.5 and e < 0.10)

        ok = self.advance(done, traj.T + 30.0, on_step)
        self.qd_d = np.zeros(6); self.qdd_d = np.zeros(6)
        if not ok:
            _, _, q, _ = self.state()
            self.log_event(f"arm path ({kind}) timed out: tau {st['tau']:.1f}/{traj.T:.1f}, |q - q_d| {np.linalg.norm(q - self.q_d):.3f}")
        return ok

    def act_cartesian(self, target_world, pose, speed=0.05, tol=0.004, measure_noise=0.0, timeout=8.0, name="cart",
                      tol_act=0.008):
        """Resolved-rate straight-line TCP motion (PBVS when the target is measured)."""
        self.phase = name
        T_arm = RB.arm_T(pose)
        tgt_arm = (target_world - T_arm[:3, 3]) @ T_arm[:3, :3]
        noise = measure_noise * self.rng.standard_normal(3)

        def on_step():
            _, _, q, _ = self.state()
            dt = 1.0 / self.cfg.step_hz
            T = RB.fk_tcp(self.q_d)[0]
            e = (tgt_arm + noise) - T[:3, 3]
            n = np.linalg.norm(e)
            v = e / max(n, 1e-9) * min(speed, 2.0 * n)
            Rd = self._R_hold
            e_r = 0.5 * (np.cross(T[:3, 0], Rd[:, 0]) + np.cross(T[:3, 1], Rd[:, 1]) + np.cross(T[:3, 2], Rd[:, 2]))
            Jv, Jw = U.jacobian(self.q_d[None])
            J = np.concatenate([Jv[0], Jw[0]], 0)
            xd = np.r_[v, 2.0 * e_r]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), xd)
            self.q_d = self.q_d + dq * dt
            self.qd_d = dq
            self.qdd_d = np.zeros(6)

        R0 = RB.fk_tcp(self.q_d)[0][:3, :3]
        x = R0[:, 0].copy(); x[2] = 0.0; x /= np.linalg.norm(x) + 1e-9
        z = np.array([0.0, 0.0, -1.0])
        self._R_hold = np.stack([x, np.cross(z, x), z], 1)        # tool straight down, keep the yaw

        def done():
            T = RB.fk_tcp(self.q_d)[0]
            _, _, q, _ = self.state()
            Ta = RB.fk_tcp(q)[0]
            return np.linalg.norm((tgt_arm + noise) - T[:3, 3]) < tol and np.linalg.norm(Ta[:3, 3] - T[:3, 3]) < tol_act

        ok = self.advance(done, timeout, on_step)
        self.qd_d = np.zeros(6)
        return ok

    def act_place(self, dish, pose, slot_xyz, l1_world):
        """Impedance descent into the slot; release on contact."""
        import pybullet as p
        self.phase = "place"
        T_arm = RB.arm_T(pose)
        _, _, q, _ = self.state()
        Tq = RB.fk_tcp(q)[0]
        self.imp_R = getattr(self, "_R_hold", Tq[:3, :3]).copy()
        target = (l1_world - T_arm[:3, 3]) @ T_arm[:3, :3]
        self.imp_target = Tq[:3, 3].copy()
        self.imp_K = np.array([900.0, 900.0, 500.0])
        self.imp_D = np.array([60.0, 60.0, 45.0])
        self.imp_I = np.zeros(3)
        # bumpless transfer: start from exactly the torque that held the arm still in joint mode
        # (the impedance law alone would let friction, cable drag and model error shift the
        # dish sideways by centimetres before the integral term catches up)
        self.imp_bias = np.zeros(6)
        _, _, q_b, _ = self.state()
        self.imp_bias = np.clip(self.tau - self.impedance_torque(q_b, self.qd_f, RB.held_offset(self.held)), -40, 40)
        self.arm_mode = "impedance"
        rack_ids = [self.W.static_ids[n] for n in self.W.static_ids if n.startswith("rack") or n.startswith("tines")]
        bid = self.W.dish_ids[dish.idx]
        st = dict(fmax=0.0, contact_t=None)
        z_final = slot_xyz[2] + dish.h / 2

        def on_step():
            dt = 1.0 / self.cfg.step_hz
            e = target - self.imp_target
            self.imp_target = self.imp_target + np.clip(e, -0.04 * dt, 0.04 * dt)
            f = sum(self.W.contact_force(bid, r) for r in rack_ids)
            st["fmax"] = max(st["fmax"], f)
            dz = self.W.dish_pose(dish.idx)[0][2] - z_final
            if st["contact_t"] is None:
                # integral action on the position error (joint friction and cable drag would
                # otherwise leave a steady-state offset under pure stiffness), frozen in contact
                e_p = self.imp_target - RB.fk_tcp(self.state()[2])[0][:3, 3]
                self.imp_I = np.clip(self.imp_I + 2000.0 * e_p * dt, -40.0, 40.0)
            # release on contact only once the dish is at its final height (a contact higher up
            # is a tine or a neighbouring dish: keep descending under the impedance force limit)
            if f > 0.5 * dish.total_mass * 9.81:
                st.setdefault("hi_t", self.t)
            else:
                st.pop("hi_t", None)
            if f > 0.5 * dish.total_mass * 9.81 and st["contact_t"] is None and (dz < 0.02 or self.t - st["hi_t"] > 1.0):
                st["contact_t"] = self.t

        def done():
            if st["contact_t"] is not None and self.t - st["contact_t"] > 0.15:
                return True
            return np.linalg.norm(target - self.imp_target) < 1e-4 and self.t - getattr(self, "_place_t0", self.t) > 0.0 and \
                np.linalg.norm(RB.fk_tcp(self.state()[2])[0][:3, 3] - target) < 0.004

        self._place_t0 = self.t
        self.advance(done, 8.0, on_step)
        _, _, q_r, _ = self.state()
        tcp_rel = RB.to_world(pose, RB.fk_tcp(q_r)[0][:3, 3])
        dpos_rel, _ = self.W.dish_pose(dish.idx)
        T_r = RB.arm_T(pose) @ RB.fk_tcp(q_r)[0]
        off_true = T_r[:3, :3].T @ (np.asarray(dpos_rel) - T_r[:3, 3])
        self._place_dbg = (np.linalg.norm(tcp_rel[:2] - l1_world[:2]), np.asarray(dpos_rel) - np.asarray(slot_xyz),
                           st["contact_t"] is not None)
        if self.cfg.verbose:
            print("   place dbg: off_meas", np.round(getattr(self, "held_off_meas", np.zeros(3)), 3), "nominal",
                  np.round(RB.held_offset(self.held), 3), "true now", np.round(off_true, 3),
                  "tcp", np.round(tcp_rel, 3), "target", np.round(l1_world, 3), "pose", np.round(pose, 3),
                  "base now", np.round(self.state()[0], 3))
        self.W.release()
        self.held = None; self.held_dish = None; self.slosh = None; self.carrying_food = False
        self.sl.m_hat = 0.0
        self.imp_I = np.zeros(3); self.imp_bias = np.zeros(6)
        self.arm_mode = "joint"
        _, _, q, _ = self.state()
        self.q_d = q.copy(); self.qd_d = np.zeros(6); self.qdd_d = np.zeros(6)
        self.advance(lambda: False, 0.5, lambda: None)
        pos, quat = self.W.dish_pose(dish.idx)
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        err = float(np.linalg.norm(pos[:2] - slot_xyz[:2]))
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        self.M["place_err"].append(err)
        self.M["place_force"].append(st["fmax"])
        in_rack = abs(pos[2] - (slot_xyz[2] + dish.h / 2)) < 0.03 and err < 0.05
        self.log_event(f"placed dish {dish.idx} ({dish.kind}) err {err * 100:.1f} cm tilt {tilt:.1f} deg "
                       f"peak force {st['fmax']:.1f} N {'OK' if in_rack else 'NOT IN SLOT'}"
                       + ("" if in_rack else f" (TCP-target {self._place_dbg[0] * 100:.1f} cm, dish-slot at release "
                                             f"{np.round(self._place_dbg[1] * 100, 1)} cm, contact {self._place_dbg[2]})"))
        return in_rack

    # ================================================================ one dish, all stages
    def do_dish(self, d_idx, allow_defer=False):
        dish = self.lay.dishes[d_idx]
        self.cur_dish = d_idx
        self.world_tick()
        self.decision_common()
        k = self.choose_table_pose(d_idx)
        if k is None and allow_defer:
            self.log_event(f"dish {d_idx}: every reachable pose occupied by people, deferred")
            return "defer"
        waited = 0.0
        while k is None and waited < 60.0:
            self.advance(lambda: False, 1.0, lambda: None); waited += 1.0
            self.M["wait_time"] += 1.0
            k = self.choose_table_pose(d_idx)
        if k is None:
            self.log_event(f"dish {d_idx}: every reachable pose occupied, skipped")
            return False
        rpose = dishwasher_pose()
        slot = rack_slots()[self.plan.slots[d_idx]]
        tried = set()
        while True:
            kname = TP.POSES[k]
            tpose = table_poses()[kname]
            sel, info = self.select_ik(dish, tpose, slot)
            if sel is not None:
                break
            tried.add(k)
            k = self.choose_table_pose(d_idx, skip=tried)
            if k is None:
                self.log_event(f"dish {d_idx}: no IK solution from any free pose, skipped")
                return False
            self.log_event(f"dish {d_idx}: no IK chain from pose {kname}, trying {TP.POSES[k]}")
        self.M["ik_stats"].append(info)
        self.M["wrist_flips"] += info.get("flips", 0)
        self.log_event(f"dish {d_idx} ({dish.kind}, {dish.total_mass:.2f} kg) from pose {kname} -> slot {self.plan.slots[d_idx]}")
        bp, _, _, _ = self.state()
        if np.linalg.norm(bp[:2] - tpose[:2]) > 0.05:
            if not self.act_nav(tpose):
                k2 = self.choose_table_pose(d_idx)
                if k2 is None or k2 == k:
                    self.log_event("navigation to the table failed")
                    return False
                kname = TP.POSES[k2]; tpose = table_poses()[kname]
                sel, info = self.select_ik(dish, tpose, slot)
                if sel is None or not self.act_nav(tpose):
                    self.log_event("navigation to the table failed")
                    return False
        bp, _, _, _ = self.state()
        pose_now = bp.copy()
        # free arm to pre-grasp (other dishes are obstacles)
        if not self.arm_to_waypoint(sel, "G0", "free", kname, pose_now, exclude=(d_idx,), nominal=tpose):
            self.log_event("arm path to pre-grasp failed")
            return False
        # PBVS approach to the rim and grasp
        self.W.restore_dish_collision(d_idx)
        import pybullet as p
        for j in range(-1, p.getNumJoints(self.W.robot, physicsClientId=self.W.cid)):
            p.setCollisionFilterPair(self.W.robot, self.W.dish_ids[d_idx], j, -1, 0, physicsClientId=self.W.cid)
        dpos, _ = self.W.dish_pose(d_idx)
        yaw = sel["G0"].yaw            # the rim point that matches the tool yaw actually reached at G0
        g_world = np.r_[dpos[:2] + dish.r * np.array([np.cos(yaw), np.sin(yaw)]),
                        dpos[2] + dish.h / 2 - RB.grasp_depth(dish.h)]
        ok = self.act_cartesian(g_world, pose_now, speed=0.06, tol=0.003, measure_noise=0.002, name="approach")
        _, _, q, _ = self.state()
        tcp_w = RB.to_world(pose_now, RB.fk_tcp(q)[0][:3, 3])
        if np.linalg.norm(tcp_w - g_world) > 0.015:
            self.M["grasp_fail"] += 1
            self.log_event(f"grasp failed (TCP error {np.linalg.norm(tcp_w - g_world) * 100:.1f} cm)")
            return False
        # two-contact rim grasp: antipodal contacts across the rim wall, friction cone mu = 0.5
        self.W.grasp(d_idx)
        self.done_set.add(d_idx)            # off the table from now on (no longer an obstacle there)
        # where the dish sits in the gripper: measured once after the grasp (3 mm noise), so the
        # placement target accounts for an off-centre grasp
        _, _, q_g, _ = self.state()
        T_g = RB.arm_T(pose_now) @ RB.fk_tcp(q_g)[0]
        dpos_g, _ = self.W.dish_pose(d_idx)
        self.held_off_meas = T_g[:3, :3].T @ (np.asarray(dpos_g) - T_g[:3, 3]) + 0.003 * self.rng.standard_normal(3)
        self.held = IK.held_spec(dish); self.held_dish = dish
        if np.linalg.norm(self.held_off_meas) < 0.25:
            self.held["off"] = self.held_off_meas
        self.slosh = Slosh(dish.liquid) if (self.cfg.slosh and dish.liquid > 0) else None
        self._spilled = False
        self.carrying_food = True
        self.sl.m_hat = 0.0
        if hasattr(self, "_vtcp_prev"):
            del self._vtcp_prev
        lift = g_world + np.array([0, 0, 0.12])
        self.act_cartesian(lift, pose_now, speed=0.08, tol=0.005, name="lift")
        # carrying arm to the carry (tucked) pose, dish level
        if not self.arm_to_waypoint(sel, "C", "carry", kname, pose_now, held=self.held, exclude=(d_idx,)):
            # lift the dish another 12 cm (more room above the table) and plan once more
            self.log_event("carry path failed: lifting higher and replanning")
            self.act_cartesian(lift + np.array([0, 0, 0.12]), pose_now, speed=0.08, tol=0.005, name="lift")
            if not self.arm_to_waypoint(sel, "C", "carry", kname, pose_now, held=self.held, exclude=(d_idx,)):
                # no level path from this grasp to the carry pose (typically the grasp is on the
                # other elbow branch): set the dish back down where it was, and try it again later
                # from another side of the table
                self.log_event("carrying-arm path to carry pose failed: setting the dish back down")
                self.act_cartesian(g_world + np.array([0, 0, 0.005]), pose_now, speed=0.05, tol=0.003, name="putback")
                self.W.release()
                self.held = None; self.held_dish = None; self.slosh = None; self.carrying_food = False
                self.sl.m_hat = 0.0
                self.act_cartesian(g_world + np.array([0, 0, 0.08]), pose_now, speed=0.08, tol=0.01, name="putback")
                self.done_set.discard(d_idx)
                self.bad_pose.setdefault(d_idx, set()).add(k)
                return False
        # drive to the dishwasher holding the dish; a blocked route is retried (the robot never
        # puts a dish down in the middle of the room unless it has to give up)
        nav_ok = False
        for attempt in range(3):
            if self.act_nav(rpose, carrying=True):
                nav_ok = True
                break
            self.log_event(f"navigation to the dishwasher blocked, retry {attempt + 1}")
        if not nav_ok:
            self.log_event("navigation to the dishwasher failed")
            return False
        bp, _, _, _ = self.state()
        pose_now = bp.copy()
        if not self.arm_to_waypoint(sel, "L0", "carry", "D", pose_now, held=self.held, nominal=rpose):
            self.log_event("carrying-arm path to pre-place failed")
            return False
        # place target from the slot itself (world frame) and the dish's actual offset in the
        # gripper, so a base parked a few cm off the nominal pose does not shift the dish
        _, _, q_now, _ = self.state()
        T_arm = RB.arm_T(pose_now)
        R0 = RB.fk_tcp(q_now)[0][:3, :3]
        x = R0[:, 0].copy(); x[2] = 0.0; x /= np.linalg.norm(x) + 1e-9
        zd = np.array([0.0, 0.0, -1.0])
        R_tcp_w = T_arm[:3, :3] @ np.stack([x, np.cross(zd, x), zd], 1)     # tool straight down
        dish_c = np.r_[slot[:2], slot[2] + dish.h / 2 + 0.004]
        l1 = dish_c - R_tcp_w @ RB.held_offset(self.held)
        # align above the slot with the (accurate) joint-space controller, then descend under
        # Cartesian impedance
        tcp_now = RB.to_world(pose_now, RB.fk_tcp(q_now)[0][:3, 3])
        self.act_cartesian(np.r_[l1[:2], max(tcp_now[2], l1[2] + 0.04)], pose_now, speed=0.05, tol=0.002,
                           timeout=6.0, name="align", tol_act=0.004)       # lateral first, at the pre-place height
        self.act_cartesian(l1 + np.array([0, 0, 0.012]), pose_now, speed=0.04, tol=0.002, timeout=8.0, name="align",
                           tol_act=0.004)
        ok = self.act_place(dish, pose_now, slot, l1)
        self.done_set.add(d_idx)
        # retreat and tuck
        _, _, q, _ = self.state()
        up = RB.to_world(pose_now, RB.fk_tcp(q)[0][:3, 3]) + np.array([0, 0, 0.10])
        self.act_cartesian(up, pose_now, speed=0.08, tol=0.006, name="retreat")
        self.act_arm_path(RB.Q_TUCK, "free", "D", pose_now)
        if ok:
            self.M["dishes_done"] += 1
        return ok

    def recover_arm(self):
        """After a failed dish: lift the tool 6 cm, then plan back to the tuck pose."""
        bp, _, q, _ = self.state()
        if np.linalg.norm(U.wrap(q - RB.Q_TUCK)) < 0.05:
            return
        self.q_d = q.copy()
        up = RB.to_world(bp, RB.fk_tcp(q)[0][:3, 3]) + np.array([0, 0, 0.06])
        self.act_cartesian(up, bp, speed=0.08, tol=0.01, timeout=3.0, name="recover")
        ctx = "D" if np.linalg.norm(bp[:2] - dishwasher_pose()[:2]) < 0.3 else "E"
        if not self.act_arm_path(RB.Q_TUCK, "free", ctx, bp):
            self.log_event("arm recovery to tuck failed")

    # ================================================================ main
    def execute(self):
        t_wall = time.time()
        self.prepare()
        results = []
        queue = list(self.plan.order[:self.cfg.max_dishes])
        deferred, retried = {}, {}
        while queue:
            d = queue.pop(0)
            if self.t >= self.cfg.max_time:
                break
            bp_start = self.state()[0][:2].copy()
            try:
                ok = self.do_dish(d, allow_defer=deferred.get(d, 0) < 2)
                if ok == "defer":
                    deferred[d] = deferred.get(d, 0) + 1
                    queue.append(d)
                    if len(queue) == 1:
                        self.advance(lambda: False, 5.0, lambda: None)
                        self.M["wait_time"] += 5.0
                    continue
            except Exception as e:      # keep the batch going; record the failure
                import traceback
                self.log_event(f"EXCEPTION {type(e).__name__}: {e}")
                if self.cfg.verbose:
                    traceback.print_exc()
                ok = False
            moved = float(np.linalg.norm(self.state()[0][:2] - bp_start))
            last = self.events[-1][1] if self.events else ""
            if not ok and d not in self.done_set and moved < 0.3 and "navigation" in last and self.M["wait_time"] < 150.0 \
                    and self.t < self.cfg.max_time - 30:
                # the robot could not even leave where it stands (someone blocks the way out):
                # wait for them to move instead of giving up on the dish
                self.log_event(f"dish {d}: blocked where the robot stands, waiting 10 s")
                self.advance(lambda: False, 10.0, lambda: None)
                self.M["wait_time"] += 10.0
                queue.insert(0, d)
                continue
            if not ok and d not in self.done_set and retried.get(d, 0) < 1 and self.t < self.cfg.max_time - 30:
                # failed before the grasp (blocked route, no path at that moment): the dish is still
                # on the table, so try it once more after the others
                retried[d] = retried.get(d, 0) + 1
                self.log_event(f"dish {d}: will retry later")
                self.recover_arm()
                queue.append(d)
                continue
            results.append(ok)
            if not ok and self.held is not None:
                self.W.release(); self.held = None; self.held_dish = None; self.slosh = None
                self.carrying_food = False
                self.arm_mode = "joint"
            if not ok:
                self.recover_arm()
        out = self.summary(results, time.time() - t_wall)
        return out

    def summary(self, results, wall):
        M = self.M
        n = self.lay.n_dishes
        S = dict(config=self.cfg.name, seed=self.cfg.seed, layout=self.lay.seed, step_hz=self.cfg.step_hz,
                 n_dishes=n, dishes_done=M["dishes_done"], success=bool(M["dishes_done"] == n),
                 cycle_time=self.t, wall_time=wall,
                 collisions_agent=M["collisions_agent"], collisions_robot_moving=M.get("collisions_robot_moving", 0),
                 collisions_static=M["collisions_static"],
                 min_sep={k: float(v) for k, v in M["min_sep"].items()},
                 intrusion_time={k: float(v) for k, v in M["intrusion_time"].items()},
                 stops=M["stops"], stop_time=M["stop_time"], wait_time=M["wait_time"],
                 replans=M["replans"], plan_calls=M["plan_calls"], plan_time=M["plan_time"],
                 fallbacks=M["fallbacks"], plan_fail=M["plan_fail"],
                 tilt_max=M["tilt_max"], slosh_max=M["slosh_max"], spills=M["spills"],
                 place_err_mean=float(np.mean(M["place_err"])) if M["place_err"] else None,
                 place_err_max=float(np.max(M["place_err"])) if M["place_err"] else None,
                 place_force_max=float(np.max(M["place_force"])) if M["place_force"] else None,
                 tcp_err_acc_rms=float(np.sqrt(np.mean(np.square(M["tcp_err_acc"])))) if M["tcp_err_acc"] else None,
                 tcp_err_acc_max=float(np.max(M["tcp_err_acc"])) if M["tcp_err_acc"] else None,
                 tcp_err_rms=float(np.sqrt(np.mean(np.square(M["tcp_err_all"])))) if M["tcp_err_all"] else None,
                 base_travel=M["base_travel"], arm_travel=M["arm_travel"], wrist_flips=int(M["wrist_flips"]),
                 gp_evals=M["gp_evals"], grasp_fail=M["grasp_fail"], taskplan=M.get("taskplan"),
                 ik_stats=M["ik_stats"], events=self.events)
        return S

    def close(self):
        self.W.close()
