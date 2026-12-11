"""E4 + step-rate study for the carry controller.

The robot holds one dish (random type, mass, leftover liquid) in the tucked carry pose and
drives a fixed route of base moves (dishwasher <-> table poses, with docking), so the arm
feels the base acceleration. Controllers:
  sl      Slotine-Li adaptive payload control (baseline, model has no base coupling)
  qk      sl + quantum-kernel GP residual (ZZ feature map, 8 qubits = 8 features)
  rbf     sl + ARD-RBF GP residual (same data and support set)
  model   sl + base acceleration fed through the rigid-body model (classical reference
          that uses the measured base acceleration directly)
  qk_nogate / qk_noacc  ablations: no variance gating / GP without base-acceleration inputs
Step rate f_step in {100, 50, 25} Hz: base command, arm reference and the GP feed-forward
are updated once per step; the torque loop stays at 500 Hz.

  python scripts/run_carry.py collect     # training data (SL only, layouts 300-305)
  python scripts/run_carry.py fit         # fit QK and RBF GPs (+ ablation models)
  python scripts/run_carry.py test        # held-out runs, all controllers and rates
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qhome import iksel as IK
from qhome import robot as RB
from qhome.control import ResidualGP
from qhome.executive import Run, RunConfig
from qhome.scene import DISH_TYPES, Dish, dishwasher_pose, make_layout, table_poses

ROUTE = ["E", "D", "W", "D", "N", "D"]
TEST_ROUTE = ["E_pre", "D", "N_pre", "D", "W_pre", "D"]


def setup(seed, residual, step_hz, gp=None, log=False, gating=True, gp_input="ref"):
    lay = make_layout(seed)
    rng = np.random.default_rng(seed)
    kind = ["bowl", "deepbowl", "cup", "plate"][seed % 4]
    lo, hi = DISH_TYPES[kind]["mass"]
    liquid = float(rng.uniform(0.1, 0.3)) if kind != "plate" else 0.0
    d = Dish(99, kind, np.array([0.0, 0.0]), float(rng.uniform(lo, hi)), liquid, np.zeros(2))
    lay.dishes = [d]
    cfg = RunConfig(name=residual, taskplan="greedy", iksel="nearest", planner="rrtc", residual=residual,
                    step_hz=step_hz, agents=(), seed=seed, gp=gp, log_residuals=log, gating=gating, gp_input=gp_input,
                    base_speed=0.6 + 0.15 * (seed % 2))
    r = Run(lay, cfg)
    r.done_set = set()
    # put the dish in the gripper at the carry pose
    D = dishwasher_pose()
    held = IK.held_spec(d)
    q = RB.Q_TUCK.copy()
    r.W.set_state(D, q)
    import pybullet as p
    T = RB.fk_tcp(q)[0]
    c_arm = T[:3, :3] @ RB.held_offset(held) + T[:3, 3]
    c_w = RB.to_world(D, c_arm)
    p.resetBasePositionAndOrientation(r.W.dish_ids[99], c_w.tolist(), p.getQuaternionFromEuler([0, 0, D[2]]),
                                      physicsClientId=r.W.cid)
    if d.liquid > 0:
        p.changeDynamics(r.W.dish_ids[99], -1, mass=d.mass, physicsClientId=r.W.cid)
    r.W.grasp(99)
    from qhome.control import Slosh
    r.held, r.held_dish = held, d
    r.slosh = Slosh(d.liquid) if d.liquid > 0 else None
    r._spilled = False
    r.q_d = q.copy()
    r.carrying_food = False
    r.advance(lambda: False, 1.0, lambda: None)      # settle, let the payload estimate converge
    return r


def drive_route(r, route=ROUTE):
    t0 = time.time()
    for k in route:
        if k == "D":
            goal = dishwasher_pose()
        elif k.endswith("_pre"):            # stop behind the table pose: the tucked dish never meets the table edge
            goal = r.docking_pre(table_poses()[k[0]])
        else:
            goal = table_poses()[k]
        r.act_nav(goal, carrying=True)
        r.advance(lambda: False, 0.5, lambda: None)
    M = r.M
    out = dict(seed=r.cfg.seed, controller=r.cfg.name, step_hz=r.cfg.step_hz,
               tcp_acc_rms=float(np.sqrt(np.mean(np.square(M["tcp_err_acc"])))) if M["tcp_err_acc"] else None,
               tcp_acc_max=float(np.max(M["tcp_err_acc"])) if M["tcp_err_acc"] else None,
               tcp_all_rms=float(np.sqrt(np.mean(np.square(M["tcp_err_all"])))),
               tilt_max=M["tilt_max"], slosh_max=M["slosh_max"], spills=M["spills"], m_hat=r.sl.m_hat,
               m_true=r.held_dish.total_mass, gp_evals=M["gp_evals"], sim_time=r.t, wall=time.time() - t0,
               n_acc=len(M["tcp_err_acc"]))
    return out


def collect(seeds=range(300, 306), step_hz=50):
    X, Y, A = [], [], []
    for s in seeds:
        r = setup(s, "none", step_hz, log=True)
        out = drive_route(r)
        X += r.res_log["X"]; Y += r.res_log["Y"]; A += r.res_log["acc"]
        print("collect", s, out, flush=True)
        r.close()
    with open(ROOT / "data" / "residual_data.pkl", "wb") as f:
        pickle.dump(dict(X=np.array(X), Y=np.array(Y), acc=np.array(A)), f)


def fit(n_support=250):
    with open(ROOT / "data" / "residual_data.pkl", "rb") as f:
        D = pickle.load(f)
    X, Y = D["X"], D["Y"]
    print("data", X.shape, flush=True)
    out = {}
    for kind in ("qk", "rbf"):
        t0 = time.time()
        gp = ResidualGP(kind, n_support=n_support).fit(X, Y)
        out[kind] = gp
        print(kind, "fitted", f"{time.time() - t0:.0f}s", gp.summary(), flush=True)
    # ablation: no base-acceleration inputs (features 0-3 frozen at 0.5)
    Xn = X.copy(); Xn[:, :, :4] = 0.5
    t0 = time.time()
    out["qk_noacc"] = ResidualGP("qk", n_support=n_support).fit(Xn, Y)
    print("qk_noacc fitted", f"{time.time() - t0:.0f}s", flush=True)
    with open(ROOT / "data" / "residual_gps.pkl", "wb") as f:
        pickle.dump(out, f)


class NoAccGP:
    def __init__(self, gp):
        self.gp = gp

    def predict(self, X, return_var=False):
        X = X.copy(); X[:, :, :4] = 0.5
        return self.gp.predict(X, return_var)


def test(seeds=range(310, 313), rates=(100, 50, 25),
         controllers=("sl", "qk", "rbf", "model", "qk_fb", "qk_nogate", "qk_noacc")):
    with open(ROOT / "data" / "residual_gps.pkl", "rb") as f:
        G = pickle.load(f)
    fb = ROOT / "data" / "residual_gps_fb.pkl"          # earlier fit on measured-state inputs
    if fb.exists():
        with open(fb, "rb") as f:
            G["qk_fb"] = pickle.load(f)["qk"]
    path = ROOT / "results" / "carry_test.json"
    res = json.load(open(path)) if path.exists() else []
    have = {(r["controller"], r["step_hz"], r["seed"]) for r in res}
    for hz in rates:
        for s in seeds:
            for c in controllers:
                if hz != 50 and c in ("qk_nogate", "qk_noacc"):
                    continue
                if (c, hz, s) in have or (c == "qk_fb" and "qk_fb" not in G):
                    continue
                residual = {"sl": "none", "qk": "qk", "rbf": "rbf", "model": "model", "qk_fb": "qk",
                            "qk_nogate": "qk", "qk_noacc": "qk"}[c]
                gp = {"qk": G["qk"], "rbf": G["rbf"], "qk_nogate": G["qk"], "qk_noacc": NoAccGP(G["qk_noacc"]),
                      "qk_fb": G.get("qk_fb")}.get(c)
                r = setup(s, residual, hz, gp=gp, gating=(c != "qk_nogate"),
                          gp_input="meas" if c == "qk_fb" else "ref")
                r.cfg.name = c
                out = drive_route(r, TEST_ROUTE)
                r.close()
                res.append(out)
                print(json.dumps(out), flush=True)
                with open(path, "w") as f:
                    json.dump(res, f, indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    {"collect": collect, "fit": fit, "test": test}[cmd]()
