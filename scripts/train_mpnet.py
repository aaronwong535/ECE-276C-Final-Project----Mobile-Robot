"""MPNet baseline: generate demonstration paths with a classical planner (RRT-Connect +
shortcut) on training layouts (seeds 100-159), then train the three MPNet models
(base, free arm, carrying arm). Output: data/mpnet.pt, results/mpnet_train.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qhome import planning as PL
from qhome import robot as RB
from qhome.collision import ArmChecker, BaseChecker
from qhome.learned import CONTEXTS
from qhome.mpnet import MPNetModel, env_arm, env_base
from qhome.scene import DOCK_POSE, dish_prims, dishwasher_pose, make_layout, table_poses

STEP = 0.3


def ctx_pose(c):
    return dishwasher_pose() if c == "D" else table_poses()[c]


def tuples_from_path(space, P, env, wrap_yaw=False):
    P = PL.densify(space, P, STEP)
    out = []
    for direction in (P, P[::-1]):
        g = direction[-1]
        for a, b in zip(direction[:-1], direction[1:]):
            out.append((a, g, b, env))
    return out


def gen_base(seeds, per_layout, rng):
    data, n_ok, t0 = [], 0, time.time()
    for s in seeds:
        lay = make_layout(s)
        sp = PL.BaseSpace(BaseChecker(lay.world_floor))
        env = env_base(lay)
        task = [DOCK_POSE, dishwasher_pose()] + list(table_poses().values())
        for q in range(per_layout):
            if q < per_layout * 0.4:
                a, b = [task[i] for i in rng.choice(len(task), 2, replace=False)]
            else:
                while True:
                    X = sp.sample(rng, 64)
                    X = X[sp.valid(X)]
                    if len(X) >= 2 and sp.dist(X[0], X[1][None])[0] > 1.5:
                        a, b = X[0], X[1]
                        break
            P, _ = PL.rrt_connect(sp, a, b, rng, time_limit=2.0)
            if P is not None:
                data += tuples_from_path(sp, P, env)
                n_ok += 1
    print(f"base demos: {n_ok} paths, {len(data)} tuples ({time.time() - t0:.0f}s)", flush=True)
    return data, n_ok


def gen_arm(seeds, per_ctx, rng, carry):
    data, n_ok, t0 = [], 0, time.time()
    for s in seeds:
        lay = make_layout(s)
        for c in CONTEXTS:
            pose = ctx_pose(c)
            dishes = [] if c == "D" else lay.dishes
            chk = ArmChecker(lay.world, pose, extra=dish_prims(dishes))
            held = None
            if carry:
                d = lay.dishes[rng.integers(len(lay.dishes))]
                held = dict(r=d.r, h=d.h)
            sp = PL.ArmSpace(chk, held=held, level=carry)
            sp.lo = np.array([-np.pi, -np.pi, -0.95 * np.pi, -np.pi, -np.pi, -np.pi]); sp.hi = -sp.lo
            env = env_arm(lay, c, pose, dishes, held)
            for q in range(per_ctx):
                X = sp.sample(rng, 300)
                X = X[sp.valid(X)]
                if len(X) < 2:
                    continue
                a = RB.Q_TUCK.copy() if (not carry and q % 3 == 0 and sp.valid(RB.Q_TUCK)[0]) else X[0]
                b = X[1]
                P, _ = PL.rrt_connect(sp, a, b, rng, time_limit=2.0)
                if P is not None:
                    data += tuples_from_path(sp, P, env)
                    n_ok += 1
        print(f"  layout {s}: {n_ok} paths ({time.time() - t0:.0f}s)", flush=True)
    print(f"{'carry' if carry else 'free'} demos: {n_ok} paths, {len(data)} tuples ({time.time() - t0:.0f}s)", flush=True)
    return data, n_ok


def fit(kind, data, d_x, epochs):
    Xt = np.array([d[0] for d in data]); Xg = np.array([d[1] for d in data])
    Xn = np.array([d[2] for d in data]); E = np.array([d[3] for d in data])
    m = MPNetModel(kind, E.shape[1], d_x)
    log = []
    m.train(Xt, Xg, Xn, E, epochs=epochs, log=log)
    return m, log


def cached(name, fn):
    path = ROOT / "data" / f"demos_{name}.pkl"
    import pickle
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def main():
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    t0 = time.time()
    out, summary = {}, {}
    for key in ("base", "free", "carry"):
        mpath = ROOT / "data" / f"mpnet_{key}.pt"
        if mpath.exists():
            out[key] = torch.load(mpath, weights_only=False)
            continue
        if key == "base":
            dd, nn_ = cached("base", lambda: gen_base(range(100, 160), 30, rng))
            m, log = fit("base", dd, 3, 60)
        else:
            carry = key == "carry"
            dd, nn_ = cached(key, lambda: gen_arm(range(100, 140) if not carry else range(100, 125),
                                                  7 if not carry else 6, rng, carry))
            m, log = fit("arm", dd, 6, 60)
        out[key] = m.state_dict(); summary[key] = dict(paths=nn_, tuples=len(dd), loss=[log[0], log[-1]])
        torch.save(out[key], mpath)
        print(key, "trained", log[0], log[-1], f"{time.time() - t0:.0f}s", flush=True)
    torch.save(out, ROOT / "data" / "mpnet.pt")
    summary["env_dims"] = {k: None for k in out}
    with open(ROOT / "results" / "mpnet_train.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
