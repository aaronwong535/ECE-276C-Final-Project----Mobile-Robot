"""Sample valid states of the fixed scene, train the three score networks (base, free arm,
carrying arm) by denoising score matching, and build the beacon roadmaps.

No demonstration paths are used. Output: data/score_models.npz (NumPy weights + roadmaps).
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qhome import planning as PL
from qhome.collision import ArmChecker, BaseChecker, fixed_floor_world, tool_tilt
from qhome.geometry import World
from qhome.learned import CONTEXTS, NPScore, Roadmap, feat_arm, feat_base, train_score
from qhome.scene import dishwasher_pose, fixed_world, table_poses

HELD_ENVELOPE = dict(r=0.085, h=0.085)       # conservative held-dish envelope for training


def context_pose(c):
    return dishwasher_pose() if c == "D" else table_poses()[c]


def sample_base(n, rng):
    chk = BaseChecker(fixed_floor_world())
    sp = PL.BaseSpace(chk)
    out = []
    while sum(len(o) for o in out) < n:
        X = sp.sample(rng, 20000)
        out.append(X[sp.valid(X)])
    return np.concatenate(out)[:n], sp


def sample_arm(c, n, rng, carry=False):
    B, C = fixed_world()
    chk = ArmChecker(World(B, C), context_pose(c))
    sp = PL.ArmSpace(chk, held=HELD_ENVELOPE if carry else None, level=carry)
    sp.lo = np.array([-np.pi, -np.pi, -0.95 * np.pi, -np.pi, -np.pi, -np.pi])
    sp.hi = -sp.lo
    out, tot = [], 0
    while tot < n:
        X = rng.uniform(sp.lo, sp.hi, (4000, 6))
        if carry:
            X = sp.project(X, iters=12)
            X = (X + np.pi) % (2 * np.pi) - np.pi
            X[:, 2] = np.clip(X[:, 2], -0.95 * np.pi, 0.95 * np.pi)
        ok = sp.valid(X)
        out.append(X[ok]); tot += ok.sum()
    return np.concatenate(out)[:n], sp


def main(n_base=150000, n_arm=36000, n_carry=24000, epochs=30, seed=0):
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    res = {}
    # ---------------- base
    Xb, spb = sample_base(n_base, rng)
    print(f"base samples {len(Xb)} ({time.time() - t0:.0f}s)", flush=True)
    log = []
    Wb = train_score(feat_base(Xb), Xb, lambda x, c: feat_base(x), 3, [0.03, 0.06, 0.12, 0.24],
                     [1.0, 1.0, 3.0], epochs=epochs, seed=seed, log=log)
    print(f"base trained, loss {log[0]:.3f} -> {log[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    nodes = Xb[rng.choice(len(Xb), 600, replace=False)]
    rmb = Roadmap.build(spb, nodes, k=10)
    res["base"] = dict(W=Wb, sigma=0.03, scale=[1.0, 1.0, 3.0], roadmap=(rmb.nodes, rmb.adj))
    print(f"base roadmap ({time.time() - t0:.0f}s)", flush=True)
    # ---------------- arm: free and carrying, 5 contexts each
    for carry in (False, True):
        key = "carry" if carry else "free"
        Xs, Cs, rms = [], [], {}
        for ci, c in enumerate(CONTEXTS):
            X, sp = sample_arm(c, n_carry if carry else n_arm, rng, carry)
            oh = np.zeros((len(X), len(CONTEXTS))); oh[:, ci] = 1
            Xs.append(X); Cs.append(oh)
            nodes = X[rng.choice(len(X), 400, replace=False)]
            rm = Roadmap.build(sp, nodes, k=8)
            rms[c] = (rm.nodes, rm.adj)
            print(f"{key} {c}: {len(X)} samples, roadmap edges {sum(len(v) for v in rm.adj.values()) // 2} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        X = np.concatenate(Xs); Cc = np.concatenate(Cs)
        log = []
        W = train_score(feat_arm(X, Cc), X, lambda x, c: feat_arm(x, c), 6, [0.05, 0.1, 0.2, 0.4],
                        np.ones(6), ctx=Cc, epochs=epochs, seed=seed, log=log)
        print(f"{key} trained, loss {log[0]:.3f} -> {log[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        res[key] = dict(W=W, sigma=0.05, scale=np.ones(6), roadmaps=rms)
    out = ROOT / "data" / "score_models.pkl"
    with open(out, "wb") as f:
        pickle.dump(res, f)
    print("saved", out, f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
