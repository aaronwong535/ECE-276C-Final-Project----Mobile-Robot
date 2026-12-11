"""MPNet baseline (Qureshi, Miao, Simeonov & Yip, T-RO 2021), Lecture 12.

* Encoder: obstacle description of the layout -> latent z (structured features here: chair
  poses and floor clutter for the base; nearby dishes, chairs and the parking context for
  the arm) instead of a point cloud.
* Planner network: (x_t, x_goal, z) -> x_{t+1}, dropout kept on at inference for
  stochastic samples.
* Planning: bidirectional neural planning, lazy states contraction, neural replanning of
  invalid segments, then hybrid fallback to RRT-Connect (the classical planner keeps
  completeness).
* Trained on demonstration paths from a classical planner (RRT-Connect + shortcut).
  It sees a static snapshot of the scene; moving obstacles are only seen by the
  collision checker during replanning.
"""
from __future__ import annotations

import time

import numpy as np

from . import planning as PL
from . import robot as RB
from .learned import CONTEXTS, feat_base


# ------------------------------------------------------------------ environment encodings
def env_base(layout):
    v = []
    for (x, y, yaw) in layout.chairs:
        v += [x / 8, y / 6, np.cos(yaw), np.sin(yaw)]
    cl = list(layout.clutter) + [None] * (3 - len(layout.clutter))
    for c in cl[:3]:
        v += [0, 0, 0] if c is None else [c.c[0] / 8, c.c[1] / 6, 1.0]
    return np.array(v, float)


def env_arm(layout, context, base_pose, dishes_on_table, held=None):
    T = RB.arm_T(base_pose)
    oh = np.zeros(len(CONTEXTS)); oh[CONTEXTS.index(context)] = 1
    feats = []
    for d in dishes_on_table:
        p = (np.r_[d.xy, 0.75 + d.h] - T[:3, 3]) @ T[:3, :3]
        feats.append((np.linalg.norm(p[:2]), [p[0], p[1], p[2], d.r * 5, 1.0]))
    feats.sort(key=lambda t: t[0])
    v = list(oh)
    for k in range(6):
        v += feats[k][1] if k < len(feats) else [0, 0, 0, 0, 0]
    for (x, y, yaw) in layout.chairs:
        p = (np.r_[x, y, 0.45] - T[:3, 3]) @ T[:3, :3]
        v += [p[0] / 2, p[1] / 2]
    v += [0, 0] if held is None else [held["r"] * 5, held["h"] * 5]
    return np.array(v, float)


def feat_q(Q):
    Q = np.atleast_2d(Q)
    return np.concatenate([Q / np.pi, np.sin(Q), np.cos(Q)], 1)


# ------------------------------------------------------------------ network
class MPNetModel:
    def __init__(self, kind, d_env, d_x, hidden=256, z=32, p_drop=0.1, seed=0):
        import torch
        torch.manual_seed(seed)
        self.kind, self.d_x = kind, d_x
        nn = torch.nn
        self.enc = nn.Sequential(nn.Linear(d_env, 64), nn.PReLU(), nn.Linear(64, z))
        d_f = 4 if kind == "base" else 18
        self.net = nn.Sequential(nn.Linear(2 * d_f + z, hidden), nn.PReLU(), nn.Dropout(p_drop),
                                 nn.Linear(hidden, hidden), nn.PReLU(), nn.Dropout(p_drop),
                                 nn.Linear(hidden, 128), nn.PReLU(), nn.Dropout(p_drop),
                                 nn.Linear(128, d_x))
        self.step_scale = 0.35

    def feats(self, X):
        return feat_base(X) if self.kind == "base" else feat_q(X)

    def parameters(self):
        return list(self.enc.parameters()) + list(self.net.parameters())

    def forward_t(self, xt, xg, env):
        import torch
        z = self.enc(env)
        return self.net(torch.cat([xt, xg, z], 1))

    def train(self, X_t, X_g, X_n, ENV, epochs=60, lr=1e-3, batch=256, seed=0, log=None):
        import torch
        rng = np.random.default_rng(seed)
        ft, fg = self.feats(X_t), self.feats(X_g)
        D = (X_n - X_t)
        if self.kind == "base":
            D[:, 2] = (D[:, 2] + np.pi) % (2 * np.pi) - np.pi
        D = D / self.step_scale
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        ft, fg, D, ENV = T(ft), T(fg), T(D), T(ENV)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        self.enc.train(); self.net.train()
        for ep in range(epochs):
            perm = torch.tensor(rng.permutation(len(D)))
            tot = 0.0
            for k in range(0, len(D), batch):
                idx = perm[k:k + batch]
                out = self.forward_t(ft[idx], fg[idx], ENV[idx])
                loss = torch.mean((out - D[idx]) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.detach()) * len(idx)
            sched.step()
            if log is not None:
                log.append(tot / len(D))
        self.enc.eval(); self.net.train()       # dropout stays active for sampling (MPNet)

    def predict(self, xt, xg, env):
        import torch
        with torch.no_grad():
            T = lambda a: torch.tensor(np.atleast_2d(a), dtype=torch.float32)
            d = self.forward_t(T(self.feats(xt)), T(self.feats(xg)), T(env)).numpy()[0]
        return xt + self.step_scale * d

    def state_dict(self):
        return dict(enc=self.enc.state_dict(), net=self.net.state_dict(), kind=self.kind, d_x=self.d_x)

    def load(self, sd):
        self.enc.load_state_dict(sd["enc"]); self.net.load_state_dict(sd["net"])
        self.enc.eval(); self.net.train()


# ------------------------------------------------------------------ planning
def _contract(space, P):
    """Lazy states contraction: drop states whose neighbours connect directly."""
    P = list(P)
    i = 0
    while i < len(P) - 2:
        j = len(P) - 1
        while j > i + 1 and not space.edge_valid(P[i], P[j]):
            j -= 1
        P = P[:i + 1] + P[j:]
        i += 1
    return np.array(P)


def _neural(model, space, a, b, env, max_steps=60):
    pa, pb = [a], [b]
    for it in range(max_steps):
        x = model.predict(pa[-1], pb[-1], env)
        x = space.normalize(x)
        if getattr(space, "level", False):
            x = space.project(x)[0]
        x = np.clip(x, space.lo, space.hi)
        pa.append(x)
        if space.edge_valid(pa[-1], pb[-1]):
            P = pa + pb[::-1]
            return np.array(P)
        pa, pb = pb, pa
    return None


def mpnet_plan(model, space, start, goal, env, rng, replan_depth=2, fallback=True, fallback_time=3.0):
    t0 = time.time()
    info = dict(fallback=False, neural_ok=False)
    if not (space.valid(start)[0] and space.valid(goal)[0]):
        info.update(time=time.time() - t0, reason="endpoint invalid")
        return None, info
    P = _neural(model, space, start, goal, env)
    if P is None:
        P = np.array([start, goal])
    P = _contract(space, P) if PL.first_invalid_edge(space, P) < 0 else P
    for _ in range(replan_depth):
        bad = PL.first_invalid_edge(space, P)
        if bad < 0:
            info.update(time=time.time() - t0, neural_ok=True)
            return P, info
        # neural replanning between the valid neighbours of the invalid edge
        a, b = bad, bad + 1
        while a > 0 and not space.valid(P[a])[0]:
            a -= 1
        while b < len(P) - 1 and not space.valid(P[b])[0]:
            b += 1
        sub = _neural(model, space, P[a], P[b], env)
        if sub is None:
            break
        P = np.concatenate([P[:a], sub, P[b + 1:]])
    if PL.first_invalid_edge(space, P) < 0:
        info.update(time=time.time() - t0, neural_ok=True)
        return P, info
    if not fallback:
        info.update(time=time.time() - t0, reason="invalid")
        return None, info
    info["fallback"] = True
    from .learned import _repair
    valid = space.valid(P)
    P2 = _repair(space, P, rng, time_limit=fallback_time) if valid[0] and valid[-1] else None
    if P2 is None:
        P2, _ = PL.rrt_connect(space, start, goal, rng, time_limit=fallback_time)
    info.update(time=time.time() - t0)
    return P2, info
