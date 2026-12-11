"""Optimized neural motion planner (stage 3): learned-manifold planning from valid states.

Follows Ariadne (Yong et al., NeurIPS 2026, arXiv:2610.08863) with my additions:

1. Learn valid states, not paths. A score network s(x, sigma) ~ grad log p_sigma(x) is
   trained by denoising score matching (Song et al. 2021) on states that are valid in the
   *fixed* scene (walls, counter, island, table, sofa ...; for the carrying arm also
   projected onto the level-dish manifold). No planner, no trajectories.
2. Beacons. A sparse roadmap over high-density states gives 0-3 beacon states that fix
   the route topology (left or right of the island).
3. Correction-Projection ODE between beacons, operator splitting:
     reference  x_ref(t) = (1 - t) x0 + t x1
     correction phi += P_N(x) sigma^2 s(x) / (2 t (1 - t))   (Tweedie step restricted to the
                normal space N(x) = eigenvectors of sym(ds/dx) with eigenvalue < thresh)
     state      x(t) = x_ref(t) + 2 t (1 - t) phi                 (endpoints are exact)
4. Moving / layout obstacles at run time (people, pets, vacuum, chairs, dishes, hand, cat,
   bottle): a fourth operator pushes any state with clearance d < d_safe out along the
   clearance gradient, x <- x + J_d^+ (d_safe - d) (the Lecture-12 projection), using the
   *predicted* obstacle positions.
5. Validate, then fall back: invalid segments are re-planned by RRT-Connect (hybrid
   replanning, as in MPNet), so completeness for the static scene is kept.

The network is trained in PyTorch and evaluated with a NumPy forward pass + analytic
Jacobian (about 0.1 ms per ODE step), so a query costs a few hundred small steps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import planning as PL

CONTEXTS = ["E", "N", "S", "W", "D"]


# ------------------------------------------------------------------ features
def feat_base(X):
    X = np.atleast_2d(X)
    return np.stack([X[:, 0] / 4.0 - 1.0, X[:, 1] / 3.0 - 1.0, np.cos(X[:, 2]), np.sin(X[:, 2])], 1)


def dfeat_base(x):
    J = np.zeros((4, 3))
    J[0, 0], J[1, 1] = 0.25, 1 / 3.0
    J[2, 2], J[3, 2] = -np.sin(x[2]), np.cos(x[2])
    return J


def feat_arm(Q, ctx_onehot):
    Q = np.atleast_2d(Q)
    ctx_onehot = np.asarray(ctx_onehot)
    C = ctx_onehot if ctx_onehot.ndim == 2 else np.broadcast_to(ctx_onehot, (len(Q), len(ctx_onehot)))
    return np.concatenate([np.sin(Q), np.cos(Q), C], 1)


def dfeat_arm(q, nctx):
    J = np.zeros((12 + nctx, 6))
    J[np.arange(6), np.arange(6)] = np.cos(q)
    J[6 + np.arange(6), np.arange(6)] = -np.sin(q)
    return J


# ------------------------------------------------------------------ NumPy MLP with Jacobian
class NPScore:
    """s(f(x), log sigma): MLP with SiLU, weights exported from PyTorch."""

    def __init__(self, weights, sigma_min, coord_scale):
        self.W = [w for w, _ in weights]
        self.b = [b for _, b in weights]
        self.sigma = sigma_min
        self.scale = np.asarray(coord_scale, float)       # per-coordinate noise scale (sigma * scale)

    def _forward(self, F, sigma=None):
        ls = np.full((F.shape[0], 1), np.log(self.sigma if sigma is None else sigma))
        h = np.concatenate([F, ls], 1)
        acts = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W.T + b
            if i < len(self.W) - 1:
                sg = 1 / (1 + np.exp(-a))
                acts.append((a, sg))
                h = a * sg
            else:
                h = a
        return h, acts

    def score(self, F):
        out, _ = self._forward(np.atleast_2d(F))
        return out

    def score_jac(self, f, dfdx, sigma=None):
        """score (d,) and d score / d x (d, d) at one point."""
        out, acts = self._forward(f[None], sigma)
        J = self.W[-1]
        for i in range(len(self.W) - 2, -1, -1):
            a, sg = acts[i]
            ds = sg[0] * (1 + a[0] * (1 - sg[0]))          # SiLU'
            J = (J * ds[None, :]) @ self.W[i]
        J = J[:, :-1]                                      # drop the log-sigma input
        return out[0], J @ dfdx


def train_score(X_feat, X_coord, feat_fn, dim, sigmas, coord_scale, ctx=None, hidden=192, layers=3,
                epochs=30, batch=1024, lr=2e-3, seed=0, log=None):
    """Denoising score matching over a set of noise levels. Returns NumPy weights."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nf = X_feat.shape[1] + 1
    mods = []
    d_in = nf
    for _ in range(layers):
        mods += [torch.nn.Linear(d_in, hidden), torch.nn.SiLU()]
        d_in = hidden
    mods.append(torch.nn.Linear(d_in, dim))
    net = torch.nn.Sequential(*mods)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    N = len(X_coord)
    sig = np.asarray(sigmas, float)
    cs = np.asarray(coord_scale, float)
    for ep in range(epochs):
        perm = rng.permutation(N)
        tot = 0.0
        for k in range(0, N, batch):
            idx = perm[k:k + batch]
            x = X_coord[idx]
            s = sig[rng.integers(len(sig), size=len(idx))]
            eps = rng.standard_normal(x.shape)
            xt = x + (s[:, None] * cs) * eps
            c = None if ctx is None else ctx[idx]
            f = feat_fn(xt, c)
            inp = torch.tensor(np.concatenate([f, np.log(s)[:, None]], 1), dtype=torch.float32)
            tgt = torch.tensor(-eps / (s[:, None] * cs), dtype=torch.float32)
            w = torch.tensor((s[:, None] * cs) ** 2, dtype=torch.float32)
            out = net(inp)
            loss = torch.mean(torch.sum(w * (out - tgt) ** 2, 1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        if log is not None:
            log.append(tot / N)
    Ws = []
    for m in net:
        if isinstance(m, torch.nn.Linear):
            Ws.append((m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float)))
    return Ws


# ------------------------------------------------------------------ roadmap for beacons
class Roadmap:
    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.adj = {i: [] for i in range(len(nodes))}
        for i, j, w in edges:
            self.adj[i].append((j, w)); self.adj[j].append((i, w))

    @classmethod
    def from_adj(cls, nodes, adj):
        rm = cls(nodes, [])
        rm.adj = {int(k): list(v) for k, v in adj.items()}
        return rm

    @classmethod
    def build(cls, space, nodes, k=8):
        edges = []
        for i, x in enumerate(nodes):
            d = space.dist(x, nodes)
            for j in np.argsort(d)[1:k + 1]:
                if j > i and space.edge_valid(x, nodes[j]):
                    edges.append((i, int(j), float(d[j])))
        return cls(nodes, edges)

    def query(self, space, start, goal, edge_ok, k=8):
        """A* over the roadmap with start/goal attached; `edge_ok(a, b)` lazily validates
        edges against layout / runtime obstacles. Returns the node path (array) or None."""
        import heapq
        N = len(self.nodes)
        S, G = N, N + 1
        pts = np.concatenate([self.nodes, start[None], goal[None]], 0)
        extra = {S: [], G: []}
        for src, idx in ((start, S), (goal, G)):
            d = space.dist(src, self.nodes)
            for j in np.argsort(d)[:k]:
                if edge_ok(src, self.nodes[j]):
                    extra[idx].append((int(j), float(d[j])))
        if not extra[S] or not extra[G]:
            return None
        goal_nb = {j: w for j, w in extra[G]}
        bad = set()
        for _ in range(12):
            h = lambda i: float(space.dist(pts[i], goal[None])[0])
            openq = [(h(S), 0.0, S)]
            came, g = {S: None}, {S: 0.0}
            found = False
            while openq:
                _, gc, u = heapq.heappop(openq)
                if u == G:
                    found = True
                    break
                if gc > g.get(u, np.inf) + 1e-9:
                    continue
                nbrs = extra[S] if u == S else list(self.adj[u])
                if u in goal_nb:
                    nbrs = nbrs + [(G, goal_nb[u])]
                for v, w in nbrs:
                    if (min(u, v), max(u, v)) in bad:
                        continue
                    nc = gc + w
                    if nc < g.get(v, np.inf):
                        g[v] = nc; came[v] = u
                        heapq.heappush(openq, (nc + (0 if v == G else h(v)), nc, v))
            if not found:
                return None
            path = [G]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            path = path[::-1]
            ok = True
            for a, b in zip(path[:-1], path[1:]):
                if a in (S, G) or b in (S, G):
                    continue
                if not edge_ok(pts[a], pts[b]):
                    bad.add((min(a, b), max(a, b)))
                    ok = False
            if ok:
                return pts[path]
        return None


def pick_beacons(P, space, spacing):
    """Beacons from a roadmap path: the nodes next to the start and the goal (their
    straight connections were validated against the layout) plus up to 2 interior nodes
    evenly spaced in arc length."""
    if len(P) <= 2:
        return []
    ends = [P[1]] if len(P) == 3 else [P[1], P[-2]]
    inner = _even_beacons(P[1:-1] if len(P) > 4 else P[:0], space, spacing) if len(P) > 4 else []
    out = [ends[0]] + [b for b in inner if not any(np.allclose(b, e) for e in ends)] + ends[1:]
    return out


def _even_beacons(P, space, spacing):
    if len(P) <= 2:
        return []
    seg = np.array([space.dist(a, b[None])[0] for a, b in zip(P[:-1], P[1:])])
    L = seg.sum()
    nb = int(np.clip(np.round(L / spacing) - 1, 0, 2))
    if nb == 0:
        return []
    cum = np.r_[0, np.cumsum(seg)]
    out = []
    for f in np.linspace(0, 1, nb + 2)[1:-1]:
        i = int(np.argmin(np.abs(cum[1:-1] - f * L))) + 1
        if not out or not np.allclose(out[-1], P[i]):
            out.append(P[i])
    return out


# ------------------------------------------------------------------ the planner
@dataclass
class CPConfig:
    arc_step: float = 0.05          # arc-length step (m or weighted rad)
    thresh: float = 0.25            # normal if eigenvalue < -thresh / sigma^2
    n_correct: int = 2
    d_safe: float = 0.06            # runtime-obstacle push-out distance
    phi_max: float = 1.2
    beacon_spacing: float = 1.6
    use_beacons: bool = True
    use_correction: bool = True
    use_obstacle_op: bool = True
    use_fallback: bool = True


class ManifoldPlanner:
    """One instance per state space (base / free arm / carrying arm)."""

    def __init__(self, score: NPScore, feat, dfeat, roadmap: Roadmap | None, cfg=CPConfig(), sigmas=None):
        self.score, self.feat, self.dfeat, self.rm, self.cfg = score, feat, dfeat, roadmap, cfg
        s0 = score.sigma
        self.sigmas = sigmas or [8 * s0, 4 * s0, 2 * s0, s0]

    # --------------------------------------------------------------
    def normal_correction(self, x):
        """Annealed Tweedie denoising restricted to the normal space, coarse to fine noise
        levels. In whitened coordinates u = D^-1 x (D = per-coordinate noise scale), the
        normals are the eigenvectors of D sym(J) D with eigenvalue < -thresh (about -1 in a
        boundary layer, 0 in open space). The coarse levels see the manifold from deeper
        inside an obstacle, the fine level makes the correction precise."""
        delta_tot = np.zeros_like(x)
        nN = 0
        x0 = x.copy()
        for sig in self.sigmas:
            s, J = self.score.score_jac(self.feat(x), self.dfeat(x), sigma=sig)
            Dg = sig * self.score.scale
            H = 0.5 * (J + J.T) * Dg[:, None] * Dg[None, :]
            lam, V = np.linalg.eigh(H)
            N = V[:, lam < -self.cfg.thresh]
            if N.shape[1] == 0:
                continue
            nN = max(nN, N.shape[1])
            d = Dg * (N @ (N.T @ (Dg * s)))
            x = x + d
        return x - x0, nN

    def obstacle_push(self, space, x, clearance_fn):
        d = clearance_fn(x[None])[0]
        if d >= self.cfg.d_safe:
            return np.zeros_like(x), d
        eps = 1e-3
        E = np.eye(len(x)) * eps
        X = np.concatenate([x[None] + E, x[None] - E], 0)
        dv = clearance_fn(X)
        g = (dv[:len(x)] - dv[len(x):]) / (2 * eps)
        gn = g @ g
        if gn < 1e-10:
            return np.zeros_like(x), d
        return g / gn * min(self.cfg.d_safe - d, 0.08), d

    def segment(self, space, x0, x1, clearance_fn=None):
        """CP-ODE from x0 to x1. Returns the list of states."""
        cfg = self.cfg
        D = space.diff(x0, x1[None])[0]
        L = float(space.dist(x0, x1[None])[0])
        n = max(2, int(np.ceil(L / cfg.arc_step)))
        phi = np.zeros_like(x0)
        out = [x0.copy()]
        for i in range(1, n + 1):
            t = i / n
            w = 2 * t * (1 - t)
            ref = x0 + t * D
            x = ref + w * phi
            if w > 1e-3:
                if cfg.use_correction:
                    for _ in range(cfg.n_correct):
                        dl, _ = self.normal_correction(x)
                        phi = phi + dl / max(w, 0.05)
                        x = ref + w * phi
                if cfg.use_obstacle_op and clearance_fn is not None:
                    for _ in range(3):
                        dl, d = self.obstacle_push(space, x, clearance_fn)
                        if not np.any(dl):
                            break
                        phi = phi + dl / max(w, 0.05)
                        x = ref + w * phi
                nphi = np.linalg.norm(phi)
                if nphi > cfg.phi_max:
                    phi *= cfg.phi_max / nphi
                x = ref + w * phi
            if getattr(space, "level", False):
                x = space.project(x)[0]
            out.append(space.normalize(x))
        out[-1] = x1.copy()
        return out

    def plan(self, space, start, goal, rng, clearance_fn=None, fallback_time=3.0):
        """Full query. Returns path (or None) and info (time, fallback use, beacons)."""
        t0 = time.time()
        cfg = self.cfg
        info = dict(fallback=False, n_beacons=0, learned_ok=False)
        if not (space.valid(start)[0] and space.valid(goal)[0]):
            info.update(time=time.time() - t0, reason="endpoint invalid")
            return None, info
        if space.edge_valid(start, goal):            # direct connection first (as every planner does)
            info.update(time=time.time() - t0, learned_ok=True, direct=True)
            return np.array([start, goal]), info
        beacons = []
        if cfg.use_beacons and self.rm is not None:
            P = self.rm.query(space, start, goal, edge_ok=lambda a, b: _edge_ok_coarse(space, a, b))
            if P is not None:
                beacons = pick_beacons(P, space, cfg.beacon_spacing)
        info["n_beacons"] = len(beacons)
        keys = [start] + beacons + [goal]
        path = [start]
        segs_bad = []
        for a, b in zip(keys[:-1], keys[1:]):
            seg = self.segment(space, a, b, clearance_fn)
            seg_arr = np.array(seg)
            ok = _states_valid(space, seg_arr)
            if not ok:
                segs_bad.append((len(path) - 1, a, b))
            path.extend(seg[1:])
        path = np.array(path)
        if not segs_bad:
            # edge-level check of the dense path
            bad = PL.first_invalid_edge(space, path)
            if bad < 0:
                info.update(time=time.time() - t0, learned_ok=True)
                return path, info
        if not cfg.use_fallback:
            info.update(time=time.time() - t0, reason="invalid")
            return None, info
        # hybrid replanning: keep the valid prefix/suffix, re-plan the rest with RRT-Connect
        info["fallback"] = True
        P2 = _repair(space, path, rng, time_limit=fallback_time)
        info.update(time=time.time() - t0)
        if P2 is None:
            info["reason"] = "fallback failed"
        return P2, info


def _edge_ok_coarse(space, a, b):
    n = max(2, int(np.ceil(space.dist(a, b[None])[0] / (2 * space.res))) + 1)
    return bool(np.all(space.valid(space.interp(a, b, n))))


def _states_valid(space, X):
    return bool(np.all(space.valid(X)))


def _repair(space, path, rng, time_limit=3.0):
    """Replace invalid stretches of a dense path by RRT-Connect sub-paths."""
    valid = space.valid(path)
    edge_ok = np.array([valid[i] and valid[i + 1] and space.edge_valid(path[i], path[i + 1])
                        for i in range(len(path) - 1)])
    if edge_ok.all():
        return path
    out = [path[0]]
    i = 0
    t0 = time.time()
    while i < len(path) - 1:
        if edge_ok[i]:
            out.append(path[i + 1]); i += 1
            continue
        a = i
        while a > 0 and not valid[a]:
            a -= 1
        b = i + 1
        while b < len(path) - 1 and (not valid[b] or not edge_ok[min(b, len(edge_ok) - 1)]):
            b += 1
        while out and len(out) > 1 and not np.allclose(out[-1], path[a]):
            out.pop()
        sub, _ = PL.rrt_connect(space, path[a], path[b], rng, time_limit=max(0.2, time_limit - (time.time() - t0)))
        if sub is None:
            return None
        out.extend(sub[1:])
        i = b
    P = np.array(out)
    return P if PL.first_invalid_edge(space, P) < 0 else None
