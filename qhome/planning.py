"""Planning spaces and the classical planners (course baselines, L11-L12).

Spaces
* BaseSpace   - (x, y, yaw) of the holonomic base; footprint = 3 disks.
* ArmSpace    - 6 joint angles at a fixed base pose; free arm or carrying arm. The carrying
                arm lives on the level-dish manifold (tool axis vertical, 4-D). Classical
                constrained planning projects every sample / interpolated state onto it
                with Newton steps dq = J_c(q)^+ (-c(q)) (projection-based planning, L12).

Planners
* RRT-Connect (Kuffner & LaValle 2000) + shortcut smoothing
* RRT* (Karaman & Frazzoli 2011), iteration budget, early stop after refinement

Runtime obstacles (people, pets, vacuum, chairs not in the training data, hand, cat on the
table, bottle) enter through `space.set_runtime(...)`; the classical planners see a
snapshot of them (no prediction).
"""
from __future__ import annotations

import time

import numpy as np

from . import robot as RB
from . import ur5e as U
from .collision import ArmChecker, BaseChecker, tool_tilt

BASE_LO = np.array([0.35, 0.35, -np.pi])
BASE_HI = np.array([7.65, 5.65, np.pi])
BASE_W = np.array([1.0, 1.0, 0.25])       # metric weights (yaw is cheap: near-circular footprint)


def angdiff(a, b):
    return (b - a + np.pi) % (2 * np.pi) - np.pi


class BaseSpace:
    dim = 3
    res = 0.04

    def __init__(self, checker: BaseChecker, margin=0.03):
        self.chk, self.margin = checker, margin
        self.disks = []          # runtime obstacles: (centre(2), radius)
        self.lo, self.hi = BASE_LO.copy(), BASE_HI.copy()

    def set_runtime(self, disks):
        self.disks = list(disks)

    def diff(self, a, B):
        d = np.asarray(B, float) - a
        d[..., 2] = angdiff(a[2], np.asarray(B)[..., 2])
        return d

    def dist(self, a, B):
        return np.linalg.norm(self.diff(a, B) * BASE_W, axis=-1)

    def interp(self, a, b, n):
        s = np.linspace(0, 1, n)[:, None]
        return a + s * self.diff(a, b)

    def clearance(self, X):
        return self.chk.clearance(X, self.disks)

    def valid(self, X):
        return self.clearance(np.atleast_2d(X)) > self.margin

    def sample(self, rng, n=1):
        return rng.uniform(self.lo, self.hi, (n, 3))

    def edge_valid(self, a, b):
        n = max(2, int(np.ceil(self.dist(a, b) / self.res)) + 1)
        return bool(np.all(self.valid(self.interp(a, b, n))))

    def normalize(self, X):
        X = np.array(X, float)
        X[..., 2] = angdiff(0.0, X[..., 2])
        return X

    def project(self, X):
        return X


WRAP = np.array([True, True, False, True, True, True])     # revolute joints with +-2 pi range (not the elbow)


def unwrap_path(P, space=None):
    """Make a joint path continuous (each step the shortest way that stays inside the joint
    range) for the wrapping joints."""
    P = np.array(P, float)
    for i in range(1, len(P)):
        if space is not None:
            P[i] = P[i - 1] + space.diff(P[i - 1], P[i][None])[0]
        else:
            d = P[i] - P[i - 1]
            d[WRAP] = (d[WRAP] + np.pi) % (2 * np.pi) - np.pi
            P[i] = P[i - 1] + d
    return P


class ArmSpace:
    """Joint space at a fixed base pose. `held` = held dish spec (carrying arm).
    Joints 1, 2, 4, 5, 6 have a +-2 pi range: the metric and interpolation take the shorter
    way round, sampling uses one period, validity uses the real joint limits."""
    res = 0.05

    def __init__(self, checker: ArmChecker, held=None, level=False, margin=0.01, tilt_tol=np.deg2rad(4.0)):
        self.chk, self.held, self.level, self.margin, self.tilt_tol = checker, held, level, margin, tilt_tol
        self.dim = 6
        self.caps = []           # runtime capsules (A, B, r)
        self.lo = np.array([-np.pi, -np.pi, -0.95 * np.pi, -np.pi, -np.pi, -np.pi])
        self.hi = -self.lo
        self.vlo = np.r_[U.Q_MIN[:2], -0.95 * np.pi, U.Q_MIN[3:]]
        self.vhi = np.r_[U.Q_MAX[:2], 0.95 * np.pi, U.Q_MAX[3:]]

    def set_runtime(self, caps):
        self.caps = list(caps)

    def set_bounds(self, a, b, pad=1.2):
        pass                      # sampling covers one period of every joint

    def diff(self, a, B):
        d = np.asarray(B, float) - a
        d[..., WRAP] = (d[..., WRAP] + np.pi) % (2 * np.pi) - np.pi
        # if the short way leaves the joint range (+-2 pi), go the long way round
        tgt = a + d
        d = np.where(tgt > self.vhi, d - 2 * np.pi, d)
        d = np.where(a + d < self.vlo, d + 2 * np.pi, d)
        return d

    def dist(self, a, B):
        return np.linalg.norm(self.diff(a, B) * np.array([1, 1, 1, 0.7, 0.7, 0.5]), axis=-1)

    def interp(self, a, b, n):
        s = np.linspace(0, 1, n)[:, None]
        X = a + s * self.diff(a, b)
        return self.project(X) if self.level else X

    def clearance(self, X):
        return self.chk.clearance(np.atleast_2d(X), self.held, self.caps or None)

    def valid(self, X):
        X = np.atleast_2d(X)
        ok = np.all((X >= self.vlo - 1e-9) & (X <= self.vhi + 1e-9), 1)
        if self.level:
            ok &= tool_tilt(X) < self.tilt_tol
        out = np.zeros(len(X), bool)
        if ok.any():
            out[ok] = self.clearance(X[ok]) > self.margin
        return out

    def sample(self, rng, n=1):
        X = rng.uniform(self.lo, self.hi, (n, 6))
        return self.project(X) if self.level else X

    def edge_valid(self, a, b):
        n = max(2, int(np.ceil(self.dist(a, b) / self.res)) + 1)
        return bool(np.all(self.valid(self.interp(a, b, n))))

    def normalize(self, X):
        return np.asarray(X, float)

    def project(self, X, iters=10):
        """Newton projection onto the level manifold z6 = (0, 0, -1) (tool straight down).
        The residual is the full vector z6 - z_d: using only (z6_x, z6_y) would also accept the
        flipped solution z6 = (0, 0, +1), i.e. the dish upside down."""
        X = np.array(np.atleast_2d(X), float)
        zd = np.array([0.0, 0.0, -1.0])
        for _ in range(iters):
            F = U.fk_frames(X)
            z6 = F[:, 6, :3, 2]
            c = z6 - zd
            if np.all(np.abs(c) < 1e-6):
                break
            _, Jw = U.jacobian(X, F=F)                     # angular Jacobian (B,3,6)
            Jc = -np.einsum("bij,bjk->bik", _skew_b(z6), Jw)   # d z6 / dq  (B,3,6), rank 2
            JJt = Jc @ Jc.transpose(0, 2, 1) + 1e-4 * np.eye(3)
            dq = -np.einsum("bji,bj->bi", Jc, np.linalg.solve(JJt, c[..., None])[..., 0])
            n = np.linalg.norm(dq, axis=1, keepdims=True)
            X = X + dq * np.minimum(1.0, 0.5 / np.maximum(n, 1e-9))
        return X


def _skew_b(v):
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


# ------------------------------------------------------------------ helpers
def path_length(space, P):
    P = np.asarray(P)
    return float(sum(space.dist(a, b[None])[0] for a, b in zip(P[:-1], P[1:])))


def path_valid(space, P):
    return all(space.edge_valid(a, b) for a, b in zip(P[:-1], P[1:]))


def first_invalid_edge(space, P):
    for i, (a, b) in enumerate(zip(P[:-1], P[1:])):
        if not space.edge_valid(a, b):
            return i
    return -1


def shortcut(space, P, rng, tries=60):
    P = [np.asarray(p, float) for p in P]
    for _ in range(tries):
        if len(P) < 3:
            break
        i, j = sorted(rng.choice(len(P), 2, replace=False))
        if j - i < 2:
            continue
        if space.edge_valid(P[i], P[j]):
            P = P[:i + 1] + P[j:]
    return np.array(P)


def greedy_shortcut(space, P, stride=4):
    """Deterministic smoothing used for every planner's output: from each kept state jump to
    the farthest later state (checked on a stride grid) with a valid straight edge."""
    P = np.asarray(P, float)
    if len(P) <= 2:
        return P
    idx = list(range(0, len(P), stride))
    if idx[-1] != len(P) - 1:
        idx.append(len(P) - 1)
    out = [P[0]]
    i = 0
    while i < len(idx) - 1:
        j = len(idx) - 1
        while j > i + 1 and not space.edge_valid(P[idx[i]], P[idx[j]]):
            j -= 1
        if j == i + 1 and not space.edge_valid(P[idx[i]], P[idx[j]]):
            out.extend(P[idx[i] + 1: idx[j] + 1])      # keep the original dense stretch
        else:
            out.append(P[idx[j]])
        i = j
    return np.array(out)


def densify(space, P, step):
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(2, int(np.ceil(space.dist(a, b[None])[0] / step)) + 1)
        out.extend(space.interp(a, b, n)[1:])
    return np.array(out)


# ------------------------------------------------------------------ RRT-Connect
class _Tree:
    def __init__(self, root, dim):
        self.X = np.zeros((4096, dim)); self.X[0] = root
        self.par = np.full(4096, -1, int)
        self.n = 1

    def add(self, x, parent):
        if self.n == len(self.X):
            self.X = np.concatenate([self.X, np.zeros_like(self.X)])
            self.par = np.concatenate([self.par, np.full(len(self.par), -1, int)])
        self.X[self.n] = x; self.par[self.n] = parent
        self.n += 1
        return self.n - 1

    def path_to(self, i):
        out = []
        while i >= 0:
            out.append(self.X[i]); i = self.par[i]
        return out[::-1]


def rrt_connect(space, start, goal, rng, max_iter=4000, step=None, time_limit=5.0, smooth=True):
    t0 = time.time()
    step = step or (0.35 if space.dim == 3 else 0.35)
    if not (space.valid(start)[0] and space.valid(goal)[0]):
        return None, dict(time=time.time() - t0, checks=0, reason="endpoint invalid")
    if space.edge_valid(start, goal):
        return np.array([start, goal]), dict(time=time.time() - t0, iters=0)
    Ta, Tb = _Tree(start, space.dim), _Tree(goal, space.dim)
    swapped = False

    def extend(T, q):
        d = space.dist(q, T.X[:T.n])
        i = int(np.argmin(d))
        qn = T.X[i]
        dd = space.diff(qn, q)
        L = d[i]
        qnew = space.normalize(qn + dd * min(1.0, step / max(L, 1e-9)))
        if getattr(space, "level", False):
            qnew = space.project(qnew)[0]
        if space.edge_valid(qn, qnew):
            j = T.add(qnew, i)
            return ("reached" if L <= step else "advanced"), j
        return "trapped", -1

    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            break
        q = goal if rng.random() < 0.05 else space.sample(rng)[0]
        st, j = extend(Ta, q)
        if st != "trapped":
            qn = Ta.X[j]
            d_prev = np.inf
            for _ in range(60):                       # connect, bounded (projection can stall progress)
                st2, k = extend(Tb, qn)
                if st2 != "advanced":
                    break
                d_now = float(space.dist(qn, Tb.X[k][None])[0])
                if d_now > d_prev - 1e-4:
                    st2 = "trapped"
                    break
                d_prev = d_now
            if st2 == "reached":
                pa = Ta.path_to(j); pb = Tb.path_to(k)
                P = pa + pb[::-1][1:]
                if swapped:
                    P = P[::-1]
                P = np.array(P)
                if smooth:
                    P = shortcut(space, P, rng)
                return P, dict(time=time.time() - t0, iters=it + 1, nodes=Ta.n + Tb.n)
        Ta, Tb = Tb, Ta
        swapped = not swapped
    return None, dict(time=time.time() - t0, iters=max_iter, reason="budget")


# ------------------------------------------------------------------ RRT*
def rrt_star(space, start, goal, rng, max_iter=2500, step=0.4, goal_tol=None, refine=1.6, time_limit=8.0):
    """RRT* with rewiring; stops at max_iter, time_limit, or `refine` x the iterations of
    the first solution (anytime refinement)."""
    t0 = time.time()
    if not (space.valid(start)[0] and space.valid(goal)[0]):
        return None, dict(time=time.time() - t0, reason="endpoint invalid")
    goal_tol = goal_tol or step
    T = _Tree(start, space.dim)
    cost = np.zeros(4096)
    best, best_c, first_it = -1, np.inf, None
    gamma = 2.0 * (1 + 1 / space.dim) ** (1 / space.dim) * 2.0
    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            break
        if first_it is not None and it > refine * first_it + 100:
            break
        q = goal if rng.random() < 0.08 else space.sample(rng)[0]
        X = T.X[:T.n]
        d = space.dist(q, X)
        i = int(np.argmin(d))
        dd = space.diff(X[i], q)
        qnew = space.normalize(X[i] + dd * min(1.0, step / max(d[i], 1e-9)))
        if getattr(space, "level", False):
            qnew = space.project(qnew)[0]
        if not space.edge_valid(X[i], qnew):
            continue
        r = min(gamma * (np.log(T.n + 1) / (T.n + 1)) ** (1 / space.dim), 2 * step)
        dn = space.dist(qnew, X)
        near = np.nonzero(dn <= r)[0]
        if len(cost) < T.n + 2:
            cost = np.concatenate([cost, np.zeros_like(cost)])
        # choose parent
        par, c_par = i, cost[i] + space.dist(X[i], qnew[None])[0]
        for k in near[np.argsort(cost[near] + dn[near])]:
            ck = cost[k] + dn[k]
            if ck < c_par and space.edge_valid(X[k], qnew):
                par, c_par = k, ck
                break
        j = T.add(qnew, par)
        cost[j] = c_par
        # rewire
        for k in near:
            if k == par:
                continue
            ck = c_par + dn[k]
            if ck + 1e-9 < cost[k] and space.edge_valid(qnew, T.X[k]):
                T.par[k] = j
                delta = cost[k] - ck
                cost[k] = ck
                # propagate (cheap approximation: update direct children)
                ch = np.nonzero(T.par[:T.n] == k)[0]
                cost[ch] -= delta
        dg = space.dist(qnew, goal[None])[0]
        if dg <= goal_tol and space.edge_valid(qnew, goal):
            cg = c_par + dg
            if cg < best_c:
                best, best_c = j, cg
                if first_it is None:
                    first_it = it
    if best < 0:
        return None, dict(time=time.time() - t0, iters=it + 1, reason="budget")
    P = np.array(T.path_to(best) + [goal])
    return P, dict(time=time.time() - t0, iters=it + 1, nodes=T.n, cost=best_c)
