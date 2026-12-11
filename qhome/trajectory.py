"""Time parameterisation of planned paths (joint space and base SE(2))."""
from __future__ import annotations

import numpy as np

from .planning import angdiff

JW = np.array([1.0, 1.0, 1.0, 0.7, 0.7, 0.5])


def _densify(P, step, wrap_last=False):
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        d = b - a
        if wrap_last:
            d = d.copy(); d[-1] = angdiff(a[-1], b[-1])
        n = max(1, int(np.ceil(np.linalg.norm(d[:2] if wrap_last else d) / step)))
        for k in range(1, n + 1):
            out.append(a + d * k / n)
    return np.array(out)


def _smooth(P, sigma_pts):
    if sigma_pts <= 0 or len(P) < 5:
        return P
    k = np.arange(-3 * sigma_pts, 3 * sigma_pts + 1)
    w = np.exp(-0.5 * (k / sigma_pts) ** 2); w /= w.sum()
    pad = len(k) // 2
    Pp = np.concatenate([np.repeat(P[:1], pad, 0), P, np.repeat(P[-1:], pad, 0)])
    S = np.stack([np.convolve(Pp[:, j], w, mode="valid") for j in range(P.shape[1])], 1)
    S[0], S[-1] = P[0], P[-1]
    return S


class JointTrajectory:
    """Trapezoidal speed profile along the (smoothed) weighted arc length, sampled at 200 Hz."""

    def __init__(self, P, vmax=0.9, amax=1.5, smooth=4, step=0.02, valid_fn=None):
        P = np.asarray(P, float)
        D = _densify(P, step)
        S = _smooth(D, smooth)
        if valid_fn is not None and smooth > 0 and not np.all(valid_fn(S[::3])):
            S = D
        self.path = S
        seg = np.linalg.norm(np.diff(S, axis=0) * JW, axis=1)
        s = np.r_[0, np.cumsum(seg)]
        L = s[-1]
        self.L = L
        if L < 1e-6:
            self.T = 0.0
            self.t = np.array([0.0]); self.q = S[:1]; self.qd = np.zeros((1, 6)); self.qdd = np.zeros((1, 6))
            return
        ta = vmax / amax
        if L < vmax * ta:
            ta = np.sqrt(L / amax); vp = amax * ta; tc = 0.0
        else:
            vp = vmax; tc = (L - vmax * ta) / vmax
        T = 2 * ta + tc
        dt = 0.005
        t = np.arange(0, T + dt, dt)
        sv = np.where(t < ta, 0.5 * amax * t ** 2,
                      np.where(t < ta + tc, 0.5 * amax * ta ** 2 + vp * (t - ta),
                               L - 0.5 * amax * np.maximum(T - t, 0) ** 2))
        sv = np.clip(sv, 0, L)
        q = np.stack([np.interp(sv, s, S[:, j]) for j in range(6)], 1)
        qd = np.gradient(q, dt, axis=0)
        qd = _smooth(qd, 3)
        qd[0] = 0; qd[-1] = 0
        qdd = np.gradient(qd, dt, axis=0)
        qdd = _smooth(qdd, 3)
        self.t, self.q, self.qd, self.qdd, self.T = t, q, qd, qdd, T

    def at(self, tau):
        if self.T <= 0:
            return self.q[0], np.zeros(6), np.zeros(6)
        i = np.clip(tau / (self.t[1] - self.t[0]), 0, len(self.t) - 1.001)
        k = int(i); f = i - k
        lerp = lambda A: (1 - f) * A[k] + f * A[k + 1]
        return lerp(self.q), lerp(self.qd), lerp(self.qdd)


class BasePath:
    """Dense base path with arc length; reference sampling for the MPC."""

    def __init__(self, P):
        P = np.asarray(P, float)
        D = _densify(P, 0.03, wrap_last=True)
        D = _smooth(D, 3) if len(D) > 8 else D
        # unwrap yaw so that interpolation is continuous
        D[:, 2] = np.unwrap(D[:, 2])
        self.P = D
        seg = np.linalg.norm(np.diff(D[:, :2], axis=0), axis=1) + 0.25 * np.abs(np.diff(D[:, 2]))
        self.s = np.r_[0, np.cumsum(seg)]
        self.L = self.s[-1]

    def at(self, s):
        s = np.clip(s, 0, self.L)
        return np.stack([np.interp(s, self.s, self.P[:, j]) for j in range(3)], -1)

    def project(self, xy, s_hint, window=1.0):
        m = (self.s > s_hint - 0.3) & (self.s < s_hint + window)
        idx = np.nonzero(m)[0]
        if len(idx) == 0:
            return s_hint
        d = np.linalg.norm(self.P[idx, :2] - xy, axis=1)
        return float(self.s[idx[np.argmin(d)]])

    def curvature_speed(self, s, vmax, a_lat=0.5):
        h = 0.15
        p0, p1, p2 = self.at(s - h), self.at(s), self.at(s + h)
        v1, v2 = p1[:2] - p0[:2], p2[:2] - p1[:2]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return vmax
        ang = np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1))
        kappa = ang / max(0.5 * (n1 + n2), 1e-6)
        dyaw = abs(p2[2] - p0[2]) / (2 * h)
        v = min(vmax, np.sqrt(a_lat / max(kappa, 1e-6)), 0.8 / max(dyaw, 1e-6) * 0.5)
        return v
