"""Controllers: base MPC, Slotine-Li adaptive carry control, residual GPs (quantum and RBF
kernels) with variance gating, Cartesian impedance for placing, slosh model.

Rates: physics 1 kHz, arm torque loop 500 Hz (always classical), decision step
f_step in {100, 50, 25} Hz (base command, arm reference, residual-GP feedforward,
safety scaling, replanning triggers). The residual GP is the quantum part that runs every
decision step; its output is held (zero-order hold) by the 500 Hz torque loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import robot as RB
from . import ur5e as U
from .qml import ZZKernel

# ------------------------------------------------------------------ plant effects the model does not have
LINK_MASS_TRUE_SCALE = np.array([1.06, 0.94, 1.08, 0.95, 1.07, 0.92])
ARM_NOM = 0.8 * U.ARMATURE * np.r_[0.0, np.ones(5)]   # rotor-inertia estimate 20 % low (joint 1: none simulated)
VISCOUS = np.array([2.0, 2.0, 1.5, 0.3, 0.3, 0.15])
COULOMB = np.array([3.0, 3.0, 2.0, 0.5, 0.5, 0.25])
COULOMB_VS = np.array([0.05, 0.05, 0.05, 0.15, 0.15, 0.3])   # smoothing velocity (stable explicit integration)
CABLE_K = np.array([4.0, 5.0, 2.5, 0.0, 0.0, 0.0])
RIPPLE_A = np.array([0.8, 0.8, 0.5, 0.15, 0.15, 0.1])
RIPPLE_PH = np.array([0.3, 1.1, 2.0, 0.7, 2.6, 1.4])


def plant_disturbance(q, qd, q_cable0):
    """Torque lost to friction, cable drag and gear ripple (applied inside the plant)."""
    return (VISCOUS * qd + COULOMB * np.tanh(qd / COULOMB_VS) + CABLE_K * (q - q_cable0)
            + RIPPLE_A * np.sin(8.0 * q + RIPPLE_PH))


# ------------------------------------------------------------------ base MPC (holonomic double integrator)
class BaseMPC:
    """Receding-horizon LQ tracking per axis (x, y, yaw), H steps of the decision period,
    unconstrained solution then saturation of acceleration and speed (Lecture 9 MPC)."""

    def __init__(self, dt, H=12, qp=40.0, qv=2.0, ra=0.4):
        self.dt, self.H = dt, H
        Phi = np.zeros((2 * H, 2)); Gam = np.zeros((2 * H, H))
        for k in range(1, H + 1):
            Phi[2 * (k - 1)] = [1, k * dt]
            Phi[2 * (k - 1) + 1] = [0, 1]
            for j in range(k):
                Gam[2 * (k - 1), j] = dt * dt * (k - j - 0.5)
                Gam[2 * (k - 1) + 1, j] = dt
        W = np.diag(np.tile([qp, qv], H))
        self.K = np.linalg.solve(Gam.T @ W @ Gam + ra * np.eye(H), Gam.T @ W)
        self.Phi = Phi

    def accel(self, x0, v0, ref_pos, ref_vel):
        R = np.empty(2 * self.H)
        R[0::2], R[1::2] = ref_pos, ref_vel
        A = self.K @ (R - self.Phi @ np.array([x0, v0]))
        return A[0]


# ------------------------------------------------------------------ Slotine-Li adaptive control
@dataclass
class SlotineLi:
    dtc: float = 0.002
    lam: float = 25.0
    kd_scale: float = 50.0
    gamma_m: float = 6.0
    m_hat: float = 0.0
    KD: np.ndarray = None

    M_diag: np.ndarray = None       # nominal joint inertias (datasheet-level, incl. gripper)

    def __post_init__(self):
        M = self.mass_diag(RB.Q_TUCK) if self.M_diag is None else self.M_diag
        # damping ~ kd_scale x inertia, capped for a 2 ms loop with one sample of delay
        self.KD = np.minimum(self.kd_scale * M, 0.35 * M / self.dtc)

    @staticmethod
    def mass_diag(q):
        F = U.fk_frames(np.atleast_2d(q))
        Jv, m, _ = RB.point_mass_jacobians(F, np.zeros(1), np.zeros(3))
        Mm = np.einsum("bljk,blmk,bl->bjm", Jv, Jv, m)[0]
        return np.diag(Mm)

    def torque(self, q, qd, q_d, qd_d, qdd_d, offset, carrying, res_ff=None, base_acc_arm=None):
        e = q - q_d
        ed = qd - qd_d
        qd_r = qd_d - self.lam * e
        qdd_r = qdd_d - self.lam * ed
        s = qd - qd_r
        ba = None if base_acc_arm is None else base_acc_arm[None]
        tau_nom, Yp = RB.model_terms(q[None], qd[None], qd_r[None], qdd_r[None], np.zeros(1), offset,
                                     ARM_NOM, base_acc=ba)
        tau = tau_nom[0] + Yp[0] * self.m_hat - self.KD * s
        if res_ff is not None:
            tau = tau + res_ff
        if carrying:
            self.m_hat = float(np.clip(self.m_hat - self.gamma_m * self.dtc * (Yp[0] @ s), 0.0, 2.5))
        return np.clip(tau, -U.TAU_MAX, U.TAU_MAX), Yp[0]


# ------------------------------------------------------------------ residual GPs
N_FEAT = 8


def gp_features(q, qd, qdd_r, base_acc_arm, yaw_rate, yaw_acc, m_hat):
    """Per-joint inputs in [0, 1]^8 (one qubit each): base acceleration (x, y in the arm
    frame), yaw rate, yaw acceleration, joint velocity, reference acceleration, gravity
    configuration (sin of the shoulder+elbow angle) and the payload estimate."""
    q, qd, qdd_r = np.atleast_2d(q), np.atleast_2d(qd), np.atleast_2d(qdd_r)
    B = q.shape[0]
    ba = np.atleast_2d(base_acc_arm)
    yr = np.atleast_1d(yaw_rate); ya = np.atleast_1d(yaw_acc); mh = np.atleast_1d(m_hat)
    g = np.sin(q[:, 1] + q[:, 2])
    F = np.zeros((B, 6, N_FEAT))
    F[:, :, 0] = (ba[:, 0] / 1.6 + 0.5)[:, None]
    F[:, :, 1] = (ba[:, 1] / 1.6 + 0.5)[:, None]
    F[:, :, 2] = (yr / 1.6 + 0.5)[:, None]
    F[:, :, 3] = (ya / 4.0 + 0.5)[:, None]
    F[:, :, 4] = qd / 2.0 + 0.5
    F[:, :, 5] = qdd_r / 6.0 + 0.5
    F[:, :, 6] = (g / 2 + 0.5)[:, None]
    F[:, :, 7] = (mh / 2.0)[:, None]
    return np.clip(F, 0, 1)


class ResidualGP:
    """One GP per joint. kind = 'qk' (fidelity kernel of the ZZ feature map, one qubit per
    feature, ARD bandwidths, depth by marginal likelihood) or 'rbf' (ARD-RBF)."""

    def __init__(self, kind="qk", n_support=250, seed=0):
        self.kind, self.n_support, self.seed = kind, n_support, seed
        self.models = []

    def fit(self, X, Y, reps=(1, 2)):
        rng = np.random.default_rng(self.seed)
        idx = _support(X, self.n_support, rng)
        self.models = []
        for j in range(6):
            Xj, yj = X[idx, j], Y[idx, j]
            if self.kind == "rbf":
                self.models.append(_fit_rbf(Xj, yj))
            else:
                fits = [_fit_qk(Xj, yj, r) for r in reps]
                self.models.append(min(fits, key=lambda m: m["nlml"]))
        return self

    def predict(self, Xb, return_var=False):
        """Xb (B, 6, F) -> mean (B, 6) [, variance normalised by the prior (B, 6)]."""
        B = Xb.shape[0]
        mu = np.zeros((B, 6)); var = np.zeros((B, 6))
        for j, m in enumerate(self.models):
            if m["kind"] == "rbf":
                Ks = _rbf(Xb[:, j], m["X"], m["ls"], m["amp"])
            else:
                Ks = m["amp"] * np.abs(m["zk"].states(Xb[:, j]).conj() @ m["S"].T) ** 2
            mu[:, j] = m["mu"] + m["sd"] * (Ks @ m["alpha"])
            if return_var:
                v = np.linalg.solve(m["L"], Ks.T)
                var[:, j] = np.maximum(1.0 - np.sum(v * v, 0) / m["amp"], 0.0)
        return (mu, var) if return_var else mu

    def summary(self):
        out = []
        for m in self.models:
            d = dict(kind=m["kind"], amp=round(float(m["amp"]), 3), noise=round(float(m["noise"]), 4))
            if m["kind"] == "qk":
                d.update(reps=m["zk"].reps, bandwidth=[round(float(x), 3) for x in m["bw"]])
            else:
                d.update(lengthscales=[round(float(x), 3) for x in m["ls"]])
            out.append(d)
        return out


def _support(X, n, rng):
    """Support set: farthest-point sampling on the joint-1 features (spreads the inputs)."""
    T = len(X)
    if T <= n:
        return np.arange(T)
    Z = X.reshape(T, -1)
    idx = [int(rng.integers(T))]
    d = np.linalg.norm(Z - Z[idx[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d)) if rng.random() < 0.6 else int(rng.integers(T))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(Z - Z[i], axis=1))
    return np.array(sorted(set(idx)))


def _chol_solve(K, y):
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return L, a


def _fit_qk(Xj, yj, reps):
    from scipy.optimize import minimize
    mu, sd = yj.mean(), yj.std() + 1e-9
    yn = (yj - mu) / sd
    nf = Xj.shape[1]

    def nlml(th):
        bw, amp, nz = np.exp(th[:nf]), np.exp(th[nf]), np.exp(th[nf + 1])
        if np.any(bw > 3.0) or nz < 1e-4 or amp > 50:
            return 1e10
        S = ZZKernel(nf, reps=reps, bandwidth=bw).states(Xj)
        K = amp * np.abs(S.conj() @ S.T) ** 2 + nz * np.eye(len(Xj))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, yn))
        return 0.5 * yn @ a + np.sum(np.log(np.diag(L)))

    best = None
    for bw0 in (0.08, 0.2, 0.5):
        for nz0 in (0.02, 0.1):
            th0 = np.r_[np.log(np.full(nf, bw0)), 0.0, np.log(nz0)]
            v = nlml(th0)
            if best is None or v < best[0]:
                best = (v, th0)
    r = minimize(nlml, best[1], method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-3, fatol=1e-4))
    th = r.x
    bw, amp, nz = np.exp(th[:nf]), np.exp(th[nf]), np.exp(th[nf + 1])
    zk = ZZKernel(nf, reps=reps, bandwidth=bw)
    S = zk.states(Xj)
    K = amp * np.abs(S.conj() @ S.T) ** 2 + nz * np.eye(len(Xj))
    L, a = _chol_solve(K, yn)
    return dict(kind="qk", zk=zk, S=S, alpha=a, L=L, amp=amp, noise=nz, bw=bw, mu=mu, sd=sd, nlml=float(r.fun))


def _rbf(A, B, ls, amp):
    d = (A[:, None, :] - B[None, :, :]) / ls
    return amp * np.exp(-0.5 * np.sum(d * d, -1))


def _fit_rbf(Xj, yj):
    from scipy.optimize import minimize
    mu, sd = yj.mean(), yj.std() + 1e-9
    yn = (yj - mu) / sd
    nf = Xj.shape[1]

    def nlml(th):
        ls, amp, nz = np.exp(th[:nf]), np.exp(th[nf]), np.exp(th[nf + 1])
        if nz < 1e-4 or np.any(ls > 50) or amp > 50:
            return 1e10
        K = _rbf(Xj, Xj, ls, amp) + nz * np.eye(len(Xj))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, yn))
        return 0.5 * yn @ a + np.sum(np.log(np.diag(L)))

    best = None
    for ls0 in (0.1, 0.3, 1.0):
        for nz0 in (0.02, 0.1):
            th0 = np.r_[np.log(np.full(nf, ls0)), 0.0, np.log(nz0)]
            v = nlml(th0)
            if best is None or v < best[0]:
                best = (v, th0)
    r = minimize(nlml, best[1], method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-3, fatol=1e-4))
    th = r.x
    ls, amp, nz = np.exp(th[:nf]), np.exp(th[nf]), np.exp(th[nf + 1])
    K = _rbf(Xj, Xj, ls, amp) + nz * np.eye(len(Xj))
    L, a = _chol_solve(K, yn)
    return dict(kind="rbf", X=Xj, alpha=a, L=L, amp=amp, noise=nz, ls=ls, mu=mu, sd=sd, nlml=float(r.fun))


def gate(var, v0=0.35, v1=0.8):
    """Variance gating beta(sigma^2): 1 where the GP is confident, 0 where it is not."""
    return np.clip((v1 - var) / (v1 - v0), 0.0, 1.0)


# ------------------------------------------------------------------ slosh: spherical pendulum in the bowl
@dataclass
class Slosh:
    m: float                     # liquid mass (kg)
    l: float = 0.040             # pendulum length -> f0 = sqrt(g/l)/2pi = 2.5 Hz
    zeta: float = 0.05
    th: np.ndarray = field(default_factory=lambda: np.zeros(2))
    thd: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def step(self, a_dish_h, dt):
        """a_dish_h: horizontal acceleration of the dish (2,). Returns the force (3,) the
        liquid exerts on the dish (weight + sloshing reaction)."""
        g = 9.81
        w0 = np.sqrt(g / self.l)
        thdd = -(g / self.l) * self.th - 2 * self.zeta * w0 * self.thd - a_dish_h / self.l
        self.thd = self.thd + thdd * dt                      # semi-implicit Euler (stable at 1 kHz)
        self.th = np.clip(self.th + self.thd * dt, -0.8, 0.8)
        f_h = self.m * (g * self.th + 2 * self.zeta * w0 * self.l * self.thd)
        return np.array([f_h[0], f_h[1], -self.m * g])

    @property
    def angle(self):
        return float(np.linalg.norm(self.th))
