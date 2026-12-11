"""QAOA with XY mixers for QUBOs whose variables come in one-hot groups.

Quantum alternating operator ansatz (Hadfield et al. 2019):
* each one-hot group (e.g. "dish d uses exactly one parking pose") starts in a one-hot
  superposition and is mixed by a ring XY mixer (XX+YY between neighbours), which never
  leaves the one-hot subspace, so the group's constraint needs no penalty term;
* remaining binary variables use the standard X mixer;
* optional warm start (Egger et al. 2021): the initial amplitudes come from the LP
  relaxation instead of a uniform superposition;
* CVaR objective (Barkoutsos et al. 2020) for angle training.

Fast exact simulator: because the mixers preserve the one-hot subspace, the state lives in
a tensor of shape (K_1, ..., K_G, 2, ..., 2) instead of 2^n amplitudes (e.g. 4^6 = 4,096
instead of 2^24 for the IK-selection QUBO). The Trotterised ring mixer is applied in the
same gate order as the Qiskit circuit, so the simulator equals the circuit exactly (checked
against qiskit.quantum_info.Statevector in tests/).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import minimize


@dataclass
class OneHotQUBO:
    n: int                                  # number of binary variables (qubits)
    groups: list                            # list of lists of variable indices (one-hot)
    free: list                              # variables outside any group
    h: np.ndarray                           # linear coefficients (n,)
    J: np.ndarray                           # quadratic (n, n), upper-triangular use
    const: float = 0.0
    names: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def energy_bits(self, X):
        X = np.asarray(X, float)
        Ju = np.triu(self.J, 1)
        return self.const + X @ self.h + np.einsum("bi,ij,bj->b", X, Ju, X)

    # ---------------------------------------------------------- subspace enumeration
    def subspace(self):
        """All feasible bitstrings (one-hot groups x free bits), in tensor order."""
        if getattr(self, "_sub", None) is None:
            dims = [len(g) for g in self.groups] + [2] * len(self.free)
            idx = np.array(list(product(*[range(d) for d in dims])), dtype=np.int32).reshape(-1, len(dims))
            X = np.zeros((len(idx), self.n), np.int8)
            for gi, g in enumerate(self.groups):
                X[np.arange(len(idx)), np.array(g)[idx[:, gi]]] = 1
            for fi, v in enumerate(self.free):
                X[:, v] = idx[:, len(self.groups) + fi]
            self._sub = (dims, X)
            self._E = self.energy_bits(X)
        return self._sub

    @property
    def energies(self):
        self.subspace()
        return self._E

    def pauli_terms(self):
        """Ising form E = c0 + sum hz_i z_i + sum Jz_ij z_i z_j with x = (1 - z)/2."""
        Ju = np.triu(self.J, 1)
        Jz = Ju / 4.0
        hz = -self.h / 2.0 - (Ju.sum(1) + Ju.sum(0)) / 4.0
        c0 = self.const + self.h.sum() / 2.0 + Ju.sum() / 4.0
        return c0, hz, Jz

    @property
    def scale(self):
        _, hz, Jz = self.pauli_terms()
        return max(np.abs(hz).max(), np.abs(Jz).max(), 1e-12)

    def exact(self):
        E = self.energies
        i = int(np.argmin(E))
        return self.subspace()[1][i], float(E[i])


# ------------------------------------------------------------------ mixers
def ring_pairs(K):
    if K == 1:
        return []
    if K == 2:
        return [(0, 1)]
    even = [(i, i + 1) for i in range(0, K - 1, 2)]
    odd = [(i, i + 1) for i in range(1, K - 1, 2)]
    close = [(K - 1, 0)]
    return even + odd + close


def xy_group_unitary(K, beta):
    """K x K unitary of the Trotterised ring XY mixer exp(-i beta (XX+YY)/2) per pair,
    restricted to the one-hot subspace (|e_k> = qubit k set)."""
    U = np.eye(K, dtype=complex)
    c, s = np.cos(beta), -1j * np.sin(beta)
    for i, j in ring_pairs(K):
        G = np.eye(K, dtype=complex)
        G[i, i] = c; G[j, j] = c; G[i, j] = s; G[j, i] = s
        U = G @ U
    return U


def rx_unitary(beta):
    c, s = np.cos(beta), -1j * np.sin(beta)
    return np.array([[c, s], [s, c]], complex)


def _apply_axis(psi, U, axis):
    psi = np.moveaxis(psi, axis, 0)
    sh = psi.shape
    psi = (U @ psi.reshape(sh[0], -1)).reshape(sh)
    return np.moveaxis(psi, 0, axis)


@dataclass
class QAOASim:
    prob: OneHotQUBO
    init_groups: list = None        # amplitude vectors per group (default uniform)
    init_free: list = None          # P(x=1) per free variable (default 0.5)

    def __post_init__(self):
        dims, _ = self.prob.subspace()
        self.dims = dims
        c0, _, _ = self.prob.pauli_terms()
        self.En = (self.prob.energies - c0) / self.prob.scale
        G = len(self.prob.groups)
        if self.init_groups is None:
            self.init_groups = [np.full(d, 1 / np.sqrt(d)) for d in dims[:G]]
        if self.init_free is None:
            self.init_free = [0.5] * len(self.prob.free)

    def init_state(self):
        psi = np.array([1.0 + 0j])
        for a in self.init_groups:
            psi = np.multiply.outer(psi, np.asarray(a, complex))
        for pf in self.init_free:
            psi = np.multiply.outer(psi, np.array([np.sqrt(1 - pf), np.sqrt(pf)], complex))
        return psi.reshape(self.dims)

    def state(self, gammas, betas):
        psi = self.init_state()
        G = len(self.prob.groups)
        En = self.En.reshape(self.dims)
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * En)
            for ax in range(G):
                psi = _apply_axis(psi, xy_group_unitary(self.dims[ax], b), ax)
            for ax in range(G, len(self.dims)):
                psi = _apply_axis(psi, rx_unitary(b), ax)
        return psi.reshape(-1)

    def probs(self, gammas, betas):
        return np.abs(self.state(gammas, betas)) ** 2


def cvar(pr, E, alpha):
    order = np.argsort(E)
    cp = np.cumsum(pr[order])
    k = np.searchsorted(cp, alpha) + 1
    w = pr[order][:k].copy()
    w[-1] -= max(cp[k - 1] - alpha, 0)
    return float(w @ E[order][:k] / alpha)


def train(sim: QAOASim, p=1, alpha=0.2, restarts=6, seed=0, maxiter=300, init=None):
    E = sim.prob.energies
    lo, hi = E.min(), E.max()
    En = (E - lo) / (hi - lo + 1e-12)
    rng = np.random.default_rng(seed)

    def f(x):
        pr = sim.probs(x[:p], x[p:])
        return cvar(pr, En, alpha)

    starts = [] if init is None else [np.asarray(init, float)]
    starts.append(np.r_[np.linspace(0.2, 0.8, p), np.linspace(0.6, 0.2, p)])
    while len(starts) < restarts:
        starts.append(np.r_[rng.uniform(0, 1.5, p), rng.uniform(0, np.pi / 2, p)])
    best = None
    for x0 in starts:
        r = minimize(f, x0, method="COBYLA", options=dict(maxiter=maxiter, rhobeg=0.25))
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:], float(best.fun)


@dataclass
class QAOAResult:
    best_bits: np.ndarray
    best_E: float
    exact_E: float
    p_opt: float
    approx_ratio: float
    p_opt_uniform: float
    gammas: np.ndarray
    betas: np.ndarray
    samples_E: np.ndarray


def solve(prob: OneHotQUBO, p=1, shots=1024, warm=None, seed=0, alpha=0.2, restarts=6, angles=None):
    """Train angles (or use given ones), sample `shots` bitstrings, re-rank by exact cost."""
    ig, ifree = (None, None) if warm is None else warm
    sim = QAOASim(prob, ig, ifree)
    if angles is None:
        g, b, _ = train(sim, p=p, alpha=alpha, restarts=restarts, seed=seed)
    else:
        g, b = angles
    pr = sim.probs(g, b)
    E = prob.energies
    rng = np.random.default_rng(seed + 7)
    idx = rng.choice(len(pr), size=shots, p=pr / pr.sum())
    Es = E[idx]
    k = idx[np.argmin(Es)]
    Emin, Emax = E.min(), E.max()
    opt = np.isclose(E, Emin, atol=1e-9 * max(1, abs(Emin)))
    _, X = prob.subspace()
    return QAOAResult(X[k].copy(), float(E[k]), float(Emin), float(pr[opt].sum()),
                      float((Emax - pr @ E) / (Emax - Emin + 1e-12)), float(opt.mean()), g, b, Es)


# ------------------------------------------------------------------ warm start from the LP relaxation
def lp_warm_start(prob: OneHotQUBO, eps=0.15):
    """Continuous relaxation solved by projected gradient on the simplex per group (the
    quadratic part is non-convex in general, so this is a local relaxed solution), then
    regularised towards uniform so that no amplitude is zero (Egger et al. use eps)."""
    n = prob.n
    x = np.zeros(n)
    for g in prob.groups:
        x[g] = 1.0 / len(g)
    for v in prob.free:
        x[v] = 0.5
    Js = np.triu(prob.J, 1); Js = Js + Js.T
    lr = 0.5 / (np.abs(Js).sum(1).max() + np.abs(prob.h).max() + 1e-9)
    for _ in range(400):
        grad = prob.h + Js @ x
        x = x - lr * grad
        for g in prob.groups:
            x[g] = _proj_simplex(x[g])
        for v in prob.free:
            x[v] = np.clip(x[v], 0, 1)
    ig = []
    for g in prob.groups:
        pg = (1 - eps) * x[g] + eps / len(g)
        ig.append(np.sqrt(pg / pg.sum()))
    ifree = [float((1 - eps) * x[v] + eps * 0.5) for v in prob.free]
    return ig, ifree


def _proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    th = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - th, 0)


# ------------------------------------------------------------------ Qiskit circuit
def qiskit_circuit(prob: OneHotQUBO, p: int, warm=None, measure=True):
    """Parameterised circuit: one-hot state preparation per group (XX+YY cascade),
    cost layer (RZ / RZZ with parameters), ring XY mixers and RX mixers.
    Parameters: gamma[l], beta[l]. Returns (circuit, gamma_vec, beta_vec)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import XXPlusYYGate

    ig, ifree = (None, None) if warm is None else warm
    gam = ParameterVector("gamma", p)
    bet = ParameterVector("beta", p)
    qc = QuantumCircuit(prob.n)
    for gi, g in enumerate(prob.groups):
        K = len(g)
        a = np.full(K, 1 / np.sqrt(K)) if ig is None else np.asarray(ig[gi], float)
        qc.x(g[0])
        rem = 1.0
        for k in range(K - 1):
            c = np.clip(a[k] / max(rem, 1e-12), -1, 1)
            th = 2 * np.arccos(c)
            qc.append(XXPlusYYGate(th, 0.0), [g[k], g[k + 1]])
            qc.p(np.pi / 2, g[k + 1])
            rem = rem * np.sin(th / 2)
    for fi, v in enumerate(prob.free):
        pf = 0.5 if ifree is None else ifree[fi]
        qc.ry(2 * np.arcsin(np.sqrt(pf)), v)
    _, hz, Jz = prob.pauli_terms()
    s = prob.scale
    nz = [(i, j) for i in range(prob.n) for j in range(i + 1, prob.n) if abs(Jz[i, j]) > 1e-12]
    for l in range(p):
        for i in range(prob.n):
            if abs(hz[i]) > 1e-12:
                qc.rz(2 * gam[l] * hz[i] / s, i)
        for i, j in nz:
            qc.rzz(2 * gam[l] * Jz[i, j] / s, i, j)
        for g in prob.groups:
            for i, j in ring_pairs(len(g)):
                qc.append(XXPlusYYGate(2 * bet[l], 0.0), [g[i], g[j]])
        for v in prob.free:
            qc.rx(2 * bet[l], v)
    if measure:
        qc.measure_all()
    return qc, gam, bet


def bits_from_counts(prob: OneHotQUBO, counts: dict):
    """Measured bitstrings -> (X (m, n) int8, counts). Infeasible strings are kept."""
    keys = list(counts)
    X = np.array([[int(b) for b in k.replace(" ", "")[::-1]] for k in keys], np.int8)
    return X, np.array([counts[k] for k in keys])
