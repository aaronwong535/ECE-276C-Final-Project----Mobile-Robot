"""E5 (secondary): variational-circuit impedance schedule for placing a dish in the rack.

Reduced-order insertion model (fast, so that REINFORCE can run thousands of rollouts):
vertical axis of the Cartesian impedance controller (L6), the arm's apparent mass, the dish
(unknown mass 0.25-1.4 kg incl. liquid), a stiff rack floor (contact spring-damper) and a
lateral misalignment that makes the dish rub a tine (friction force) when it exceeds the
slot clearance. Every 50 ms the policy sees (force error, contact flag, estimated mass,
height error, vertical speed, lateral misalignment) and sets stiffness/damping multipliers.

Cost per insertion: peak contact force (N, above 1.2 m g), settling time to |F - m g| <
2 N, final height error, and a penalty for no contact within 2.5 s.

Actors: 6-qubit data re-uploading circuit (3 layers, 54 parameters, parameter-shift
gradients) and a 6-6-2 tanh MLP (56 parameters); fixed impedance baseline. 3 seeds each.
Output: results/e5.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qhome.qml import MLPPolicy, VQCPolicy

DT = 0.002
DECIDE = 25                 # 50 ms
K0, D0 = 500.0, 45.0        # fixed impedance (the E1 placement controller)
LOG_HALF = np.log(3.0)


class Adam:
    def __init__(self, n, lr=0.05):
        self.m = np.zeros(n); self.v = np.zeros(n); self.t = 0; self.lr = lr

    def step(self, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        return self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)


def sample_tasks(rng, n):
    m = rng.uniform(0.25, 1.4, n)
    gap0 = rng.uniform(0.008, 0.02, n)               # start height above the floor (after pre-place)
    mis = rng.normal(0.0, 0.004, n)                  # lateral misalignment (m)
    return np.stack([m, gap0, mis], 1)


def rollout(tasks, policy_fn, rng, noise_std=0.0, T=3.0):
    """Batched insertion. policy_fn(obs) -> log-multipliers (B,2) or None for fixed."""
    B = len(tasks)
    m, gap0, mis = tasks.T
    M_app = 4.0 + m                                   # apparent arm mass in z + dish
    z = gap0.copy(); zd = np.zeros(B)
    z_ref = gap0.copy()
    target = -0.006                                   # aim 6 mm below the contact plane
    Kc, Dc = 4e4, 150.0
    clear = 0.006                                     # slot clearance before rubbing a tine
    F_peak = np.zeros(B); settle = np.full(B, T); contacted = np.zeros(B, bool)
    logp_terms, obs_log, act_log = [], [], []
    k_mult = np.ones(B); d_mult = np.ones(B)
    mg = m * 9.81
    n = int(T / DT)
    for i in range(n):
        Fc = np.where(z < 0, Kc * (-z) - Dc * zd * (zd < 0), 0.0)
        Fc = np.maximum(Fc, 0)
        rub = np.where((np.abs(mis) > clear) & (z < 0.01), 0.6 * 30.0 * (np.abs(mis) - clear) / 0.004, 0.0)
        if i % DECIDE == 0:
            m_hat = m * (1 + 0.1 * rng.standard_normal(B))
            obs = np.stack([np.tanh((Fc - mg) / 10), (Fc > 0.5).astype(float) * 2 - 1, m_hat / 0.7 - 1,
                            np.tanh(z / 0.01), np.tanh(zd / 0.05), np.tanh(np.abs(mis) / clear) * 2 - 1], 1)
            if policy_fn is not None:
                mu = policy_fn(obs)
                a = mu + noise_std * rng.standard_normal(mu.shape)
                logp_terms.append((a, mu)); obs_log.append(obs); act_log.append(a)
                k_mult = np.exp(LOG_HALF * np.tanh(a[:, 0])); d_mult = np.exp(LOG_HALF * np.tanh(a[:, 1]))
        z_ref = np.maximum(z_ref - 0.04 * DT, target)
        K = K0 * k_mult; D = D0 * d_mult * np.sqrt(k_mult)
        Fimp = K * (z_ref - z) - D * zd
        acc = (Fimp + Fc - rub * np.sign(zd + 1e-9) - 0.0) / M_app   # gravity compensated by the controller
        zd = zd + acc * DT
        z = z + zd * DT
        F_peak = np.maximum(F_peak, Fc)
        contacted |= Fc > 0.5 * mg
        ok = contacted & (np.abs(Fc - mg) < 2.0) & (np.abs(zd) < 0.005)
        settle = np.where(ok & (settle == T), i * DT, settle)
    over = np.maximum(F_peak - 1.2 * mg, 0)
    cost = over / 5.0 + settle / 0.5 + 200 * np.abs(np.minimum(z, 0) - target).clip(0, 0.02) + 5.0 * (~contacted)
    return cost, dict(F_peak=F_peak, settle=settle, contacted=contacted), (obs_log, act_log)


def train(kind, seed, iters=120, batch=24, sigma=0.3, lr=0.05):
    rng = np.random.default_rng(seed)
    model = VQCPolicy(6, 3, 2, seed=seed) if kind == "vqc" else MLPPolicy(6, 6, 2, seed=seed)
    opt = Adam(model.n_params, lr)
    curve = []
    for it in range(iters):
        tasks = sample_tasks(rng, batch)
        cost, _, (O, A) = rollout(tasks, lambda o: model.forward(o), rng, noise_std=sigma)
        adv = cost - cost.mean()
        g = np.zeros(model.n_params)
        for o, a in zip(O, A):
            mu = model.forward(o)
            G = -(adv[:, None]) * (a - mu) / sigma ** 2 / len(O) / batch
            g += model.grad(o, G)
        model.set(model.get() - opt.step(-g))
        curve.append(float(cost.mean()))
    return model, curve


def evaluate(policy_fn, seed=999, n=400):
    rng = np.random.default_rng(seed)
    tasks = sample_tasks(rng, n)
    cost, info, _ = rollout(tasks, policy_fn, rng)
    return dict(cost=float(cost.mean()), F_peak=float(np.mean(info["F_peak"])), F_peak_p95=float(np.percentile(info["F_peak"], 95)),
                settle=float(np.mean(info["settle"])), success=float(np.mean(info["contacted"])))


def main():
    res = dict(fixed=evaluate(None))
    print("fixed", res["fixed"], flush=True)
    for kind in ("vqc", "mlp"):
        for seed in range(3):
            t0 = time.time()
            model, curve = train(kind, seed)
            ev = evaluate(lambda o, m=model: m.forward(o))
            res[f"{kind}_s{seed}"] = dict(eval=ev, curve=curve, params=int(model.n_params), time=time.time() - t0)
            print(kind, seed, ev, f"{time.time() - t0:.0f}s", flush=True)
    with open(ROOT / "results" / "e5.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
