"""E4 (offline part): residual learning.

  1. Held-out residual error versus support-set size for the quantum (ZZ-fidelity) and RBF
     kernels, on the residual data logged while carrying (scripts/run_carry.py collect).
     Train = the first 5 collection seeds, test = the last one (a different route segment and
     dish), so the split is not a random-sample split of one trajectory.
  2. Ablation without the base-acceleration inputs (features 0-3 frozen): does the GP use the
     base-arm coupling?
  3. Kernel concentration versus qubit count: variance of the off-diagonal fidelity-kernel
     values of the ZZ feature map on uniform inputs (unit bandwidth and the fitted bandwidths),
     the usual warning sign for quantum kernels on more qubits.
Output: results/e4.json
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
from qhome.control import ResidualGP  # noqa: E402
from qhome.qml import ZZKernel  # noqa: E402


def split(D):
    X, Y, A = D["X"], D["Y"], D["acc"]
    n = len(X)
    cut = int(n * 5 / 6)
    return (X[:cut], Y[:cut]), (X[cut:], Y[cut:], A[cut:])


def evaluate(gp, Xt, Yt, At):
    mu = gp.predict(Xt)
    err = Yt - mu
    base = Yt - Yt.mean(0)
    hi = At > 0.15
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
                rmse_hi_acc=float(np.sqrt(np.mean(err[hi] ** 2))) if hi.any() else None,
                rmse_zero_model=float(np.sqrt(np.mean(Yt ** 2))),
                nmse=float(np.mean(np.sum(err ** 2, 0) / np.sum(base ** 2, 0))),
                n_test=int(len(Xt)), n_hi=int(hi.sum()))


def extra():
    """Same-distribution check (random split) and the zero-model error on the high-acceleration
    samples, to separate 'no signal' from 'does not transfer to a new run'."""
    with open(ROOT / "data" / "residual_data.pkl", "rb") as f:
        D = pickle.load(f)
    X, Y, A = D["X"], D["Y"], D["acc"]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X)); cut = int(len(X) * 5 / 6)
    tr, te = idx[:cut], idx[cut:][:3000]
    (_, _), (Xh, Yh, Ah) = split(D)
    hi = Ah > 0.15
    out = json.load(open(ROOT / "results" / "e4.json"))
    out["zero_hi_heldout"] = float(np.sqrt(np.mean(Yh[hi] ** 2)))
    out["random_split"] = []
    for kind in ("qk", "rbf"):
        gp = ResidualGP(kind, n_support=200).fit(X[tr], Y[tr])
        r = evaluate(gp, X[te], Y[te], A[te]); r.update(kind=kind, n_support=200, split="random samples")
        out["random_split"].append(r)
        print(json.dumps(r), flush=True)
    with open(ROOT / "results" / "e4.json", "w") as f:
        json.dump(out, f, indent=1)


def main():
    with open(ROOT / "data" / "residual_data.pkl", "rb") as f:
        D = pickle.load(f)
    (Xtr, Ytr), (Xt, Yt, At) = split(D)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Xt), size=min(3000, len(Xt)), replace=False)
    Xt, Yt, At = Xt[sub], Yt[sub], At[sub]
    out = dict(support=[], noacc=[], concentration=[])
    for n in (50, 100, 200):
        for kind in ("qk", "rbf"):
            t0 = time.time()
            gp = ResidualGP(kind, n_support=n).fit(Xtr, Ytr)
            r = evaluate(gp, Xt, Yt, At)
            r.update(kind=kind, n_support=n, fit_s=time.time() - t0)
            out["support"].append(r)
            print(json.dumps(r), flush=True)
    # base-acceleration ablation at the deployed support size class
    Xn, Xtn = Xtr.copy(), Xt.copy()
    Xn[:, :, :4] = 0.5; Xtn[:, :, :4] = 0.5
    for kind in ("qk", "rbf"):
        gp = ResidualGP(kind, n_support=200).fit(Xn, Ytr)
        r = evaluate(gp, Xtn, Yt, At); r.update(kind=kind, n_support=200, inputs="no base acceleration")
        out["noacc"].append(r)
        print(json.dumps(r), flush=True)
    # kernel concentration
    Z = np.random.default_rng(1).uniform(0, 1, (200, 16))
    for nq in (2, 4, 6, 8, 10, 12, 14):
        for bw in (1.0, 0.3):
            zk = ZZKernel(nq, reps=2, bandwidth=np.full(nq, bw))
            S = zk.states(Z[:, :nq])
            K = np.abs(S.conj() @ S.T) ** 2
            off = K[~np.eye(len(K), dtype=bool)]
            out["concentration"].append(dict(qubits=nq, bandwidth=bw, mean=float(off.mean()), var=float(off.var())))
            print(nq, bw, f"mean {off.mean():.4f} var {off.var():.2e}", flush=True)
    with open(ROOT / "results" / "e4.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    extra() if len(sys.argv) > 1 and sys.argv[1] == "extra" else main()
