import numpy as np
from qhome.qaoa_xy import OneHotQUBO, QAOASim, qiskit_circuit, lp_warm_start


def random_problem(seed=0, sizes=(3, 2, 4), nfree=1):
    rng = np.random.default_rng(seed)
    groups, k = [], 0
    for s in sizes:
        groups.append(list(range(k, k + s))); k += s
    free = list(range(k, k + nfree)); n = k + nfree
    h = rng.normal(size=n); J = np.triu(rng.normal(size=(n, n)), 1)
    return OneHotQUBO(n, groups, free, h, J, 0.3)


def _compare(prob, warm, p=2):
    from qiskit.quantum_info import Statevector
    sim = QAOASim(prob, *(warm if warm else (None, None)))
    g, b = np.array([0.4, 0.7])[:p], np.array([0.3, 0.9])[:p]
    psi = sim.state(g, b)
    qc, gam, bet = qiskit_circuit(prob, p, warm, measure=False)
    qc = qc.assign_parameters({**{gam[i]: g[i] for i in range(p)}, **{bet[i]: b[i] for i in range(p)}})
    sv = Statevector(qc).data
    _, X = prob.subspace()
    idx = (X.astype(int) * (1 << np.arange(prob.n))).sum(1)
    assert np.allclose(np.sum(np.abs(sv[idx]) ** 2), 1.0, atol=1e-9)   # never leaves the one-hot subspace
    assert np.allclose(sv[idx], psi, atol=1e-9)


def test_subspace_sim_matches_qiskit_uniform():
    _compare(random_problem(0), None)


def test_subspace_sim_matches_qiskit_warm():
    prob = random_problem(1, sizes=(4, 3), nfree=2)
    _compare(prob, lp_warm_start(prob))


def test_ising_form_matches_energy():
    prob = random_problem(2)
    _, X = prob.subspace()
    c0, hz, Jz = prob.pauli_terms()
    Z = 1 - 2 * X.astype(float)
    E2 = c0 + Z @ hz + np.einsum("bi,ij,bj->b", Z, Jz, Z)
    assert np.allclose(E2, prob.energies)
