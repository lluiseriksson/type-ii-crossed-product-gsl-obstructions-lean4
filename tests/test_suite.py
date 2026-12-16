"""Layer 2 comprehensive pytest -W error verification suite for Cycle #103 (Front F3B)."""
import json
from math import comb, gamma as gamma_fn
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import eigh, expm

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_PATH = REPO_ROOT / "certificates" / "f3b_certificates.json"
TEX_PATH = REPO_ROOT / "paper" / "main.tex"


def phi_kernel(a: float, b: float) -> float:
    if a <= 1e-300 or b <= 1e-300:
        return 0.0
    if abs(a - b) <= 1e-12 * max(a, b):
        return 0.5 * (a + b)
    return float(a * b * np.log(a / b) / (a - b))


def rel_entropy(rho: np.ndarray, sigma: np.ndarray) -> float:
    wr, vr = eigh(0.5 * (rho + rho.conj().T))
    ws, vs = eigh(0.5 * (sigma + sigma.conj().T))
    log_s = (vs * np.log(np.maximum(ws, 1e-300))) @ vs.conj().T
    val = 0.0
    for lam, vec in zip(wr, vr.T):
        if lam > 1e-15:
            val += float(lam * (np.log(lam) - np.real(vec.conj() @ log_s @ vec)))
    return float(val)


def D_dS_matrix(rho: np.ndarray, sigma: np.ndarray) -> float:
    r, V = eigh(0.5 * (sigma + sigma.conj().T))
    idx = np.argsort(r)[::-1]
    r = r[idx]
    V = V[:, idx]
    rho_b = V.conj().T @ rho @ V
    inv_sqrt = 1.0 / np.sqrt(r)
    A = (inv_sqrt[:, None] * rho_b) * inv_sqrt[None, :]
    A = 0.5 * (A + A.conj().T)
    d = len(r)
    val = 0.0
    for k in range(d):
        r_next = float(r[k + 1]) if k + 1 < d else 0.0
        w = float(r[k]) - r_next
        if w <= 1e-15:
            continue
        ev = np.linalg.eigvalsh(A[: k + 1, : k + 1])
        ev = ev[ev > 1e-15]
        val += w * float(np.sum(ev * np.log(ev)))
    return float(val)


def ptrace_B(M: np.ndarray, dA: int, dB: int) -> np.ndarray:
    out = np.zeros((dA, dA), dtype=complex)
    for a in range(dA):
        for ap in range(dA):
            for b in range(dB):
                out[a, ap] += M[a * dB + b, ap * dB + b]
    return out


def continuous_R_fiber_entropy(
    rho: np.ndarray,
    H: np.ndarray,
    g_func,
    beta: float = 1.0,
    q0: float = 0.0,
    y_max: float = 40.0,
) -> float:
    """Direct continuous-R fiber quadrature of S_{II_1}^{(q0)}(Phi_hat_g) from Theorem 2(a)."""
    E, V = eigh(0.5 * (H + H.conj().T))
    rho_b = V.conj().T @ rho @ V
    Z = float(np.sum(np.exp(-beta * E)))

    def integrand(y: float) -> float:
        w_y = beta * np.exp(beta * q0) * np.exp(-beta * y) / Z
        g_vals = np.array([g_func(y - float(e)) for e in E], dtype=complex)
        if np.all(np.abs(g_vals) < 1e-150):
            return 0.0
        M = (g_vals[:, None] * rho_b) * g_vals.conj()[None, :] / w_y
        M = 0.5 * (M + M.conj().T)
        ev = np.linalg.eigvalsh(M)
        ev = ev[ev > 1e-15]
        return float(-w_y * np.sum(ev * np.log(ev)))

    pts = sorted(set([q0 + float(e) for e in E]))
    total = 0.0
    edges = pts + [y_max]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a <= 1e-12:
            continue
        val, _ = quad(integrand, a, b, limit=200, epsabs=1e-10, epsrel=1e-10)
        total += float(val)
    return float(total)


def f_g_integral(t: float, p_func, beta: float = 1.0, q_lo: float = 0.0, q_hi: float = np.inf) -> float:
    om = np.log(t) / beta
    lo = max(q_lo, q_lo + om)
    val, _ = quad(
        lambda y: phi_kernel(p_func(y), p_func(y - om) / t),
        lo,
        q_hi,
        limit=300,
        epsabs=1e-11,
        epsrel=1e-11,
    )
    return float(1.0 / val)


# ---- Layer 1 & 2 Audit Tests ----

def test_01_layer1_ast_and_zero_float_exec():
    r1 = subprocess.run(
        [sys.executable, "src/ast_audit.py", "src/verify_zero_float.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "(0, 0, 0)" in r1.stdout
    subprocess.run(
        [sys.executable, "-O", "src/verify_zero_float.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_02_layer2_certificates_exist_and_tight():
    certs = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    assert certs["iv_dps"] == 85
    w1 = certs["witnesses"]["witness1"]
    w2 = certs["witnesses"]["witness2"]
    assert float(w1["Delta_S_sep"]["hi"]) < 0.0
    assert float(w2["Delta_S_sep"]["hi"]) < 0.0
    assert w1["Delta_S_sep"]["width_le"] < 1e-80
    assert w2["Delta_S_sep"]["width_le"] < 1e-80
    assert certs["many_body_restoration"]["exact_sign_flip_n"] == 6
    assert certs["many_body_restoration"]["universal_hayashi_pinching_n"] == 25


# ---- Theorem 1 Tests: Nested Sandwich & Bandwidth Blindness ----

def test_03_thm1_bandwidth_blindness_exact_zero():
    """Bandlimited box clock on [0, 1] with modular gap Omega = 1.5 > 1.0 gives exact Delta S_GSL = 0."""
    lam = 1.0
    omega = 1.5
    H = np.diag([0.0, omega])
    v = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    rho0 = np.outer(v, v.conj())
    rho1 = np.diag(np.diag(rho0))  # E_1(rho0) = pinching in H-eigenbasis

    def g_box(q: float) -> float:
        return 1.0 / np.sqrt(lam) if 0.0 <= q <= lam else 0.0

    # Integrate over [0, lam + omega] split at 0, lam, omega, omega+lam
    def S_box(rho):
        Z = 1.0 + np.exp(-omega)
        pts = [0.0, lam, omega, omega + lam]
        tot = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            def fn(y):
                wy = np.exp(-y) / Z
                gv = np.array([g_box(y), g_box(y - omega)], dtype=complex)
                if np.all(gv == 0):
                    return 0.0
                M = (gv[:, None] * rho) * gv.conj()[None, :] / wy
                ev = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
                ev = ev[ev > 1e-15]
                return float(-wy * np.sum(ev * np.log(ev)))
            val, _ = quad(fn, a, b, limit=200, epsabs=1e-11, epsrel=1e-11)
            tot += val
        return tot

    S0 = S_box(rho0)
    S1 = S_box(rho1)
    assert abs(S1 - S0) < 1e-11
    # Bare QFT GSL is strictly log(2)!
    psi = np.diag([1.0, np.exp(-omega)]) / (1.0 + np.exp(-omega))
    dS_qft = rel_entropy(rho0, psi) - rel_entropy(rho1, psi)
    assert abs(dS_qft - np.log(2.0)) < 1e-12


def test_04_thm1_nested_sandwich_gamma3_clock():
    """Verify Delta S^rel(Phi * p_T) <= Delta S_GSL <= Delta S^rel(Phi) for Gamma(3, 1) clock."""
    omega = 1.2
    beta = 1.0
    H = np.diag([0.0, omega])
    psi = expm(-beta * H) / np.trace(expm(-beta * H))
    v = np.array([np.sqrt(0.3), np.sqrt(0.7)], dtype=complex)
    rho0 = np.outer(v, v.conj())
    rho1 = np.diag(np.diag(rho0))

    # Gamma(3, 1) clock: |g(q)|^2 = (1/2) q^2 e^{-q} on q >= 0, so g(q) = (1/sqrt(2)) q e^{-q/2}
    def g_gam3(q: float) -> float:
        return (q * np.exp(-0.5 * q) / np.sqrt(2.0)) if q > 0.0 else 0.0

    S0 = continuous_R_fiber_entropy(rho0, H, g_gam3, beta=beta, q0=0.0, y_max=45.0)
    S1 = continuous_R_fiber_entropy(rho1, H, g_gam3, beta=beta, q0=0.0, y_max=45.0)
    dS_gsl = S1 - S0

    # Time-smeared characteristic function p_hat_T(omega) = int_0^inf g(q) g(q+omega) dq
    p_hat, _ = quad(lambda q: g_gam3(q) * g_gam3(q + omega), 0.0, 50.0, epsabs=1e-12, epsrel=1e-12)
    rho_smear = rho0.copy()
    rho_smear[0, 1] *= p_hat
    rho_smear[1, 0] *= p_hat

    lb = rel_entropy(rho_smear, psi) - rel_entropy(rho1, psi)
    ub = rel_entropy(rho0, psi) - rel_entropy(rho1, psi)
    assert lb < dS_gsl < ub


# ---- Theorem 2 Tests: Continuous-R Fiber Decomposition & Layer-Cake Divergence ----

@pytest.mark.parametrize("d", [2, 3, 4])
def test_05_thm2_fiber_quadrature_matches_layer_cake(d: int):
    rng = np.random.default_rng(100 + d)
    E = np.sort(rng.uniform(0.0, 2.5, size=d))
    H = np.diag(E)
    beta = 1.0
    sigma = np.diag(np.exp(-beta * E))
    sigma /= np.trace(sigma)

    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = X @ X.conj().T
    rho /= np.trace(rho)

    def g1(q: float) -> float:
        return float(np.sqrt(beta) * np.exp(-0.5 * beta * q)) if q >= 0.0 else 0.0

    S_quad = continuous_R_fiber_entropy(rho, H, g1, beta=beta, q0=0.0, y_max=50.0)
    dds = D_dS_matrix(rho, sigma)
    assert abs((-S_quad) - dds) < 1e-8


def test_06_thm2_degeneracy_and_unitary_invariance():
    sigma = np.diag([0.4, 0.4, 0.1, 0.1]).astype(complex)
    rng = np.random.default_rng(77)
    X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = X @ X.conj().T
    rho /= np.trace(rho)

    # Rotate inside degenerate 2x2 blocks of sigma
    th1, th2 = 0.73, 1.41
    U1 = np.array([[np.cos(th1), -np.sin(th1)], [np.sin(th1), np.cos(th1)]], dtype=complex)
    U2 = np.array([[np.cos(th2), -np.sin(th2)], [np.sin(th2), np.cos(th2)]], dtype=complex)
    U_blk = np.block([[U1, np.zeros((2, 2))], [np.zeros((2, 2)), U2]])
    assert np.allclose(U_blk @ sigma @ U_blk.conj().T, sigma)
    assert abs(D_dS_matrix(rho, sigma) - D_dS_matrix(U_blk @ rho @ U_blk.conj().T, sigma)) < 1e-13

    # Full random unitary invariance
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    assert abs(D_dS_matrix(rho, sigma) - D_dS_matrix(Q @ rho @ Q.conj().T, Q @ sigma @ Q.conj().T)) < 1e-12


@pytest.mark.parametrize("m", [2, 3, 4])
def test_07_thm2_exact_ancilla_invariance(m: int):
    rng = np.random.default_rng(200 + m)
    sigma = np.diag([0.7, 0.2, 0.1]).astype(complex)
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = X @ X.conj().T
    rho /= np.trace(rho)

    Y = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
    tau = Y @ Y.conj().T + 0.2 * np.eye(m)
    tau /= np.trace(tau)

    d_base = D_dS_matrix(rho, sigma)
    d_tens = D_dS_matrix(np.kron(rho, tau), np.kron(sigma, tau))
    assert abs(d_base - d_tens) < 1e-12


def test_08_thm2_pure_state_convolution_law():
    """Verify Delta_CLPW(|psi><psi|, g) = h(p_H * |g|^2) - h(|g|^2) for Gamma(3, 1) clock."""
    E = np.array([0.0, 0.9, 2.1])
    H = np.diag(E)
    sigma = np.diag(np.exp(-E))
    sigma /= np.trace(sigma)
    v = np.array([np.sqrt(0.25), np.sqrt(0.45), np.sqrt(0.30)], dtype=complex)
    rho = np.outer(v, v.conj())

    def g_gam3(q: float) -> float:
        return (q * np.exp(-0.5 * q) / np.sqrt(2.0)) if q > 0.0 else 0.0

    def p_gam3(q: float) -> float:
        return 0.5 * q * q * np.exp(-q) if q > 0.0 else 0.0

    S_ii1 = continuous_R_fiber_entropy(rho, H, g_gam3, beta=1.0, q0=0.0, y_max=45.0)
    # D_KL(Gamma(3,1) || Exp(1)) = int p log(p / e^{-q}) dq = -h(p) + E[q] = -h(p) + 3
    h_g, _ = quad(lambda q: -p_gam3(q) * np.log(p_gam3(q)) if p_gam3(q) > 1e-300 else 0.0, 0.0, 50.0, epsabs=1e-11)
    dkl_clock = -h_g + 3.0
    delta_clpw = S_ii1 + rel_entropy(rho, sigma) + dkl_clock

    def p_tot(y: float) -> float:
        return float(sum(abs(v[i]) ** 2 * p_gam3(y - E[i]) for i in range(3)))

    h_tot, _ = quad(lambda y: -p_tot(y) * np.log(p_tot(y)) if p_tot(y) > 1e-300 else 0.0, 0.0, 55.0, points=list(E), epsabs=1e-10)
    assert abs(delta_clpw - (h_tot - h_g)) < 1e-7


def test_09_thm2_two_level_sandwich_and_asymmetry():
    certs = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    rows = certs["two_level_sandwich"]["cases"]
    # Verify u=1/4, p=1/10 vs p=9/10 have equal UB and LB, but strictly asymmetric exact GSL!
    r_10, r_90 = rows[3], rows[4]
    assert abs(float(r_10["Delta_S_rel_QFT_UB"]["mid_15"]) - float(r_90["Delta_S_rel_QFT_UB"]["mid_15"])) < 1e-14
    assert abs(float(r_10["Delta_S_rel_smeared_LB"]["mid_15"]) - float(r_90["Delta_S_rel_smeared_LB"]["mid_15"])) < 1e-14
    assert float(r_10["Delta_S_GSL_exact"]["lo"]) > 1.7 * float(r_90["Delta_S_GSL_exact"]["hi"])
    # Verify asymptotic enhancement ratio grows with beta*Omega = log(1/u)
    assert float(rows[2]["enhancement_ratio_exact_over_LB"]["lo"]) > float(rows[1]["enhancement_ratio_exact_over_LB"]["hi"])
    assert float(rows[1]["enhancement_ratio_exact_over_LB"]["lo"]) > float(rows[0]["enhancement_ratio_exact_over_LB"]["hi"])


# ---- Theorem 3 Tests: Crossed-Product Petz Metric & Universal Obstructions ----

@pytest.mark.parametrize("alpha", [0.4, 0.75, 1.0, 1.5, 2.5])
def test_10_thm3_exponential_clock_closed_form(alpha: float):
    def p_exp(q: float) -> float:
        return alpha * np.exp(-alpha * q) if q >= 0.0 else 0.0

    for t in [1.5, 3.0, 8.0, 20.0]:
        f_num = f_g_integral(t, p_exp, beta=1.0, q_lo=0.0)
        if abs(alpha - 1.0) < 1e-12:
            f_exact = t
        else:
            f_exact = (t - t ** alpha) / ((1.0 - alpha) * np.log(t))
        assert abs(f_num - f_exact) < 1e-9


def test_11_thm3_hessian_matches_metric_formula():
    """Verify direct second finite difference of D_g(sigma + eps X || sigma) matches Theorem 3(a)."""
    r1, r2 = 0.75, 0.25
    t = r1 / r2
    sigma = np.diag([r1, r2]).astype(complex)
    H = np.diag([0.0, np.log(t)])
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    eps = 1e-4

    # Test 1: Empty de Sitter clock g_1 -> f(t) = t -> g_dS(X,X) = 2/(r2*t) = 2/r1
    d_p = D_dS_matrix(sigma + eps * X, sigma)
    d_m = D_dS_matrix(sigma - eps * X, sigma)
    hess_num = (d_p + d_m) / (eps * eps)
    assert abs(hess_num - 2.0 / r1) < 1e-6

    # Test 2: Gamma(3, 1) clock via continuous-R fiber quadrature
    def g_gam3(q: float) -> float:
        return (q * np.exp(-0.5 * q) / np.sqrt(2.0)) if q > 0.0 else 0.0

    def p_gam3(q: float) -> float:
        return 0.5 * q * q * np.exp(-q) if q > 0.0 else 0.0

    eps2 = 5e-3
    S_0 = continuous_R_fiber_entropy(sigma, H, g_gam3, y_max=45.0)
    S_p = continuous_R_fiber_entropy(sigma + eps2 * X, H, g_gam3, y_max=45.0)
    S_m = continuous_R_fiber_entropy(sigma - eps2 * X, H, g_gam3, y_max=45.0)
    hess_gam3 = -(S_p - 2.0 * S_0 + S_m) / (eps2 * eps2)
    f_val = f_g_integral(t, p_gam3, beta=1.0, q_lo=0.0)
    pred = 2.0 / (r2 * f_val)
    assert abs(hess_gam3 - pred) < 1e-4


def test_12_thm3_universal_phi_pointwise_bound():
    rng = np.random.default_rng(314)
    a_vals = np.exp(rng.uniform(-10.0, 10.0, size=5000))
    b_vals = np.exp(rng.uniform(-10.0, 10.0, size=5000))
    for a, b in zip(a_vals, b_vals):
        lhs = phi_kernel(float(a), float(b))
        rhs = 0.5 * (a + b) - ((a - b) ** 2) / (3.0 * (a + b))
        assert lhs <= rhs + 1e-12 * (a + b)


@pytest.mark.parametrize("sig", [0.5, 1.0, np.sqrt(2.0), 2.0, 4.0])
def test_13_thm3_gaussian_fisher_curvature_exact(sig: float):
    def p_gauss(q: float) -> float:
        return float(np.exp(-0.5 * (q / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig))

    h = 2e-3
    fp = f_g_integral(1.0 + h, p_gauss, q_lo=-np.inf)
    f0 = f_g_integral(1.0, p_gauss, q_lo=-np.inf)
    fm = f_g_integral(1.0 - h, p_gauss, q_lo=-np.inf)
    f2_num = (fp - 2.0 * f0 + fm) / (h * h)
    f2_pred = -1.0 / 6.0 + 1.0 / (3.0 * sig * sig)
    assert abs(f2_num - f2_pred) < 1e-4


@pytest.mark.parametrize("alpha,gam", [(3.0, 1.0), (4.0, 1.0), (5.0, 1.0), (5.0, 0.5)])
def test_14_thm3_gamma_fisher_curvature_exact(alpha: float, gam: float):
    def p_gam(q: float) -> float:
        return float((gam ** alpha / gamma_fn(alpha)) * (q ** (alpha - 1.0)) * np.exp(-gam * q)) if q > 0.0 else 0.0

    h = 1e-3
    fp = f_g_integral(1.0 + h, p_gam, q_lo=0.0)
    f0 = f_g_integral(1.0, p_gam, q_lo=0.0)
    fm = f_g_integral(1.0 - h, p_gam, q_lo=0.0)
    f2_num = (fp - 2.0 * f0 + fm) / (h * h)
    I_F = (gam * gam) / (alpha - 2.0)
    f2_pred = -1.0 / 6.0 + I_F / 3.0
    assert abs(f2_num - f2_pred) < 5e-4


def test_15_thm3_superthermal_tail_blowup():
    """Verify f_g(t) > (t+1)/2 at large t for broad Gaussian (sig=2 > sqrt(2)) and Gamma(3, 1.5)."""
    # Broad Gaussian has f''(1) < 0 near t=1, yet STILL breaks Petz ceiling at large t!
    def p_g2(q: float) -> float:
        return float(np.exp(-0.5 * (q / 2.0) ** 2) / (np.sqrt(2.0 * np.pi) * 2.0))

    assert f_g_integral(2.0, p_g2, q_lo=-np.inf) < 1.5  # below (t+1)/2 near t=1
    assert f_g_integral(1e6, p_g2, q_lo=-np.inf) > 0.5 * (1e6 + 1.0)  # blows up past (t+1)/2!

    # Gamma(3, 1.5) has gamma=1.5 > beta=1 -> finite MGF -> blows up past (t+1)/2
    def p_gam(q: float) -> float:
        return float((1.5 ** 3 / 2.0) * (q ** 2) * np.exp(-1.5 * q)) if q > 0.0 else 0.0

    assert f_g_integral(100.0, p_gam, q_lo=0.0) > 50.5


def test_16_thm3_pythagorean_cnot_and_joint_convexity_witnesses():
    certs = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    w1_mid = float(certs["witnesses"]["witness1"]["Delta_S_sep"]["mid_15"])
    w2_mid = float(certs["witnesses"]["witness2"]["Delta_S_sep"]["mid_15"])

    # Witness 1 (2x2 pinching)
    sig1 = np.diag([0.8, 0.2]).astype(complex)
    rho1 = np.array([[0.8, 0.4], [0.4, 0.2]], dtype=complex)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    sig1_m = np.diag(np.diag(H @ sig1 @ H))
    rho1_m = np.diag(np.diag(H @ rho1 @ H))
    assert abs((D_dS_matrix(rho1, sig1) - D_dS_matrix(rho1_m, sig1_m)) - w1_mid) < 1e-13

    # 3-4-5 Pythagorean 4x4 -> 2x2 partial trace
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sig_AB = 0.25 * (np.eye(4, dtype=complex) + 0.6 * np.kron(sz, sx))
    rho_AB = 0.25 * (np.eye(4, dtype=complex) + 0.8 * np.kron(sx, I2) + 0.6 * np.kron(sz, sx))
    sig_A = ptrace_B(sig_AB, 2, 2)
    rho_A = ptrace_B(rho_AB, 2, 2)
    assert abs((D_dS_matrix(rho_AB, sig_AB) - D_dS_matrix(rho_A, sig_A)) - w1_mid) < 1e-13

    # Joint convexity failure
    sig2 = np.diag([0.2, 0.8]).astype(complex)
    rho2 = np.array([[0.2, 0.4], [0.4, 0.8]], dtype=complex)
    jc_diff = 0.5 * D_dS_matrix(rho1, sig1) + 0.5 * D_dS_matrix(rho2, sig2) - D_dS_matrix(0.5 * (rho1 + rho2), 0.5 * (sig1 + sig2))
    assert abs(jc_diff - w1_mid) < 1e-13

    # Witness 2 (9/10, 1/10, 3/10)
    sig_w2 = np.diag([0.9, 0.1]).astype(complex)
    rho_w2 = np.array([[0.9, 0.3], [0.3, 0.1]], dtype=complex)
    sig_w2m = np.diag(np.diag(H @ sig_w2 @ H))
    rho_w2m = np.diag(np.diag(H @ rho_w2 @ H))
    assert abs((D_dS_matrix(rho_w2, sig_w2) - D_dS_matrix(rho_w2m, sig_w2m)) - w2_mid) < 1e-13

    # Witness 3 faithful (4/5, 1/5, 3/10)
    w3_mid = float(certs["witnesses"]["witness3_faithful"]["Delta_S_sep"]["mid_15"])
    rho_w3 = np.array([[0.8, 0.3], [0.3, 0.2]], dtype=complex)
    assert np.linalg.eigvalsh(rho_w3)[0] > 0.05  # strictly faithful interior state!
    rho_w3m = np.diag(np.diag(H @ rho_w3 @ H))
    assert abs((D_dS_matrix(rho_w3, sig1) - D_dS_matrix(rho_w3m, sig1_m)) - w3_mid) < 1e-13

    # Corrected small-eps limit in Theorem 3(d): ratio -> 1 / (2 r_1) = (t+1)/(2t)
    for r1 in [0.8, 0.9, 0.7]:
        r2 = 1.0 - r1
        eps = 1e-4
        sig_e = np.diag([r1, r2]).astype(complex)
        rho_e = np.array([[r1, eps], [eps, r2]], dtype=complex)
        sig_em = np.diag(np.diag(H @ sig_e @ H))
        rho_em = np.diag(np.diag(H @ rho_e @ H))
        ratio = D_dS_matrix(rho_e, sig_e) / D_dS_matrix(rho_em, sig_em)
        assert abs(ratio - 1.0 / (2.0 * r1)) < 1e-5


def test_21_thm2_gumbel_universal_bound_and_sharp_attainment():
    """Verify Theorem 2(c): first-moment identity, pure-state Gumbel fidelity floor,
    general mixed-state rho-eigenbasis pinching floor, and Gamma(2,1) DFT attainment of 1-log(2)."""
    from scipy.special import gammaincinv

    gumbel = 1.0 - np.log(2.0)
    rng = np.random.default_rng(2027)
    for d in [2, 3, 4]:
        for trial in range(40):
            E = np.sort(rng.uniform(0.0, 6.0, size=d))
            r = np.exp(-E)
            r /= r.sum()
            sigma = np.diag(r).astype(complex)
            if trial < 20:
                v = rng.normal(size=d) + 1j * rng.normal(size=d)
                v /= np.linalg.norm(v)
                rho = np.outer(v, v.conj())
                # Pure-state Gumbel fidelity floor
                F2 = float(np.real(np.trace(rho @ sigma)))
                assert D_dS_matrix(rho, sigma) >= -np.log(F2) - gumbel - 1e-11
            else:
                X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                rho = X @ X.conj().T + 0.02 * np.eye(d)
                rho /= np.trace(rho)
            # General mixed-state rho-eigenbasis pinching floor
            ev_r, U_r = eigh(0.5 * (rho + rho.conj().T))
            sig_pinch = np.diag(np.real(np.diag(U_r.conj().T @ sigma @ U_r)))
            rho_pinch = np.diag(np.maximum(ev_r, 0.0))
            assert D_dS_matrix(rho, sigma) >= rel_entropy(rho_pinch, sig_pinch) - gumbel - 1e-11

    # Sharp attainment by Gamma(2,1) quantile DFT witness up to d=2048
    prev_gap = 0.0
    for d in [4, 16, 64, 512, 2048]:
        qs = (np.arange(1, d + 1) - 0.5) / d
        u = gammaincinv(2.0, qs)
        r = np.sort(u)[::-1]
        r /= r.sum()
        p = np.ones(d) / d
        S = np.cumsum(p / r)
        rn = np.append(r[1:], 0.0)
        d0 = float(np.sum((r - rn) * S * np.log(S)))
        gap = np.log(d) - d0
        assert prev_gap < gap < gumbel
        prev_gap = gap
    assert abs(prev_gap - gumbel) < 3e-5


def test_22_thm4_corrected_pinsker_fidelity_and_quadratic_holevo():
    """Verify Theorem 4(a) independent Pinsker (1/2) & fidelity-FvdG (1/4) floors,
    and Theorem 4(b) explicit quadratic Holevo bound (1/2) sigma_T^2 ||[H,rho]||_2 ||[H,log rho]||_2."""
    rng = np.random.default_rng(606)
    for _ in range(40):
        X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        rho = X @ X.conj().T + 0.05 * np.eye(3)
        rho /= np.trace(rho)
        rho_e1 = np.diag(np.diag(rho))
        dS = rel_entropy(rho, rho_e1)
        tr_dist = float(np.sum(np.linalg.svd(rho - rho_e1, compute_uv=False)))
        # Fidelity F(rho, rho_e1)
        ws, vs = eigh(rho_e1)
        sh = (vs * np.sqrt(np.maximum(ws, 0.0))) @ vs.conj().T
        F = float(np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (sh @ rho @ sh + (sh @ rho @ sh).conj().T)), 0.0))))
        neg2logF = -2.0 * np.log(min(max(F, 1e-300), 1.0))
        assert dS >= 0.5 * tr_dist * tr_dist - 1e-12
        assert dS >= neg2logF - 1e-12
        assert neg2logF >= 0.25 * tr_dist * tr_dist - 1e-12

    # Explicit quadratic Holevo bound (Theorem 4(b)) for Gaussian time-smearing p_T(t) ~ N(0, sig_T^2)
    H = np.diag([0.0, 0.7, 1.9])
    psi = expm(-H)
    psi /= np.trace(psi)
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = X @ X.conj().T + 0.2 * np.eye(3)
    rho /= np.trace(rho)
    wr, vr = eigh(rho)
    log_rho = (vr * np.log(wr)) @ vr.conj().T
    c1 = np.linalg.norm(H @ rho - rho @ H, "fro")
    c2 = np.linalg.norm(H @ log_rho - log_rho @ H, "fro")
    for sig_T in [0.05, 0.2, 0.5]:
        # p_hat_T(omega) = exp(-0.5 * sig_T^2 * omega^2)
        E_diff = np.subtract.outer(np.diag(H), np.diag(H))
        rho_sm = rho * np.exp(-0.5 * (sig_T ** 2) * (E_diff ** 2))
        chi = rel_entropy(rho, psi) - rel_entropy(rho_sm, psi)
        assert chi <= 0.5 * (sig_T ** 2) * c1 * c2 + 1e-12


# ---- Theorem 4 Tests: Recovery Floors, Violation Cap, & Many-Body Restoration ----

def test_17_thm4_observable_fluctuation_floors():
    rng = np.random.default_rng(404)
    for _ in range(30):
        # Nested inclusion: M_1 = diag(M_3) subset M_3 with trace expectation E_1(X) = diag(X)
        X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        rho = X @ X.conj().T + 0.05 * np.eye(3)
        rho /= np.trace(rho)
        rho_e1 = np.diag(np.diag(rho))
        dS_gsl = rel_entropy(rho, rho_e1)

        # Bounded self-adjoint observable A with spectrum in [a, b]
        B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        A = 0.5 * (B + B.conj().T)
        evA = np.linalg.eigvalsh(A)
        a, b = float(evA[0]) - 0.1, float(evA[-1]) + 0.1
        m0 = float(np.real(np.trace(rho @ A)))
        m1 = float(np.real(np.trace(rho_e1 @ A)))
        x = (m0 - a) / (b - a)
        y = (m1 - a) / (b - a)
        kl = x * np.log(x / y) + (1.0 - x) * np.log((1.0 - x) / (1.0 - y))
        hoeff = 2.0 * ((m0 - m1) ** 2) / ((b - a) ** 2)
        assert hoeff <= kl + 1e-12
        assert kl <= dS_gsl + 1e-12


def test_18_thm4_separate_dressing_violation_cap():
    rng = np.random.default_rng(505)
    for _ in range(50):
        X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        sigma = expm(-0.4 * (X + X.conj().T))
        sigma /= np.trace(sigma)
        Y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = Y @ Y.conj().T + 0.02 * np.eye(4)
        rho /= np.trace(rho)

        sigmaA = ptrace_B(sigma, 2, 2)
        rhoA = ptrace_B(rho, 2, 2)
        dS_sep = D_dS_matrix(rho, sigma) - D_dS_matrix(rhoA, sigmaA)

        # Compute exact rho * p_{T,1} in eigenbasis of sigma (characteristic function e^{-|E_i-E_j|/2} = sqrt(min(r_i,r_j)/max(r_i,r_j)))
        r, V = eigh(sigma)
        rho_b = V.conj().T @ rho @ V
        damp = np.sqrt(np.minimum.outer(r, r) / np.maximum.outer(r, r))
        rho_smear = V @ (rho_b * damp) @ V.conj().T
        chi_mod_0 = rel_entropy(rho, sigma) - rel_entropy(rho_smear, sigma)
        dS_qft = rel_entropy(rho, sigma) - rel_entropy(rhoA, sigmaA)

        assert dS_sep >= dS_qft - chi_mod_0 - 1e-10
        assert dS_sep >= -chi_mod_0 - 1e-10


def test_19_thm4_many_body_exact_matrix_matches_closed_form_and_sign_flip():
    certs = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    table = {row["n"]: row for row in certs["many_body_restoration"]["table"]}

    sig1 = np.diag([0.8, 0.2]).astype(complex)
    rho1 = np.array([[0.8, 0.4], [0.4, 0.2]], dtype=complex)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    sig1_m = np.diag(np.diag(H @ sig1 @ H))
    rho1_m = np.diag(np.diag(H @ rho1 @ H))
    d1_single = rel_entropy(rho1_m, sig1_m)
    srel_single = rel_entropy(rho1, sig1)

    sig_n = sig1.copy()
    rho_n = rho1.copy()
    for n in range(1, 7):
        d0_mat = D_dS_matrix(rho_n, sig_n)
        d0_cert = float(table[n]["D_dS_M0"]["mid_15"])
        delta_cert = float(table[n]["Delta_S_sep"]["mid_15"])
        assert abs(d0_mat - d0_cert) < 1e-11
        assert abs((d0_mat - n * d1_single) - delta_cert) < 1e-11
        # Verify Hayashi equipartition bound
        assert 0.0 <= n * srel_single - d0_mat <= np.log(n + 1) + 1e-12
        if n <= 5:
            assert delta_cert < 0.0
        else:
            assert delta_cert > 0.0
        if n < 6:
            sig_n = np.kron(sig_n, sig1)
            rho_n = np.kron(rho_n, rho1)


# ---- Layer 3 & 4 Consistency Tests ----

def test_20_latex_to_json_and_hygiene_consistency():
    tex = TEX_PATH.read_text(encoding="utf-8")
    certs = json.loads(CERT_PATH.read_text(encoding="utf-8"))

    # Zero em-dashes
    assert "---" not in tex
    # Author & affiliation compliance
    assert "Lluis Eriksson" in tex
    assert r"Independent Researcher, \"Ostersund, Sweden" in tex
    assert "editor@airr.science" in tex
    assert "Barcelona" not in tex
    assert "0009-0006-7494-9040" not in tex

    # Exact integer ratios and Gumbel constant in paper match certificates
    assert "156{,}250{,}000" in tex
    assert "387{,}420{,}489" in tex
    assert "3{,}125" in tex
    assert "4{,}096" in tex
    assert "7^7" in tex
    assert "0.306852819440" in tex

    # Check every table entry in Table 2 (many-body) against f3b_certificates.json
    for row in certs["many_body_restoration"]["table"]:
        if row["n"] in (1, 2, 3, 4, 5, 6, 7, 8, 24, 25):
            val = float(row["Delta_S_sep"]["mid_15"])
            s12 = f"{abs(val):.12f}"
            assert s12 in tex, f"Missing many-body Delta_S_sep({row['n']})={s12} in main.tex"

    # Check every Lean module mentioned in main.tex and every key Lean theorem exists & is audited
    lean_src = "\n".join(
        p.read_text(encoding="utf-8") for p in (REPO_ROOT / "lean" / "F3B").glob("*.lean")
    )
    audit_src = (REPO_ROOT / "lean" / "AuditAxioms.lean").read_text(encoding="utf-8")
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    for mod in ["F3B.PhiInequality", "F3B.DeSitterWitnesses", "F3B.PinchingRestoration", "AuditAxioms.lean"]:
        assert mod in tex
    for name in [
        "pow9_ge_8k_plus_1",
        "pow9_gt_8k_plus_1",
        "hadamard_metric_violation_iff",
        "desitter_max_exceeds_arithmetic",
        "gamma_critical_alpha_eq_4",
        "sigmaAB_unitary_eq_pauli",
        "rhoAB_unitary_eq_pauli",
        "witness1_gsl_violation_int",
        "witness2_gsl_violation_int",
        "witness3_faithful_gsl_violation_int",
        "staircase_telescoping_sum",
        "binom_le_pow",
        "sum_binom_eq_pow2",
    ]:
        assert f"theorem {name}" in lean_src
        assert f".{name}" in audit_src
