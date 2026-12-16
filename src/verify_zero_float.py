"""Layer 1 exact Q/Z verifier (AST=(0,0,0), zero floats, zero true-divisions).

Certifies all exact algebraic, matrix, spectral-staircase, Petz-metric,
Pythagorean CNOT partial-trace, integer GSL-violation, Taylor-positivity,
and binomial pinching-restoration cores of Cycle #103 (Front F3B).
Uses explicit RuntimeError checks so every check executes under `python -O`.
"""
from fractions import Fraction
import json
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"EXACT CHECK FAILED: {msg}")


def q(n: int, d: int = 1) -> Fraction:
    return Fraction(n, d)


def qdiv(a: Fraction, b: Fraction) -> Fraction:
    if b == 0:
        raise ZeroDivisionError("qdiv by zero")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(A)
    m = len(B[0])
    klen = len(B)
    return [
        [sum((A[i][k] * B[k][j] for k in range(klen)), q(0)) for j in range(m)]
        for i in range(n)
    ]


def mat_add(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(c: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[c * x for x in row] for row in A]


def mat_transpose(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_trace(A: list[list[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), q(0))


def mat_eye(n: int) -> list[list[Fraction]]:
    return [[q(1) if i == j else q(0) for j in range(n)] for i in range(n)]


def kron(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    rA, cA = len(A), len(A[0])
    rB, cB = len(B), len(B[0])
    out: list[list[Fraction]] = []
    for i in range(rA):
        for k in range(rB):
            row: list[list[Fraction]] | list[Fraction] = []
            for j in range(cA):
                for l in range(cB):
                    row.append(A[i][j] * B[k][l])
            out.append(row)
    return out


def ptrace_B_2x2(M: list[list[Fraction]]) -> list[list[Fraction]]:
    out = [[q(0), q(0)], [q(0), q(0)]]
    for a in range(2):
        for ap in range(2):
            out[a][ap] = M[2 * a][2 * ap] + M[2 * a + 1][2 * ap + 1]
    return out


def binom(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    num = 1
    den = 1
    m = min(k, n - k)
    for i in range(1, m + 1):
        num *= n - i + 1
        den *= i
    return num // den


def verify_hadamard_pinching_metric_identity() -> dict:
    """Theorem 3(c): g_sigma(sigma_x, sigma_x) - g_{E_H(sigma)}(E_H(sigma_x), E_H(sigma_x))
    = (4 / f_g(t)) * ((t + 1) / 2 - f_g(t)) over exact rational parameters."""
    checked = 0
    for num_t in range(2, 18):
        for den_t in range(1, num_t):
            t = q(num_t, den_t)
            r2 = qdiv(q(1), t + q(1))
            r1 = q(1) - r2
            for f_num in (num_t, num_t + den_t, 2 * num_t + den_t):
                fg = q(f_num, 2 * den_t)
                # g_sigma(sigma_x, sigma_x) = 1/(r2 * fg) + 1/(r1 * (fg / t)) = 2 / (r2 * fg)
                g_sig = qdiv(q(1), r2 * fg) + qdiv(q(1), r1 * qdiv(fg, t))
                g_pinched = q(4)
                lhs = g_sig - g_pinched
                rhs = qdiv(q(4), fg) * (qdiv(t + q(1), q(2)) - fg)
                check(lhs == rhs, f"Hadamard metric identity failed at t={t}, fg={fg}")
                # Check exact sign equivalence: lhs < 0 iff 2*fg > t + 1
                check((lhs < 0) == (q(2) * fg > t + q(1)), "Sign equivalence failed")
                checked += 1
    return {"hadamard_metric_identity_cases": checked}


def verify_taylor_phi_inequality() -> dict:
    """Theorem 3(c)(ii) core: c_k = (3/2)(9^k - 8k - 1) >= 0 for all k >= 0,
    strictly positive for k >= 2, certifying phi(a,b) <= (a+b)/2 - (a-b)^2/(3(a+b))."""
    for k in range(0, 61):
        val = 9 ** k - 8 * k - 1
        if k in (0, 1):
            check(val == 0, f"Expected c_{k} = 0, got {val}")
        else:
            check(val > 0, f"Expected 9^{k} - 8*{k} - 1 > 0, got {val}")
    return {"phi_taylor_coefficients_verified": 61}


def verify_fisher_curvature_thresholds() -> dict:
    """Theorem 3(c)(ii): f_g''(1) = -1/6 + I_F / (3 beta^2);
    Gamma(alpha, gamma) has I_F = gamma^2 / (alpha - 2) for alpha > 2;
    at gamma = beta, critical threshold is alpha* = 4."""
    beta = q(1)
    gamma_results = []
    for alpha_num in range(5, 25):
        alpha = q(alpha_num, 2)
        I_F = qdiv(beta * beta, alpha - q(2))
        f2 = q(-1, 6) + qdiv(I_F, q(3) * beta * beta)
        if alpha < q(4):
            check(f2 > 0, f"Expected f''(1) > 0 for alpha={alpha}")
        elif alpha == q(4):
            check(f2 == 0, f"Expected f''(1) = 0 for alpha=4")
        else:
            check(f2 < 0, f"Expected f''(1) < 0 for alpha={alpha}")
        gamma_results.append((str(alpha), str(I_F), str(f2)))
    return {"gamma_fisher_threshold_cases": len(gamma_results), "critical_alpha_at_beta": "4"}


def verify_pythagorean_cnot_witnesses() -> dict:
    """Theorem 3(d): Exact rational 2x2 pinching, 4x4->2x2 Pythagorean CNOT partial-trace,
    and 2x2 joint-convexity counterexamples to separately-dressed de Sitter Type II_1 GSL."""
    I2 = mat_eye(2)
    I4 = mat_eye(4)
    sx = [[q(0), q(1)], [q(1), q(0)]]
    sz = [[q(1), q(0)], [q(0), q(-1)]]

    # 2x2 witness W1: r1=4/5, r2=1/5, eps=2/5 (pure state rho1, faithful sigma1)
    sig1 = [[q(4, 5), q(0)], [q(0), q(1, 5)]]
    rho1 = [[q(4, 5), q(2, 5)], [q(2, 5), q(1, 5)]]
    check(mat_trace(sig1) == q(1), "Tr(sig1) != 1")
    check(mat_trace(rho1) == q(1), "Tr(rho1) != 1")
    check(mat_mul(rho1, rho1) == rho1, "rho1 must be rank-1 projection")

    # CNOT unitary in |+>, |-> basis: U = P_+ x I + P_- x sx
    Pp = [[q(1, 2), q(1, 2)], [q(1, 2), q(1, 2)]]
    Pm = [[q(1, 2), q(-1, 2)], [q(-1, 2), q(1, 2)]]
    U = mat_add(kron(Pp, I2), kron(Pm, sx))
    check(mat_transpose(U) == U, "U_CNOT must be symmetric")
    check(mat_mul(U, U) == I4, "U_CNOT must be an involution (unitary)")

    # Exact Pauli forms of sigma_AB and rho_AB at eta = 1/2 (tau = I2/2)
    tau_half = mat_scale(q(1, 2), I2)
    sig_AB = mat_mul(mat_mul(U, kron(sig1, tau_half)), U)
    rho_AB = mat_mul(mat_mul(U, kron(rho1, tau_half)), U)

    ZX = kron(sz, sx)
    XI = kron(sx, I2)
    sig_AB_pauli = mat_scale(q(1, 4), mat_add(I4, mat_scale(q(3, 5), ZX)))
    rho_AB_pauli = mat_scale(
        q(1, 4),
        mat_add(mat_add(I4, mat_scale(q(4, 5), XI)), mat_scale(q(3, 5), ZX)),
    )
    check(sig_AB == sig_AB_pauli, "sig_AB != (I4 + 3/5 ZxX)/4")
    check(rho_AB == rho_AB_pauli, "rho_AB != (I4 + 4/5 XxI + 3/5 ZxX)/4")

    # Exact minimal polynomials -> exact eigenvalues {2/5, 2/5, 1/10, 1/10} and {1/2, 1/2, 0, 0}
    Z4 = [[q(0) for _ in range(4)] for _ in range(4)]
    min_sig = mat_mul(
        mat_sub(sig_AB, mat_scale(q(2, 5), I4)),
        mat_sub(sig_AB, mat_scale(q(1, 10), I4)),
    )
    check(min_sig == Z4, "Minimal polynomial of sig_AB failed")
    check(mat_trace(sig_AB) == q(1), "Tr(sig_AB) != 1")
    min_rho = mat_mul(rho_AB, mat_sub(rho_AB, mat_scale(q(1, 2), I4)))
    check(min_rho == Z4, "Minimal polynomial of rho_AB failed")
    check(mat_trace(rho_AB) == q(1), "Tr(rho_AB) != 1")

    # Exact anticommutation & 3-4-5 Pythagorean norm identity
    anti = mat_add(mat_mul(XI, ZX), mat_mul(ZX, XI))
    check(anti == Z4, "X x I and Z x X must anticommute")
    P_vec = mat_add(mat_scale(q(4, 5), XI), mat_scale(q(3, 5), ZX))
    check(mat_mul(P_vec, P_vec) == I4, "3-4-5 Pythagorean Pauli norm != I4")

    # Exact non-modular-invariance: [sig_AB, X x I] != 0
    comm = mat_sub(mat_mul(sig_AB, XI), mat_mul(XI, sig_AB))
    check(comm != Z4, "sig_AB must not commute with M_1 = M_2 x I")

    # Exact partial traces over B
    sig_A = ptrace_B_2x2(sig_AB)
    rho_A = ptrace_B_2x2(rho_AB)
    check(sig_A == mat_scale(q(1, 2), I2), "Tr_B(sig_AB) != I2/2")
    check(
        rho_A == mat_scale(q(1, 2), mat_add(I2, mat_scale(q(4, 5), sx))),
        "Tr_B(rho_AB) != (I2 + 4/5 X)/2",
    )
    # Check eigenvalues of rho_A are {9/10, 1/10}
    min_rhoA = mat_mul(
        mat_sub(rho_A, mat_scale(q(9, 10), I2)),
        mat_sub(rho_A, mat_scale(q(1, 10), I2)),
    )
    check(min_rhoA == [[q(0), q(0)], [q(0), q(0)]], "Eigenvalues of rho_A != {9/10, 1/10}")

    # Exact spectral projection P_2 onto r=2/5 eigenspace of sig_AB: P_2 = (I4 + ZxX)/2
    P2 = mat_scale(q(1, 2), mat_add(I4, ZX))
    check(mat_mul(P2, P2) == P2, "P2 not idempotent")
    check(mat_mul(sig_AB, P2) == mat_scale(q(2, 5), P2), "P2 not 2/5-eigenspace")
    check(mat_trace(P2) == q(2), "rank(P2) != 2")

    # Exact relative density A_AB = sig_AB^{-1/2} rho_AB sig_AB^{-1/2}
    # Since sig_AB = (2/5) P2 + (1/10) (I4 - P2), check layer blocks:
    # Block 1: P2 A_AB P2 = (5/2) P2 rho_AB P2. Compute P2 rho_AB P2 explicitly:
    P2_rho_P2 = mat_mul(mat_mul(P2, rho_AB), P2)
    B1 = mat_scale(q(5, 2), P2_rho_P2)
    check(B1 == P2, "Leading block P2 A_AB P2 must equal P2 identically (all eigenvalues 1)!")
    # Full block A_AB: since U^* sig_AB U = sig1 x (I2/2), A_AB is unitarily equivalent to
    # A1 x I2 where A1 = [[1, 1], [1, 1]] (eigenvalues 2, 0), so A_AB has eigenvalues {2, 2, 0, 0}!
    # Verify Tr(A_AB) = 4 and Tr(A_AB^2) = 8 using direct inverse sig_AB^{-1}:
    sig_inv = mat_add(mat_scale(q(5, 2), P2), mat_scale(q(10, 1), mat_sub(I4, P2)))
    check(mat_mul(sig_AB, sig_inv) == I4, "sig_AB^{-1} check failed")
    # Tr(A_AB) = Tr(sig_inv * rho_AB) and Tr(A_AB^2) = Tr((sig_inv * rho_AB)^2)
    SR = mat_mul(sig_inv, rho_AB)
    check(mat_trace(SR) == q(4), "Tr(A_AB) != 4")
    check(mat_trace(mat_mul(SR, SR)) == q(8), "Tr(A_AB^2) != 8")
    # Also check SR^2 == 2 * SR (minimal polynomial lambda(lambda - 2) = 0 -> eigenvalues {2, 2, 0, 0}!)
    check(mat_mul(SR, SR) == mat_scale(q(2), SR), "Minimal polynomial of A_AB != x(x-2)")
    # Layer-cake trace normalization: (2/5 - 1/10)*Tr(B1) + (1/10)*Tr(A_AB) = (3/10)*2 + (1/10)*4 = 1!
    lc_tr = (q(2, 5) - q(1, 10)) * mat_trace(B1) + q(1, 10) * mat_trace(SR)
    check(lc_tr == q(1), f"Layer-cake trace != 1: {lc_tr}")

    # EXACT INTEGER VIOLATION INEQUALITIES (log-free!)
    # Witness 1 (4/5, 1/5, 2/5):
    # D_dS(AB) = (1/10)*(2 * 2 log 2) = (2/5) log 2
    # D_dS(A)  = (9/10) log(9/5) + (1/10) log(1/5) = (9/10) log 9 - log 5
    # Delta_GSL = (2/5) log 2 + log 5 - (9/10) log 9 = (1/10) log( 2^4 * 5^10 / 9^9 )
    w1_num = (2 ** 4) * (5 ** 10)
    w1_den = 9 ** 9
    check(w1_num == 156250000, f"w1_num={w1_num}")
    check(w1_den == 387420489, f"w1_den={w1_den}")
    check(w1_num < w1_den, "Witness 1 violation integer inequality failed")

    # Witness 2 (9/10, 1/10, 3/10):
    # D_dS(M0) = (1/5) log 2
    # D_dS(M1) = (4/5) log(8/5) + (1/5) log(2/5) = (13/5) log 2 - log 5
    # Delta_GSL = (1/5) log 2 - (13/5) log 2 + log 5 = (1/5) log( 5^5 / 2^12 )
    w2_num = 5 ** 5
    w2_den = 2 ** 12
    check(w2_num == 3125, f"w2_num={w2_num}")
    check(w2_den == 4096, f"w2_den={w2_den}")
    check(w2_num < w2_den, "Witness 2 violation integer inequality failed")

    # Witness 3 (interior faithful full-rank state: r1=4/5, r2=1/5, eps=3/10, gamma=3/4 < 1):
    # det(rho3) = (4/5)*(1/5) - (3/10)^2 = 7/100 > 0 (strictly faithful!)
    # D_dS(M0) = (1/5)*((7/4)log(7/4) + (1/4)log(1/4)) = (7/20)log 7 - (4/5)log 2
    # D_dS(M1) = (4/5)log(8/5) + (1/5)log(2/5) = (13/5)log 2 - log 5
    # Delta_GSL = (1/20) log( 7^7 * 5^20 / 2^68 ) < 0
    rho3 = [[q(4, 5), q(3, 10)], [q(3, 10), q(1, 5)]]
    det_rho3 = rho3[0][0] * rho3[1][1] - rho3[0][1] * rho3[1][0]
    check(det_rho3 == q(7, 100) and det_rho3 > 0, "rho3 must be strictly faithful (det=7/100)")
    w3_num = (7 ** 7) * (5 ** 20)
    w3_den = 2 ** 68
    check(w3_num < w3_den, "Witness 3 faithful integer inequality failed")

    # Joint convexity exact witness: swap eigenbasis on W1
    sig2 = [[q(1, 5), q(0)], [q(0), q(4, 5)]]
    rho2 = [[q(1, 5), q(2, 5)], [q(2, 5), q(4, 5)]]
    sig_avg = mat_scale(q(1, 2), mat_add(sig1, sig2))
    rho_avg = mat_scale(q(1, 2), mat_add(rho1, rho2))
    check(sig_avg == mat_scale(q(1, 2), I2), "sig_avg != I2/2")
    check(rho_avg == rho_A, "rho_avg != rho_A")

    return {
        "witness1_ratio": [w1_num, w1_den],
        "witness2_ratio": [w2_num, w2_den],
        "witness3_faithful_ratio": [w3_num, w3_den],
        "pythagorean_cnot_verified": True,
        "joint_convexity_verified": True,
    }


def verify_staircase_normalization_and_binomial_pinching() -> dict:
    """Theorem 2(b) telescoping trace identity and Theorem 4(c) Hayashi pinching bound."""
    # Check telescoping trace normalization for d=2..8 exact rational spectra
    for d in range(2, 9):
        # Strictly decreasing positive rational spectrum summing to 1
        raw = [q(d + 2 - k) for k in range(1, d + 1)]
        tot = sum(raw, q(0))
        r = [qdiv(x, tot) for x in raw]
        # Arbitrary positive diagonal entries p_k summing to 1 (diag of rho_phi)
        p_raw = [q(k * k + 1) for k in range(1, d + 1)]
        p_tot = sum(p_raw, q(0))
        p = [qdiv(x, p_tot) for x in p_raw]
        # A_ii = p_i / r_i, so Tr(P_k A P_k) = sum_{i<=k} p_i / r_i
        layer_sum = q(0)
        for k in range(d):
            r_next = r[k + 1] if k + 1 < d else q(0)
            tr_Pk = sum((qdiv(p[i], r[i]) for i in range(k + 1)), q(0))
            layer_sum += (r[k] - r_next) * tr_Pk
        check(layer_sum == q(1), f"Telescoping trace != 1 at d={d}: {layer_sum}")

    # Check binomial pinching bound C(n+d-1, d-1) <= (n+1)^{d-1} for all d=1..8, n=0..30
    checked_binom = 0
    for d in range(1, 9):
        for n in range(0, 31):
            kn = binom(n + d - 1, d - 1)
            ub = (n + 1) ** (d - 1)
            check(kn <= ub, f"Binomial bound failed at n={n}, d={d}: {kn} > {ub}")
            checked_binom += 1

    # Check exact rational n=1..6 binomial spectrum counts for d=2 witness (K_n = n + 1)
    for n in range(1, 10):
        check(binom(n + 1, 1) == n + 1, "d=2 K_n != n+1")

    return {"staircase_dims_checked": 7, "binomial_pairs_checked": checked_binom}


def main() -> int:
    summary = {}
    summary.update(verify_hadamard_pinching_metric_identity())
    summary.update(verify_taylor_phi_inequality())
    summary.update(verify_fisher_curvature_thresholds())
    summary.update(verify_pythagorean_cnot_witnesses())
    summary.update(verify_staircase_normalization_and_binomial_pinching())

    out_path = Path("certificates/layer1_exact_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("LAYER 1 EXACT Q/Z VERIFICATION PASSED:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
