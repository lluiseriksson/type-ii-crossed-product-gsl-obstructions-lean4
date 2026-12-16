"""Layer 2: 85-dps directed-rounding mpmath.iv certifier for Cycle #103 (Front F3B).

Every certified bound is computed end-to-end in directed-rounding interval arithmetic
(`mpmath.iv`, `iv.dps = 85`), with zero floating-point shortcuts.
"""
import json
from math import comb
from pathlib import Path
from mpmath import iv, mp

iv.dps = 85
mp.dps = 85


def iv_frac(num: int, den: int = 1):
    return iv.mpf(num) / iv.mpf(den)


def iv_h2(p):
    """Exact binary Shannon entropy H_2(p) = -p log p - (1-p) log(1-p) in iv."""
    q = iv.mpf(1) - p
    return -(p * iv.log(p) + q * iv.log(q))


def iv_lo_mp(x) -> mp.mpf:
    return mp.mpf(x._mpi_[0])


def iv_hi_mp(x) -> mp.mpf:
    return mp.mpf(x._mpi_[1])


def iv_entry(x) -> dict:
    x_iv = iv.mpf(x)
    lo = iv_lo_mp(x_iv)
    hi = iv_hi_mp(x_iv)
    mid = mp.mpf("0.5") * (lo + hi)
    return {
        "lo": mp.nstr(lo, 35),
        "hi": mp.nstr(hi, 35),
        "mid_15": f"{float(mid):.15f}",
        "width_le": float(hi - lo),
    }


def certify_witnesses() -> dict:
    # Witness 1: r1=4/5, r2=1/5, eps=2/5 (2x2 Hadamard pinching, 4x4->2x2 Pythagorean CNOT, & joint convexity)
    d0_w1 = iv_frac(2, 5) * iv.log(iv.mpf(2))
    d1_w1 = iv_frac(9, 10) * iv.log(iv.mpf(9)) - iv.log(iv.mpf(5))
    delta_w1 = d0_w1 - d1_w1
    delta_w1_closed = iv_frac(1, 10) * iv.log(iv_frac(156250000, 387420489))
    if not (iv_hi_mp(delta_w1) < 0 and iv_hi_mp(delta_w1_closed) < 0):
        raise RuntimeError("Witness 1 violation not strictly negative in iv!")
    if not (iv_lo_mp(delta_w1) <= iv_hi_mp(delta_w1_closed) and iv_lo_mp(delta_w1_closed) <= iv_hi_mp(delta_w1)):
        raise RuntimeError("Witness 1 closed-form interval mismatch!")

    srel_m0_w1 = iv_h2(iv_frac(1, 5))
    dsrel_qft_w1 = srel_m0_w1 - d1_w1
    dclpw0_w1 = srel_m0_w1 - d0_w1
    if not (iv_lo_mp(dsrel_qft_w1) > 0 and iv_lo_mp(dclpw0_w1) > iv_hi_mp(dsrel_qft_w1)):
        raise RuntimeError("Witness 1 necessary condition Delta_CLPW^(0) > Delta S^rel_QFT failed!")

    # Witness 2: r1=9/10, r2=1/10, eps=3/10
    d0_w2 = iv_frac(1, 5) * iv.log(iv.mpf(2))
    d1_w2 = iv_frac(13, 5) * iv.log(iv.mpf(2)) - iv.log(iv.mpf(5))
    delta_w2 = d0_w2 - d1_w2
    delta_w2_closed = iv_frac(1, 5) * iv.log(iv_frac(3125, 4096))
    if not (iv_hi_mp(delta_w2) < 0 and iv_hi_mp(delta_w2_closed) < 0):
        raise RuntimeError("Witness 2 violation not strictly negative in iv!")

    # Witness 3 (interior faithful state: r1=4/5, r2=1/5, eps=3/10, gamma=3/4 < 1)
    d0_w3 = iv_frac(7, 20) * iv.log(iv.mpf(7)) - iv_frac(4, 5) * iv.log(iv.mpf(2))
    d1_w3 = iv_frac(13, 5) * iv.log(iv.mpf(2)) - iv.log(iv.mpf(5))
    delta_w3 = d0_w3 - d1_w3
    delta_w3_closed = iv_frac(1, 20) * iv.log(iv_frac((7 ** 7) * (5 ** 20), 2 ** 68))
    if not (iv_hi_mp(delta_w3) < 0 and iv_hi_mp(delta_w3_closed) < 0):
        raise RuntimeError("Witness 3 faithful violation not strictly negative in iv!")

    # De Sitter Gumbel constant: 1 - log(2)
    gumbel_const = iv.mpf(1) - iv.log(iv.mpf(2))

    return {
        "gumbel_constant_1_minus_log2": iv_entry(gumbel_const),
        "witness1": {
            "params": {"r1": "4/5", "r2": "1/5", "eps": "2/5"},
            "D_dS_M0": iv_entry(d0_w1),
            "D_dS_M1": iv_entry(d1_w1),
            "Delta_S_sep": iv_entry(delta_w1),
            "Delta_S_sep_closed_ratio": [156250000, 387420489],
            "Delta_S_rel_QFT": iv_entry(dsrel_qft_w1),
            "Delta_CLPW_M0": iv_entry(dclpw0_w1),
        },
        "witness2": {
            "params": {"r1": "9/10", "r2": "1/10", "eps": "3/10"},
            "D_dS_M0": iv_entry(d0_w2),
            "D_dS_M1": iv_entry(d1_w2),
            "Delta_S_sep": iv_entry(delta_w2),
            "Delta_S_sep_closed_ratio": [3125, 4096],
        },
        "witness3_faithful": {
            "params": {"r1": "4/5", "r2": "1/5", "eps": "3/10", "det_rho": "7/100"},
            "D_dS_M0": iv_entry(d0_w3),
            "D_dS_M1": iv_entry(d1_w3),
            "Delta_S_sep": iv_entry(delta_w3),
            "Delta_S_sep_closed_ratio": [(7 ** 7) * (5 ** 20), 2 ** 68],
        },
    }


def certify_many_body_restoration() -> dict:
    """Exact closed-form iv enclosures for n-copy tensor powers of Witness 1:
    D_dS(rho_1^{x n} || sigma_1^{x n}) = sum_{j=0}^n (R_j - R_{j+1}) M_j log M_j,
    where R_j = (4/5)^{n-j} (1/5)^j, R_{n+1}=0, M_j = sum_{m=0}^j C(n, m)."""
    d1_single = iv_frac(9, 10) * iv.log(iv.mpf(9)) - iv.log(iv.mpf(5))
    dsrel_single = iv_h2(iv_frac(1, 5)) - d1_single

    records = []
    exact_sign_flip_n = None
    universal_pinching_n = None
    for n in range(1, 31):
        R = [iv_frac(4 ** (n - j), 5 ** n) for j in range(n + 1)] + [iv.mpf(0)]
        d0_n = iv.mpf(0)
        M_cum = 0
        for j in range(n + 1):
            M_cum += comb(n, j)
            if M_cum > 1:
                d0_n += (R[j] - R[j + 1]) * iv.mpf(M_cum) * iv.log(iv.mpf(M_cum))
        d1_n = iv.mpf(n) * d1_single
        delta_n = d0_n - d1_n
        pinching_gap = iv.mpf(n) * dsrel_single - iv.log(iv.mpf(n + 1))

        if n <= 5 and not (iv_hi_mp(delta_n) < 0):
            raise RuntimeError(f"Expected Delta_S_sep(n={n}) < 0")
        if n >= 6 and not (iv_lo_mp(delta_n) > 0):
            raise RuntimeError(f"Expected Delta_S_sep(n={n}) > 0")
        if exact_sign_flip_n is None and iv_lo_mp(delta_n) > 0:
            exact_sign_flip_n = n
        if universal_pinching_n is None and iv_lo_mp(pinching_gap) > 0:
            universal_pinching_n = n

        if n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 24, 25, 30):
            records.append(
                {
                    "n": n,
                    "D_dS_M0": iv_entry(d0_n),
                    "D_dS_M1": iv_entry(d1_n),
                    "Delta_S_sep": iv_entry(delta_n),
                    "n_Delta_S_rel_minus_log_n1": iv_entry(pinching_gap),
                }
            )

    if exact_sign_flip_n != 6:
        raise RuntimeError(f"Expected exact sign flip at n=6, got {exact_sign_flip_n}")
    if universal_pinching_n != 25:
        raise RuntimeError(f"Expected universal Hayashi threshold at n=25, got {universal_pinching_n}")

    return {
        "exact_sign_flip_n": exact_sign_flip_n,
        "universal_hayashi_pinching_n": universal_pinching_n,
        "table": records,
    }


def certify_two_level_sandwich_and_asymmetry() -> dict:
    """Theorem 2(c): Exact two-level modular-pinching sandwich, thermal-threshold asymmetry,
    and logarithmic coherence enhancement for the empty de Sitter clock g_1."""
    rows = []
    cases = [
        (1, 4, 1, 2),
        (1, 16, 1, 2),
        (1, 64, 1, 2),
        (1, 4, 1, 10),
        (1, 4, 9, 10),
        (1, 16, 1, 100),
        (1, 16, 99, 100),
    ]
    for u_n, u_d, p_n, p_d in cases:
        u = iv_frac(u_n, u_d)
        p = iv_frac(p_n, p_d)
        a = iv.mpf(1) - p
        beta_om = -iv.log(u)

        ub = iv_h2(p)
        w = a * u + p
        exact_gsl = w * iv_h2(p / w)

        rad = iv.sqrt(iv.mpf(1) - iv.mpf(4) * a * p * (iv.mpf(1) - u))
        lam_minus = (iv.mpf(1) - rad) / iv.mpf(2)
        lb = ub - iv_h2(lam_minus)

        if not (iv_hi_mp(lb) < iv_lo_mp(exact_gsl) and iv_hi_mp(exact_gsl) < iv_lo_mp(ub)):
            raise RuntimeError(f"Strict two-sided sandwich failed at u={u_n}/{u_d}, p={p_n}/{p_d}")

        enh_ratio = exact_gsl / lb
        frac_of_qft = exact_gsl / ub
        rows.append(
            {
                "u": f"{u_n}/{u_d}",
                "p": f"{p_n}/{p_d}",
                "beta_Omega": iv_entry(beta_om),
                "Delta_S_rel_smeared_LB": iv_entry(lb),
                "Delta_S_GSL_exact": iv_entry(exact_gsl),
                "Delta_S_rel_QFT_UB": iv_entry(ub),
                "enhancement_ratio_exact_over_LB": iv_entry(enh_ratio),
                "retention_fraction_exact_over_UB": iv_entry(frac_of_qft),
            }
        )

    r_lo = rows[3]["retention_fraction_exact_over_UB"]
    r_hi = rows[4]["retention_fraction_exact_over_UB"]
    if not (mp.mpf(r_lo["lo"]) > mp.mpf(r_hi["hi"])):
        raise RuntimeError("Thermal-threshold asymmetry check failed!")

    return {"cases": rows}


def main() -> int:
    certs = {
        "iv_dps": 85,
        "witnesses": certify_witnesses(),
        "many_body_restoration": certify_many_body_restoration(),
        "two_level_sandwich": certify_two_level_sandwich_and_asymmetry(),
    }
    out = Path("certificates/f3b_certificates.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(certs, indent=2) + "\n", encoding="utf-8")

    w1 = certs["witnesses"]["witness1"]
    w2 = certs["witnesses"]["witness2"]
    mb = certs["many_body_restoration"]
    print("LAYER 2 (85-dps mpmath.iv) CERTIFICATES GENERATED:")
    print(f"  Witness 1 (4/5,1/5,2/5): D_dS(M0)={w1['D_dS_M0']['mid_15']}, D_dS(M1)={w1['D_dS_M1']['mid_15']}, Delta_S_sep={w1['Delta_S_sep']['mid_15']}, Delta_S_rel_QFT={w1['Delta_S_rel_QFT']['mid_15']}, Delta_CLPW0={w1['Delta_CLPW_M0']['mid_15']} (width<={w1['Delta_S_sep']['width_le']:.2e})")
    w3 = certs["witnesses"]["witness3_faithful"]
    gc = certs["witnesses"]["gumbel_constant_1_minus_log2"]
    print(f"  Gumbel constant 1-log(2) = {gc['mid_15']} (width<={gc['width_le']:.2e})")
    print(f"  Witness 2 (9/10,1/10,3/10): D_dS(M0)={w2['D_dS_M0']['mid_15']}, D_dS(M1)={w2['D_dS_M1']['mid_15']}, Delta_S_sep={w2['Delta_S_sep']['mid_15']} (width<={w2['Delta_S_sep']['width_le']:.2e})")
    print(f"  Witness 3 faithful (4/5,1/5,3/10): D_dS(M0)={w3['D_dS_M0']['mid_15']}, D_dS(M1)={w3['D_dS_M1']['mid_15']}, Delta_S_sep={w3['Delta_S_sep']['mid_15']} (width<={w3['Delta_S_sep']['width_le']:.2e})")
    print(f"  Many-body exact sign flip: n* = {mb['exact_sign_flip_n']}, Hayashi universal threshold: n_univ = {mb['universal_hayashi_pinching_n']}")
    for row in mb["table"]:
        if row["n"] in (1, 2, 3, 4, 5, 6, 7, 8, 24, 25):
            print(f"    n={row['n']:2d}: D0={row['D_dS_M0']['mid_15']}, D1={row['D_dS_M1']['mid_15']}, Delta_S_sep={row['Delta_S_sep']['mid_15']}, hayashi_gap={row['n_Delta_S_rel_minus_log_n1']['mid_15']}")
    for c in certs["two_level_sandwich"]["cases"]:
        print(f"  2-level u={c['u']:4s} p={c['p']:6s}: LB={c['Delta_S_rel_smeared_LB']['mid_15']} < exact={c['Delta_S_GSL_exact']['mid_15']} < UB={c['Delta_S_rel_QFT_UB']['mid_15']} (enh={c['enhancement_ratio_exact_over_LB']['mid_15']}, ret={c['retention_fraction_exact_over_UB']['mid_15']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
