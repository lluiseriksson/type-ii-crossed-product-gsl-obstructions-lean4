# Exact Non-Asymptotic Generalized Second Law, De Sitter Layer-Cake Divergence, Universal Gumbel Constant, Petz-Metric Obstructions, and Many-Body Restoration in Type II Modular Crossed Products

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden | `editor@airr.science`)  
**Manuscript:** `paper/main.tex` / `paper/main.pdf` (CC-BY-4.0)  
**Code & Lean 4:** MIT License  

## Main Results

1. **Theorem 1 (Nested Modular-Invariant Inclusions):** Self-contained proof of the single-algebra CLPW sandwich $0 \le \Delta_{\mathrm{CLPW}}(\Phi,g) \le \chi_{\mathrm{mod}}^{(0)}(p_T;\Phi)$ and the exact commuting UCP factorization $\mathcal{D}_g \circ \mathcal{C}_{q_0} = \mathcal{T}_{p_T}$ intertwining Takesaki expectations $E_1$ and $\widehat{E}_1$, yielding exact Type $\mathrm{II}_1 = \mathrm{II}_\infty$ GSL invariance, the non-asymptotic two-sided GSL sandwich $\Delta S^{\mathrm{rel}}_{\mathrm{QFT}}(\Phi \star p_T) \le \Delta S_{\mathrm{GSL}}^{(q_0)}(\widehat{\Phi}_g) \le \Delta S^{\mathrm{rel}}_{\mathrm{QFT}}(\Phi)$, and the sharp Arveson-spectrum bandwidth blindness vs.\ Poisson-kernel faithfulness dichotomy in arbitrary von Neumann algebras (including Type $\mathrm{III}_1$ factors).
2. **Theorem 2 (Continuous-$\mathbb{R}$ Fiber Decomposition, De Sitter Layer-Cake Divergence, and Universal Gumbel Constant $1 - \log 2$):** Exact direct-integral staircase isomorphism $\widehat{\mathcal{M}}_{q_0} \cong \int^\oplus P_{q_0}(y)\mathcal{M}P_{q_0}(y)\,dy$, closed-form de Sitter layer-cake divergence $D_{\mathrm{dS}}(\rho\|\sigma) = \int_0^\infty \mathrm{Tr}(P(\lambda) A P(\lambda)\log(P(\lambda) A P(\lambda)))\,d\lambda$ with exact ancilla invariance $D_{\mathrm{dS}}(\rho\otimes\tau\|\sigma\otimes\tau) = D_{\mathrm{dS}}(\rho\|\sigma)$, the **Universal De Sitter Gumbel Constant $1 - \log 2 \approx 0.306852819440$** (sharp lower bounds $D_{\mathrm{dS}}(|\psi\rangle\langle\psi|\|\sigma) \ge -2\log F(|\psi\rangle\langle\psi|,\sigma) - (1-\log 2)$ for pure states and $D_{\mathrm{dS}}(\rho\|\sigma) \ge D_{\mathrm{dS}}(\mathcal{E}_\rho(\rho)\|\mathcal{E}_\rho(\sigma)) - (1-\log 2)$ for all mixed states, attained in the $d \to \infty$ limit by $\Gamma(2,1)$-quantile DFT witnesses), pure-state convolution law $\Delta_{\mathrm{CLPW}}(|\psi\rangle\langle\psi|, g) = h(p_H * p_C) - h(p_C)$, and two-level Boltzmann thermal-threshold asymmetry.
3. **Theorem 3 (Crossed-Product Quantum Fisher Metric & Universal Petz Obstructions):** Extended-valued Hessian kernel $1/f_g(t) = \int_\mathbb{R} \phi(p_C(y), t^{-1}p_C(y - \beta^{-1}\log t))\,dy$, empty de Sitter max-metric $f_{g_1}(t) = \max(t,1) > (t+1)/2 = f_{\mathrm{SLD}}(t)$, universal Petz-monotonicity obstructions for boundary jumps ($p_C(q_0^+) > 0$), smooth high-precision clocks ($I_F(p_C) > \beta^2/2$ via $f_g''(1) = -1/6 + I_F(p_C)/(3\beta^2)$, critical thresholds $\sigma_E^* = \sqrt{2}/\beta$ and $\alpha^* = 4$ proved rigorously for all $\Gamma(\alpha,\gamma)$ with $\alpha > 2$), and finite-thermal-MGF clocks, plus exact rational witnesses proving strict non-asymptotic GSL violation for pure (W1: $\frac{1}{10}\log(2^4\cdot 5^{10}/9^9) \approx -0.090805$, W2: $\frac{1}{5}\log(5^5/2^{12}) \approx -0.054115$), **interior faithful full-rank** (W3: $\frac{1}{20}\log(7^7\cdot 5^{20}/2^{68}) \approx -0.066194$), 3-4-5 Pythagorean CNOT partial-trace, and joint-convexity counterexamples.
4. **Theorem 4 (Recovery Floors, Violation Caps, and Many-Body Restoration):** Unconditional Takesaki expectation, Pinsker ($\ge \frac{1}{2}\|\cdot\|_1^2$), fidelity--Fuchs--van de Graaf ($\ge -2\log F \ge \frac{1}{4}\|\cdot\|_1^2$), and binary-POVM KL/Hoeffding GSL floors for arbitrary nested semifinite inclusions, universal separate-dressing violation cap $-\chi_{\mathrm{mod}}^{(0)}(p_T;\Phi)$ with explicit quadratic rate $\frac{1}{2}\sigma_T(g)^2\|[H,\rho]\|_2\|[H,\log\rho]\|_2$, and Hayashi pinching many-body equipartition $O((\log n)/n)$ with finite-$N$ GSL restoration ($n^* = 6$ exact sign flip, $n_{\mathrm{univ}} = 25$ universal threshold).

## Four-Layer Verification Replay (27 Pure-`Init` Lean 4.36.0 Theorems, 37 `pytest` Checks)

```bash
# Layer 1: Zero-float static AST audit & exact Q/Z verifier (-O)
python src/ast_audit.py src/verify_zero_float.py
python -O src/verify_zero_float.py

# Layer 2: 85-dps directed-rounding mpmath.iv certifier & pytest -W error (37/37)
python -O src/hp_certify.py
pytest -W error -v tests/test_suite.py

# Layer 3: Lean 4.36.0 pure-Init build (--wfail) & axiom audit (27 thms in {propext, Quot.sound})
cd lean && lake build --wfail && lake env lean AuditAxioms.lean

# Layer 4: LaTeX manuscript build (0 warnings, 0 overfulls, 0 em-dashes)
cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
