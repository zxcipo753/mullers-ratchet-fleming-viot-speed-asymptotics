# Sharp speed asymptotics for Muller's ratchet in the classical Fleming–Viot diffusion

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au) · December 26, 2026; expanded December 27, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Lean 4 companion](mullers-ratchet-lean4-l121.tar.xz) · [Numerical checks](verify.py) · [Citation](CITATION.cff)

The [first release](https://doi.org/10.5281/zenodo.25659111) and the [manuscript archived with the Lean 4 companion](https://doi.org/10.5281/zenodo.25671708) give the fixation estimate under $b\log^2 a\to0$. The release metadata refers to the latter deposit. The present manuscript extends Theorem B to every $0<b\to0$ and gives uniform bounds for bounded positive $b$. The stationary comparison in Section 10 and the speed asymptotics are proved analytically.

## Results

In the classical infinite-type diffusion, selection is proportional to the load difference and the instantaneous covariance is $(\operatorname{diag}x-xx^\top)/N$. The speed $\gamma_N$ is the almost sure long-time limit of the minimum occupied index divided by time. A jump of size $j$ counts as $j$ lost classes.

**Theorem A.** First take the long-time limit for each population. Then, at fixed $\theta=\lambda/\alpha>0$, let $n=\alpha N\to\infty$. In physical time,

$$
\gamma_N\sim\alpha\sqrt n\,C_\theta e^{-n V_*},\qquad
C_\theta=\frac{\exp\!\left(\int_{\mathbb R}P C_0(R)\,dt\right)\Vert B^*\dot P\Vert_2}
{\sqrt{2\pi\det{}'\mathcal D}}.
$$

The minimizing history connects the Poisson equilibrium to its shift by one class. Sections 2–6 prove uniqueness up to translation and identify the decaying Jacobi fields. Section 7 defines the determinant in pair coordinates. Sections 8–9 evaluate a stationary crossing integral through absorption. Appendix B gives the action bounds and estimates on the exponential scale. For the earlier fixed-population existence result see [Heinzel, Theorem 1.1](https://arxiv.org/abs/2612.20457).

**Theorem B.** Fix $\alpha>0$, put $a=2\alpha N$ and $b=2N\lambda_N$, and let $N\to\infty$ with $0<b\to0$. Then $\gamma_N\sim a\lambda_N a^b/(e^a-1)$. The fixation estimate without the factor $a^b$ is equivalent precisely when $b\log a\to0$. Section 10 compares a convex test on all thresholds with a test on the first pair. The same bounds imply $V_*=2+2\theta\log\theta+O(\theta)$ as $\theta\downarrow0$. For bounded positive $b$, the normalized speed $\gamma_N\Gamma(1+b)e^a/(\lambda_N a^{1+b})$ lies between $e^{-b}-o(1)$ and $1+o(1)$. Neither theorem gives a relative equivalent for fixed $b>0$ or a Poisson process limit.

## Scope of the Lean 4 companion

**Partial formalization** (`paper_complete: false`). The full Fleming–Viot diffusion, the infinite-class minimizer and its uniqueness, the Fredholm determinant, the logarithmic rate (B.3) and the physical speed asymptotics in Theorems A and B remain analytic.

- **Dual action and two-class minimum.** On a finite simplex, `projected_rate` proves the pointwise dual formula, including the support condition at zero mass. For $\theta>0$ in selection units, `twoClass_minimum` and `twoClass_optimal_translate` give the attained minimum $2[1-\theta\log(1+1/\theta)]$ and uniqueness up to translation among interior $C^1$ paths of finite action on $\mathbb R$ from $(1+\theta)^{-1}$ to zero. The comparison with the finite-time problem in (B.2) remains analytic.
- **Finite Jacobi system.** Given strictly positive probability weights, centered single-crossing rows, stability and a Jacobi field with nonzero state, `finite_jacobi` proves simplicity and a spectral gap off the null line. For $H=I-K$ and null vector $f_0$, one coefficient $\delta>0$ gives $\det(H+ww^\top)=\delta(w\cdot f_0)^2/(f_0\cdot f_0)$ for every $w$. This covers positive semidefinite updates $ww^\top$ only. The determinant vanishes for $w\perp f_0$.
- **Pair coordinates.** For $F=x_0+x_1\ne 0$ the explicit quotient rows give the Itô and covariance identities and recover centered covectors with $x\cdot u=0$. The noise square-root factorization $BB^\top=a$ in `pair_noiseRoot_mul_transpose` requires strictly positive input coordinates, $\forall k,\ x_k>0$.
- **Absorbing boundary and auxiliary chain.** For $a\ge 2$ the scalar test in Section 10.3 satisfies the interior Poisson equation, vanishes at both endpoints and is nonnegative. Its use in the stopped diffusion remains analytic. A separate proof gives detailed balance and a centered Poisson inverse for a finite reflecting birth–death chain with weights $\pi^d$. This chain is auxiliary to the irreversible mutation model.
- **Exact finite checks.** Lean proves all three first-edge relations for the 258 grid pairs and selected identities for each of the 120 recorded inputs. Python handles the input recording, quadrature, collocation and floating-point spectral tests.

### Checking the archive

The archive contains `SCOPE_ADDENDUM.md` beside the unchanged `LEAN_BUNDLE/` directory. Read the addendum with lines 50 and 52 of `LEAN_BUNDLE/SCOPE.md` for the determinant and noise hypotheses. The full statements are in `LEAN_BUNDLE/logs/statements.log`.

~~~sh
tar -xJf mullers-ratchet-lean4-l121.tar.xz
python3 -I -B LEAN_BUNDLE/check_hashes.py
~~~

This command checks file hashes, the decompressed export and the recorded verification results without running a prover. The remote checks recorded in `verification.json` cover 179 named theorems and lemmas. The export contains 52,900 declarations including dependencies. Its only axioms are `propext`, `Classical.choice` and `Quot.sound`.

The receipt records the original paper's TeX and PDF hashes. Use the checker's optional `--paper` argument only with that original distribution. [SHA256SUMS.txt](SHA256SUMS.txt) covers the updated manuscript and the complete companion archive.

## Reproducing the paper and numerical checks

Run from the directory containing the manuscript. The source is self-contained, including the references. The tested compiler was Tectonic 0.17.0 with its TeX resources already cached.

~~~sh
tectonic --only-cached main.tex
~~~

The standalone script needs an interpreter with NumPy and SciPy installed in its environment. The tested versions were Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1. No data files are needed.

~~~sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
~~~

Appendix A explains the diagnostic and gives all eight refined rows. The checks consist of

- 120 exact rational instances for the scores, ratios, Hamiltonian, chart and drifts, plus 258 first-edge coefficient cases with a degree-18 polynomial.
- Four scalar boundary and generator tests, and a separate two-class determinant calibration with maximum relative prefactor error $3.09\times10^{-5}$.
- Finite-prefix collocation on $[-18,18]$ at 19 loads, with the mesh halved and the cutoff raised by three at eight loads. At $\theta=2$ the second eigenvalue was $0.5687163$ on the base mesh and $0.5689243$ after refinement.

The spectral computation uses the simplex Hessian in Section 5. Signed errors in the first eigenvalue reflect discretization. The script does not compute the infinite-class determinant in Theorem A, certify global minimality or prove the stochastic estimates. These conclusions rest on the analytic arguments.

## Integrity and license

Check the supplied files before rebuilding the PDF, since build timestamps can change its checksum.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The [MIT license](LICENSE) covers this distribution.
