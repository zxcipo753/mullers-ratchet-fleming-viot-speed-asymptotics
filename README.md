# Sharp speed asymptotics for Muller's ratchet in the classical Fleming–Viot diffusion

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au) · December 26, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Lean 4 extension](mullers-ratchet-lean4-l145.tar.xz) · [Original Lean 4 companion](mullers-ratchet-lean4-l121.tar.xz) · [Numerical checks](verify.py) · [Citation](CITATION.cff)

At mutation input $b=2N\lambda_N=1$, the physical speed is asymptotic to $\alpha a e^{-a}/2$ with $a=2\alpha N$. The factor $1/2$ comes from following the mass beyond the first two classes during a loss. Theorem C on page 3 states the uniform result. Its proof in Section 11 uses the stationary law of Section 1 and the scalar test of Section 10.

## Results

In the classical infinite-type diffusion, selection is proportional to the load difference and the instantaneous covariance is $(\operatorname{diag}x-xx^\top)/N$. The speed $\gamma_N$ is the almost sure long-time limit of the minimum occupied index divided by time. A jump of size $j$ counts as $j$ lost classes.

**Theorem A.** First take the long-time limit for each population. Then, at fixed $\theta=\lambda/\alpha>0$, let $n=\alpha N\to\infty$. In physical time,

$$
\gamma_N\sim\alpha\sqrt n\,C_\theta e^{-n V_*},\qquad
C_\theta=\frac{\exp\!\left(\int_{\mathbb R}P C_0(R)\,dt\right)\Vert B^*\dot P\Vert_2}
{\sqrt{2\pi\det{}'\mathcal D}}.
$$

The minimizing history connects the Poisson equilibrium to its shift by one class. Sections 2–6 prove uniqueness up to translation and identify the decaying Jacobi fields. Section 7 defines the determinant in pair coordinates. Sections 8–9 evaluate a stationary crossing integral through absorption. Appendix B gives the action bounds and estimates on the exponential scale. For the earlier fixed-population existence result see [Heinzel, Theorem 1.1](https://arxiv.org/abs/2612.20457).

**Theorem B.** Fix $\alpha>0$, put $a=2\alpha N$ and $b=2N\lambda_N$, and let $N\to\infty$ with $0<b\to0$. Then $\gamma_N\sim a\lambda_N a^b/(e^a-1)$. The fixation estimate without the factor $a^b$ is equivalent precisely when $b\log a\to0$. Section 10 compares a convex test on all thresholds with a test on the first pair. The same bounds imply $V_*=2+2\theta\log\theta+O(\theta)$ as $\theta\downarrow0$. When $b=1$, the two scalar bounds give only the interval $[e^{-1},1]$ for possible limits of the normalized speed below.

**Theorem C.** Let $L=\log(ea)$. For each finite $B>0$, uniformly on $0<b\le B$ as $a\to\infty$,

$$
\gamma_N=\frac{\lambda_N a^{1+b}e^{-a}}{2^b\Gamma(1+b)}
\left(1+O_B\left(\frac{L}{a}\right)\right).
$$

More generally, on $0<b\le 2L$ the absolute error satisfies

$$
\left|\frac{\gamma_N\Gamma(1+b)e^a}{\lambda_N a^{1+b}}-2^{-b}\right|
\le C(1+b)^6 L/a.
$$

The relative error is at most $C2^b(1+b)^6 L/a$. This is $O(a^{-\epsilon}L^7)$ throughout $0<b\le(1-\epsilon)\log_2 a$ for each fixed $0<\epsilon<1$. At any fixed positive integer $b=m$ the speed is asymptotic to $\alpha(a/2)^m e^{-a}/(m-1)!$. For $a=b=2N$ with $\alpha=\lambda_N=1$, extrapolation gives the exponent $\log 2$ on the $a$ scale, whereas Appendix B gives at most $1-\log 2$. The maximal growing range remains open.

**Stationary loss profile.** Write $Y_0$ for the fittest frequency at a stationary observation time and $\gamma=\gamma_N/\alpha$ for the speed in selection units. Proposition 11.1 gives, uniformly for $0<b\le B$ on every fixed interval $0<s<T$,

$$
\frac{\mu\{aY_0\in ds\}}{\gamma}\longrightarrow\frac{e^s-1}{s}\,ds
$$

in total variation with error $O_{B,T}(\sqrt{L/a})$. This is an occupation measure near extinction. A Poisson limit for successive clicks is outside the results.

## Scope of the Lean 4 companion

**Partial formalization** (`paper_complete: false`). The extended archive contains the 19 original component files unchanged and ten additional components. The full diffusion, Theorem A, the infinite-class minimizer, the Fredholm evaluation and the logarithmic rate (B.3) remain analytic.

- **Theorem B under fixed-parameter hypotheses.** In the extension, `theoremB_of_click_laws` assumes fixed $\alpha>0$, $N_i\to\infty$, eventual positivity of $\lambda_i$, $b_i=2N_i\lambda_i\to0$ and eventual `ClickLaw`. The latter supplies a deterministic almost sure speed, stationary integrable displacement data, the threshold identity, moment bounds and stopped occupation inequalities. Lean proves the equivalent under those assumptions using substitute comparison slopes. The construction of this law for the diffusion and the joint concentration estimate (35) remain analytic.
- **Theorem C and Proposition 11.1.** The exact factor $2^{-b}$, the uniform error estimates, the stationary profile and the counterexample are analytic. The Python checks cover finite identities and diagnostics. Neither Lean archive proves these results.
- **Operator and barrier comparisons.** The extension proves simplicity under the stated order, positivity, duality and stability hypotheses, with a gap under compactness. The action comparison assumes the logarithmic rate and a two-class lift bound. The factorial estimate assumes strict decrease and inequalities for near minimizers.
- **Dual action and two-class minimum.** On a finite simplex, `projected_rate` proves the pointwise dual formula, including the support condition at zero mass. For $\theta>0$ in selection units, `twoClass_minimum` and `twoClass_optimal_translate` give the attained minimum $2[1-\theta\log(1+1/\theta)]$ and uniqueness up to translation among interior $C^1$ paths of finite action on $\mathbb R$ from $(1+\theta)^{-1}$ to zero. The comparison with the finite-time problem in (B.2) remains analytic.
- **Finite Jacobi system.** Given strictly positive probability weights, centered single-crossing rows, stability and a Jacobi field with nonzero state, `finite_jacobi` proves simplicity and a spectral gap off the null line. For $H=I-K$ and null vector $f_0$, one coefficient $\delta>0$ gives $\det(H+ww^\top)=\delta(w\cdot f_0)^2/(f_0\cdot f_0)$ for every $w$. This covers positive semidefinite updates $ww^\top$ only. The determinant vanishes for $w\perp f_0$.
- **Pair coordinates.** For $F=x_0+x_1\ne 0$ the explicit quotient rows give the Itô and covariance identities and recover centered covectors with $x\cdot u=0$. The noise square-root factorization $BB^\top=a$ in `pair_noiseRoot_mul_transpose` requires strictly positive input coordinates, $\forall k,\ x_k>0$.
- **Absorbing boundary and auxiliary chain.** For $a\ge 2$ the scalar test in Section 10.3 satisfies the interior Poisson equation, vanishes at both endpoints and is nonnegative. Its use in the stopped diffusion remains analytic. A separate proof gives detailed balance and a centered Poisson inverse for a finite reflecting birth–death chain with weights $\pi^d$. This chain is auxiliary to the irreversible mutation model.
- **Exact finite checks.** Lean proves all three first-edge relations for the 258 grid pairs and selected identities for each of the 120 recorded inputs. Python handles the input recording, quadrature, collocation and floating-point spectral tests.

### Checking the archives

Each archive unpacks to a directory named `LEAN_BUNDLE`. Use separate directories to preserve both sets of verification records.

~~~sh
mkdir -p original extended
tar -xJf mullers-ratchet-lean4-l121.tar.xz -C original
tar -xJf mullers-ratchet-lean4-l145.tar.xz -C extended
python3 -I -B original/LEAN_BUNDLE/check_hashes.py
python3 -I -B extended/LEAN_BUNDLE/check_hashes.py
~~~

| Archive | Named theorems and lemmas | Checked declarations including dependencies |
| --- | ---: | ---: |
| Original | 179 | 52,900 |
| Extended, including original components | 237 | 54,470 |

The checkers verify hashes, decompressed exports and the recorded build and kernel checks. They do not rerun a prover. Both exports use only `propext`, `Classical.choice` and `Quot.sound`. Read the original archive’s `SCOPE_ADDENDUM.md` with its scope statement. The extended archive gives the additional hypotheses in `LEAN_BUNDLE/SCOPE.md` and theorem signatures in `LEAN_BUNDLE/logs/statements.log`.

The receipts record the manuscript and numerical verifier supplied at the time of each formalization. The optional `--paper` comparison applies only to those inputs. The top-level [checksums](SHA256SUMS.txt) cover the present manuscript, merged verifier and both archives.

## Reproducing the paper and numerical checks

Run from the directory containing the manuscript. The source is self-contained, including the references. The tested compiler was Tectonic 0.17.0 with its TeX resources already cached.

~~~sh
tectonic --only-cached main.tex
~~~

The standalone script needs an interpreter with NumPy and SciPy installed in its environment. The tested versions were Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1. No data files are needed.

~~~sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
~~~

Appendix A explains the diagnostic and gives all eight refined rows. The script runs both suites by default.

- 120 exact rational instances for the scores, ratios, Hamiltonian, chart and drifts, plus 258 first-edge coefficient cases with a degree-18 polynomial.
- Four scalar boundary and generator tests, and a separate two-class determinant calibration with maximum relative prefactor error $3.09\times10^{-5}$.
- Finite-prefix collocation on $[-18,18]$ at 19 loads, with the mesh halved and the cutoff raised by three at eight loads. At $\theta=2$ the second eigenvalue was $0.5687163$ on the base mesh and $0.5689243$ after refinement.
- The transport polynomial identity, 960 rational generator and product cases, 5,016 threshold checks, 400 resets and 256 exact Taylor coefficients.
- 32 scalar endpoint cases, backward integration of the transport equations at eight inputs, 120 scalar loss-layer checks with the source term omitted and three moving-input examples.

The spectral computation uses the simplex Hessian in Section 5. Signed errors in the first eigenvalue reflect discretization. The script does not compute the infinite-class determinant in Theorem A, certify global minimality or prove the stochastic estimates. These conclusions rest on the analytic arguments.

## Integrity and license

Check the supplied files before rebuilding the PDF, since build timestamps can change its checksum.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The [MIT license](LICENSE) covers this distribution.
