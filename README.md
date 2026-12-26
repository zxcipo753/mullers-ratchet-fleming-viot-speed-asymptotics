# Sharp speed asymptotics for Muller's ratchet in the classical Fleming–Viot diffusion

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au) · December 26, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Numerical checks](verify.py) · [Citation](CITATION.cff)

## Results

In the classical infinite-type diffusion, selection is proportional to the load difference and the instantaneous covariance is $(\operatorname{diag}x-xx^\top)/N$. The speed $\gamma_N$ is the almost sure long-time limit of the minimum occupied index divided by time. A jump of size $j$ counts as $j$ lost classes.

**Theorem A.** First take the long-time limit for each population. Then, at fixed $\theta=\lambda/\alpha>0$, let $n=\alpha N\to\infty$. In physical time,

$$
\gamma_N\sim\alpha\sqrt n\,C_\theta e^{-n V_*},\qquad
C_\theta=\frac{\exp\!\left(\int_{\mathbb R}P C_0(R)\,dt\right)\Vert B^*\dot P\Vert_2}
{\sqrt{2\pi\det{}'\mathcal D}}.
$$

The minimizing history connects the Poisson equilibrium to its shift by one class. Sections 2–6 prove uniqueness up to translation and identify the decaying Jacobi fields. Section 7 defines the determinant in pair coordinates. Sections 8–9 evaluate a stationary crossing integral through absorption. Appendix B gives the action bounds and estimates on the exponential scale. For the earlier fixed-population existence result see [Heinzel, Theorem 1.1](https://arxiv.org/abs/2612.20457).

**Theorem B.** At fixed $\alpha>0$, if $N\lambda_N\log^2(2\alpha N)\to0$ with $\lambda_N>0$, the physical speed satisfies $\gamma_N\sim 2\alpha N\lambda_N/(e^{2\alpha N}-1)$. Section 10 gives an independent proof. Neither result asserts a uniform transition between regimes, a growing-load law, a Poisson limit for click times or an equivalent for a discrete-generation population model.

## Reproduction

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
