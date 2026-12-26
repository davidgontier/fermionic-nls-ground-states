# Ground states of the nonlinear Schrödinger equation for orthonormal functions

[![tests](https://github.com/davidgontier/fermionic-nls-ground-states/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/fermionic-nls-ground-states/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2002.04963-b31b1b.svg)](https://arxiv.org/abs/2002.04963)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This code computes the ground states of the nonlinear Schrödinger (NLS) equation for
$N$ orthonormal functions, in dimensions one and two. The initial code was written by
David Gontier in 2019-2020, with a shooting method by Mathieu Lewin. It was entirely
rewritten by Claude Opus 5.5 in 2026 (see below for the main differences).

It reproduces the figures of the article

> D. Gontier, M. Lewin and F. Q. Nazar, *The nonlinear Schrödinger equation for
> orthonormal functions: existence of ground states*, Arch. Rational Mech. Anal.
> **240**, 1203-1254 (2021).
> [Journal](https://doi.org/10.1007/s00205-021-01634-7) ·
> [arXiv](https://arxiv.org/abs/2002.04963)

![Densities in dimension two](figures/fig2_densities_2d.png)

*Density of the best states found for $N$ particles, in dimension $d = 2$ with
$p = 1.5$.*

## The model

For $1 < p < 1 + 2/d$, we minimize the energy

$$\mathcal{E}(u_1, \dots, u_N) = \sum_{i=1}^N \int_{\mathbb{R}^d} |\nabla u_i|^2 -
\frac{1}{p} \int_{\mathbb{R}^d} \rho^p, \qquad \rho = \sum_{i=1}^N |u_i|^2,$$

among all orthonormal families $(u_1, \dots, u_N)$. The minimum is denoted by $J(N)$.
The minimizers solve the system

$$\left( -\Delta - \rho^{p-1} \right) u_i = \mu_i u_i, \qquad i = 1, \dots, N.$$

The functions attract each other through the nonlinearity, and repel each other
because they are orthogonal.

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/davidgontier/fermionic-nls-ground-states.git
cd fermionic-nls-ground-states
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```python
from fermionic_nls import PeriodicBox, search_ground_state

box = PeriodicBox(n_points=96, length=120, dim=2)
states = search_ground_state(box, p=1.5, n_particles=3, spacing=18.5, n_starts=5)
states[0].energy / 3  # -0.0165968
states[0].density  # array of shape (96, 96)
```

To plot all the figures, from the results stored in `data/`:

```bash
python scripts/plot_figures.py
```

To compute everything again:

```bash
python scripts/compute_critical_exponents.py  # bounds on p_c(d), a few seconds
python scripts/compute_clusters.py            # N = 1 to 9, about ten minutes
python scripts/compute_large_cluster.py       # N = 64, about twenty minutes
```

| File | Content |
|---|---|
| `src/fermionic_nls/box.py` | periodic box and Fourier discretization |
| `src/fermionic_nls/minimization.py` | minimization of the energy |
| `src/fermionic_nls/search.py` | search from many initial configurations |
| `src/fermionic_nls/one_function.py` | usual NLS ground state, by a shooting method |
| `src/fermionic_nls/critical_exponent.py` | bounds on the critical exponent $p_c(d)$ |
| `scripts/` | computations and figures |
| `tests/` | tests, including exact solutions |

## Numerical method

1. **Discretization.** We use a Fourier basis in a large periodic box. The ground
   states are smooth and decay exponentially, so few points are needed: for $N = 1$
   and $p = 1.5$, the error is below $10^{-9}$ with a grid of $128 \times 128$ points.
2. **Minimization.** We write $U = S^{-1/2} X$, where $S$ is the Gram matrix of $X$.
   This enforces the orthonormality, and $X$ is free. We then use the L-BFGS method,
   with the preconditioner $(-\Delta + c)^{-1}$.
3. **Search.** The energy has several local minima. We start from many random
   clusters, and keep the lowest energy.

The energies are therefore upper bounds on $J(N)$, up to the discretization error.
Nothing proves that the states found are the global minimizers.

## Differences with the figures of the article

**Figures 2 and 3, $N = 5$ and $N = 7$.** The article shows symmetric states, computed
from a single initial configuration for each $N$. Claude Opus 5.5 found that lower energies exist in both cases.
For $N = 5$, the symmetric state is unstable: a small perturbation leads to the bent
state above. For $N = 7$, the hexagon with its center is only a local minimum. In
particular, we find $J(7)/7 < J(6)/6$, which was unclear in the article.

| $N$ | State of the article | Best state found |
|---|---|---|
| 5 | $-0.0167289$ | $-0.0167369$ |
| 6 | $-0.0168276$ | $-0.0168276$ |
| 7 | $-0.0168223$ | $-0.0168535$ |

*Values of $J(N)/N$, all computed with the new code.*

![Energies in dimension two](figures/fig3_energies_2d.png)

**Figure 1.** The iterations are now fully converged, and the peaks are slightly closer
to each other.

**Accuracy.** The initial code used finite differences, with an error of about
$10^{-5}$ on $J(N)/N$ in dimension two. The new code uses a Fourier basis, and a preconditioning method which allows for much faster convergence. 

## A large cluster

This computation is not in the article. For $N = 64$ and $p = 1.5$, the density has
marked peaks along the boundary, and smaller variations inside. In the central part, its
mean value is about $0.0029$, close to the semi-classical value
$\rho_* = 1/(36\pi^2) \approx 0.0028$ of Lemma 9. This does not settle what happens in
the limit $N \to \infty$.

![Large cluster](figures/large_cluster_2d.png)

## Citation

If you use this code, please cite the article:

```bibtex
@article{GontierLewinNazar2021,
  author  = {Gontier, David and Lewin, Mathieu and Nazar, Faizan Q.},
  title   = {The nonlinear {S}chr{\"o}dinger equation for orthonormal functions: existence of ground states},
  journal = {Arch. Rational Mech. Anal.},
  volume  = {240},
  pages   = {1203--1254},
  year    = {2021},
  doi     = {10.1007/s00205-021-01634-7}
}
```

## License and funding

The code is distributed under the [MIT license](LICENSE). The article received
funding from the European Research Council (ERC) under the European Union's Horizon
2020 research and innovation programme (grant MDFT 725528 of Mathieu Lewin).
