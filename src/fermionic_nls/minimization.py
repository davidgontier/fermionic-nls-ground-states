"""Direct minimization of the fermionic NLS energy.

For orthonormal functions ``u_1, ..., u_N`` and occupation numbers ``n_i`` in [0, 1],
the energy (31) is

    E = sum_i n_i int |grad u_i|^2 - (1/p) int rho^p,    rho = sum_i n_i |u_i|^2.

By Lemma 11, the minimal energy J(lambda) with mass ``lambda`` is reached with all
occupation numbers equal to one, except possibly the last one.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from fermionic_nls.box import PeriodicBox


@dataclass(frozen=True)
class State:
    """A critical point of the energy.

    Attributes
    ----------
    energy : float
        Energy of the state.
    density : ndarray
        Density ``rho``.
    orbitals : ndarray, shape (N, *box.shape)
        Orthonormal functions.
    occupations : ndarray, shape (N,)
        Occupation numbers.
    residual : float
        Norm of the gradient of the energy, among orthonormal functions.
    virial : float
        Error in the virial identity, relative to the kinetic energy.
    """

    energy: float
    density: np.ndarray
    orbitals: np.ndarray
    occupations: np.ndarray
    residual: float
    virial: float

    @property
    def mass(self) -> float:
        """Total mass ``lambda``, the number of particles."""
        return float(self.occupations.sum())


def occupation_numbers(mass: float) -> np.ndarray:
    """Occupation numbers ``(1, ..., 1, delta)`` of Lemma 11, for a given mass."""
    if mass <= 0:
        raise ValueError("The mass must be positive.")
    n_orbitals = int(np.ceil(mass - 1e-12))
    occupations = np.ones(n_orbitals)
    occupations[-1] = mass - n_orbitals + 1
    return occupations


def gaussian_orbitals(box: PeriodicBox, centers, width: float) -> np.ndarray:
    """Gaussian functions at the given centers, as an initial guess.

    They are neither normalized nor orthogonal: the minimization takes care of it.
    """
    centers = np.asarray(centers, dtype=float).reshape(-1, box.dim)
    orbitals = []
    for center in centers:
        orbital = np.ones(box.shape)
        for axis, coordinate in enumerate(center):
            distance = (box.x - coordinate + box.length / 2) % box.length
            distance -= box.length / 2
            profile = np.exp(-(distance**2) / (2 * width**2))
            shape = [-1 if i == axis else 1 for i in range(box.dim)]
            orbital = orbital * profile.reshape(shape)
        orbitals.append(orbital)
    return np.array(orbitals)


def mean_field(box: PeriodicBox, orbitals, density, p: float) -> np.ndarray:
    """Apply the operator ``H = -Laplacian - rho^(p-1)`` to the orbitals."""
    return box.minus_laplacian(orbitals) - density ** (p - 1) * orbitals


def multipliers(box: PeriodicBox, state: State, p: float) -> np.ndarray:
    """Lagrange multipliers ``mu_1 <= ... <= mu_N`` of a state, see (39)."""
    flat = state.orbitals.reshape(len(state.orbitals), -1)
    h_flat = mean_field(box, state.orbitals, state.density, p).reshape(flat.shape)
    return np.linalg.eigvalsh(flat @ h_flat.T * box.cell_volume)


class _Objective:
    """The energy as a function of unconstrained variables, with its gradient.

    Orthonormality is enforced by the change of variables ``U = S^(-1/2) X``, with
    ``S`` the Gram matrix of ``X`` (Lowdin orthonormalization). We also write
    ``X = A Y`` with ``A = (-Laplacian + shift)^(-1/2)``. This preconditioning makes
    the number of iterations independent of the grid.
    """

    def __init__(self, box, p, occupations, shift):
        self.box, self.p, self.occupations = box, p, occupations
        self.preconditioner = 1 / np.sqrt(box.k_squared + shift)

    def orbitals(self, y):
        """Return ``X``, ``U``, and the eigenvalues and eigenvectors of ``S``."""
        shape = (len(self.occupations), *self.box.shape)
        x = self.box.apply_multiplier(self.preconditioner, y.reshape(shape))
        flat = x.reshape(len(x), -1)
        eigenvalues, vectors = np.linalg.eigh(flat @ flat.T * self.box.cell_volume)
        inverse_root = (vectors / np.sqrt(eigenvalues)) @ vectors.T
        return flat, (inverse_root @ flat).reshape(shape), eigenvalues, vectors

    def density(self, u):
        return np.tensordot(self.occupations, u**2, axes=1)

    def energies(self, u, density):
        """Kinetic energy and ``int rho^p``."""
        gradients = np.tensordot(
            self.occupations, u * self.box.minus_laplacian(u), axes=1
        )
        return self.box.integrate(gradients), self.box.integrate(density**self.p)

    def __call__(self, y):
        box = self.box
        x, u, eigenvalues, vectors = self.orbitals(y)
        density = self.density(u)
        kinetic, power = self.energies(u, density)

        # Derivative with respect to U, divided by 2.
        h_u = mean_field(box, u, density, self.p).reshape(x.shape)
        d_u = self.occupations[:, None] * h_u
        # Chain rule for S^(-1/2), in the basis where S is diagonal.
        roots = np.sqrt(eigenvalues)
        loewner = 1 / (np.outer(roots, roots) * np.add.outer(roots, roots))
        b = vectors.T @ (d_u @ x.T * box.cell_volume) @ vectors
        c = vectors @ (loewner * (b + b.T) / 2) @ vectors.T
        inverse_root = (vectors / roots) @ vectors.T
        d_x = 2 * (inverse_root @ d_u) - 4 * (c @ x)

        gradient = box.apply_multiplier(self.preconditioner, d_x.reshape(u.shape))
        return kinetic - power / self.p, gradient.ravel() * box.cell_volume


def minimize_energy(
    box: PeriodicBox,
    p: float,
    initial_orbitals: np.ndarray,
    occupations=None,
    *,
    tol: float = 1e-13,
    max_iter: int = 2000,
) -> State:
    """Find a local minimum of the energy, with the L-BFGS method.

    Parameters
    ----------
    box : PeriodicBox
        Discretization.
    p : float
        Exponent, with ``1 < p < 1 + 2/dim``.
    initial_orbitals : ndarray, shape (N, *box.shape)
        Linearly independent functions, for instance from :func:`gaussian_orbitals`.
    occupations : array_like, shape (N,), optional
        Occupation numbers. They are all equal to one by default.
    tol : float
        We stop when the relative decrease of the energy in one step is below ``tol``.
    max_iter : int
        Maximal number of iterations.

    Notes
    -----
    The result depends on the initial orbitals, as the energy may have several local
    minima. See :func:`fermionic_nls.search.search_ground_state`.
    """
    if not 1 < p < 1 + 2 / box.dim:
        raise ValueError("We need 1 < p < 1 + 2/dim.")
    initial_orbitals = np.asarray(initial_orbitals, dtype=float)
    if occupations is None:
        occupations = np.ones(len(initial_orbitals))
    occupations = np.asarray(occupations, dtype=float)
    if len(occupations) != len(initial_orbitals):
        raise ValueError("We need one occupation number per orbital.")

    # |mu| gives the right order of magnitude for the shift. We estimate it with the
    # explicit bound (59) on the energy of one function.
    shift = abs(gaussian_bound(p, box.dim))
    objective = _Objective(box, p, occupations, shift)
    y = box.apply_multiplier(1 / objective.preconditioner, initial_orbitals).ravel()
    # Rescaling, so that the stopping criteria of scipy are relative to the energy.
    scale = 1 / (shift * occupations.sum())

    def scaled_objective(y):
        energy, gradient = objective(y)
        return scale * energy, scale * gradient

    result = minimize(
        scaled_objective,
        y,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": max_iter,
            "maxfun": 2 * max_iter,
            "maxcor": 20,
            "ftol": tol,
            "gtol": 1e-12,
        },
    )
    if result.nit >= max_iter:
        raise RuntimeError(f"No convergence after {max_iter} iterations.")

    _, u, _, _ = objective.orbitals(result.x)
    density = objective.density(u)
    kinetic, power = objective.energies(u, density)
    return State(
        energy=kinetic - power / p,
        density=density,
        orbitals=u,
        occupations=occupations,
        residual=_residual(box, u, density, occupations, p),
        virial=abs(1 - box.dim * (p - 1) / (2 * p) * power / kinetic),
    )


def _residual(box, u, density, occupations, p):
    """Norm of the part of ``n_i H u_i`` violating the Euler-Lagrange equations."""
    flat = u.reshape(len(u), -1)
    d_u = occupations[:, None] * mean_field(box, u, density, p).reshape(flat.shape)
    matrix = d_u @ flat.T * box.cell_volume
    remainder = d_u - (matrix + matrix.T) / 2 @ flat
    return float(np.sqrt(np.sum(remainder**2) * box.cell_volume))


def gaussian_bound(p: float, d: int) -> float:
    """Upper bound (59) on the energy J(1), given by Gaussian functions."""
    power = 2 + d - d * p
    prefactor = -d / 2 * (1 + 2 / d - p) * p ** (-(2 + d) / power)
    return prefactor * ((p - 1) / np.pi) ** (d * (p - 1) / power)
