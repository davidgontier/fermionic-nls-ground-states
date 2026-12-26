import numpy as np
import pytest

from fermionic_nls import (
    PeriodicBox,
    gaussian_orbitals,
    lattice_cluster,
    minimize_energy,
    nls_energy,
    search_ground_state,
)
from fermionic_nls.minimization import _Objective, multipliers, occupation_numbers


def solve_1d(box, p, mass, spacing=7.0):
    occupations = occupation_numbers(mass)
    n = len(occupations)
    centers = spacing * (np.arange(n) - (n - 1) / 2)
    orbitals = gaussian_orbitals(box, centers, width=2.5)
    return minimize_energy(box, p, orbitals, occupations)


@pytest.fixture(scope="module")
def line():
    return PeriodicBox(160, length=100.0, dim=1)


@pytest.fixture(scope="module")
def plane():
    return PeriodicBox(96, length=120.0, dim=2)


def test_gradient_with_fractional_occupations():
    box = PeriodicBox(24, length=20.0, dim=1)
    objective = _Objective(box, 1.3, np.array([1.0, 1.0, 0.4]), shift=0.1)
    rng = np.random.default_rng(0)
    y, direction = rng.normal(size=(2, 3 * 24))
    step = 1e-5
    slope = objective(y + step * direction)[0] - objective(y - step * direction)[0]
    assert slope / (2 * step) == pytest.approx(objective(y)[1] @ direction, rel=1e-6)


@pytest.mark.parametrize("mass", [0.5, 1.0])
def test_one_function(line, mass):
    """For masses below one, J is the usual NLS energy (Lemma 11)."""
    state = solve_1d(line, 1.3, mass)
    assert state.energy == pytest.approx(nls_energy(1.3, 1, mass), rel=1e-5)


def test_one_function_in_two_dimensions(plane):
    state = minimize_energy(plane, 1.5, gaussian_orbitals(plane, [[0, 0]], 6.0))
    assert state.energy == pytest.approx(nls_energy(1.5, 2), rel=1e-5)


@pytest.mark.parametrize("mass", [2.0, 3.5, 5.0])
def test_properties_of_the_minimizers(line, mass):
    p = 1.3
    state = solve_1d(line, p, mass)
    n = len(state.occupations)

    flat = state.orbitals
    np.testing.assert_allclose(flat @ flat.T * line.cell_volume, np.eye(n), atol=1e-10)
    assert line.integrate(state.density) == pytest.approx(mass, rel=1e-10)
    assert state.residual < 1e-5
    assert state.virial < 1e-5

    # The multipliers are the N first eigenvalues of H (Proposition 16).
    laplacian = line.minus_laplacian(np.eye(line.n_points))
    hamiltonian = laplacian - np.diag(state.density ** (p - 1))
    eigenvalues = np.linalg.eigvalsh((hamiltonian + hamiltonian.T) / 2)
    np.testing.assert_allclose(multipliers(line, state, p), eigenvalues[:n], atol=1e-5)


def test_binding_inequality(line):
    """J(2) < 2 J(1) when p < 2 (Corollary 22)."""
    assert solve_1d(line, 1.3, 2.0).energy < 2 * nls_energy(1.3, 1)


def test_crystallization_in_dimension_one():
    """Figure 1: the density has 15 local maxima for N = 15."""
    box = PeriodicBox(300, length=200.0, dim=1)
    rho = solve_1d(box, 1.3, 15.0).density
    maxima = (rho > np.roll(rho, 1)) & (rho > np.roll(rho, -1)) & (rho > 0.01)
    assert np.count_nonzero(maxima) == 15


def test_energies_of_the_2019_computation(plane):
    """Values of Figure 3, which had an error of about 1e-5."""
    for n, energy in ((2, -0.016313), (3, -0.016605), (4, -0.016669)):
        best = search_ground_state(plane, 1.5, n, spacing=18.5, n_starts=2)[0]
        assert best.energy / n == pytest.approx(energy, abs=1.5e-5)


def test_symmetric_saddle_point(plane):
    """For N = 5 the symmetric state of Figure 2 is unstable."""
    angles = np.pi / 3 * np.array([0, 1, 2, 4, 5])
    centers = 18.5 * np.column_stack([np.cos(angles), np.sin(angles)])
    centers[0] = 0
    symmetric = minimize_energy(plane, 1.5, gaussian_orbitals(plane, centers, 6.0))
    centers += np.random.default_rng(0).normal(0, 0.1, centers.shape)
    perturbed = minimize_energy(plane, 1.5, gaussian_orbitals(plane, centers, 6.0))
    assert symmetric.residual < 1e-6
    assert perturbed.energy / 5 < symmetric.energy / 5 - 5e-6


def test_the_hexagon_is_not_the_ground_state(plane):
    """For N = 7 there is a state below the configuration of Figure 2."""
    angles = np.pi / 3 * np.arange(6)
    ring = 18.5 * np.column_stack([np.cos(angles), np.sin(angles)])
    centers = np.concatenate([np.zeros((1, 2)), ring])
    hexagon = minimize_energy(plane, 1.5, gaussian_orbitals(plane, centers, 6.0))
    best = search_ground_state(plane, 1.5, 7, spacing=18.5, n_starts=3)[0]
    assert best.energy / 7 < hexagon.energy / 7 - 2e-5


@pytest.mark.parametrize(
    ("lattice", "n_neighbors"), [("triangular", 6), ("square", 4), ("snub-square", 5)]
)
def test_lattices(lattice, n_neighbors):
    points = lattice_cluster(lattice, 60, 2.0, np.random.default_rng(0))
    assert points.shape == (60, 2)
    distances = np.linalg.norm(points[:, None] - points, axis=2)
    central = np.argmin(np.linalg.norm(points, axis=1))
    neighbors = np.isclose(distances[central], 2.0)
    assert np.count_nonzero(neighbors) == n_neighbors


def test_invalid_arguments(line):
    orbitals = gaussian_orbitals(line, [0.0], 2.5)
    with pytest.raises(ValueError, match="1 < p"):
        minimize_energy(line, 3.0, orbitals)
    with pytest.raises(ValueError, match="occupation number"):
        minimize_energy(line, 1.3, orbitals, [1.0, 0.5])
    with pytest.raises(ValueError, match="mass"):
        occupation_numbers(0.0)


def test_failure_is_not_silent(line):
    with pytest.raises(RuntimeError, match="No convergence"):
        minimize_energy(line, 1.3, gaussian_orbitals(line, [0.0], 9.0), max_iter=2)
