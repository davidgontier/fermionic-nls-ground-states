"""Search for the global minimum, from many initial configurations."""

import numpy as np

from fermionic_nls.box import PeriodicBox
from fermionic_nls.minimization import State, gaussian_orbitals, minimize_energy


def random_cluster(n_points: int, spacing: float, dim: int, rng) -> np.ndarray:
    """Random compact cluster, where neighbors are at a distance about ``spacing``.

    Each new point is placed next to a random point of the cluster.
    """
    points = [np.zeros(dim)]
    while len(points) < n_points:
        direction = rng.normal(size=dim)
        step = spacing * rng.uniform(0.85, 1.15) * direction / np.linalg.norm(direction)
        candidate = points[rng.integers(len(points))] + step
        if min(np.linalg.norm(candidate - q) for q in points) > 0.8 * spacing:
            points.append(candidate)
    return np.array(points) - np.mean(points, axis=0)


def lattice_cluster(lattice: str, n_points: int, spacing: float, rng) -> np.ndarray:
    """The points of a two-dimensional lattice closest to a random center.

    Parameters
    ----------
    lattice : {"triangular", "square", "snub-square"}
        In the snub square tiling, two squares and three triangles meet at each point.
    n_points : int
        Number of points of the cluster.
    spacing : float
        Distance between neighboring points.
    """
    if lattice == "triangular":
        basis = np.array([[1, 0], [1 / 2, np.sqrt(3) / 2]])
        motif = np.zeros((1, 2))
    elif lattice == "square":
        basis = np.eye(2)
        motif = np.zeros((1, 2))
    elif lattice == "snub-square":
        basis = (np.sqrt(2) + np.sqrt(6)) / 2 * np.eye(2)
        q = (np.sqrt(3) - 1) / 4
        motif = np.array([[q, q], [-q, -q], [0.5 + q, 0.5 - q], [0.5 - q, 0.5 + q]])
    else:
        raise ValueError(f"Unknown lattice: {lattice}")

    size = int(np.ceil(np.sqrt(n_points))) + 2
    integers = np.arange(-size, size + 1)
    cells = np.stack(np.meshgrid(integers, integers), axis=-1).reshape(-1, 1, 2)
    points = spacing * (cells + motif).reshape(-1, 2) @ basis
    center = rng.uniform(-spacing, spacing, size=2)
    distances = np.linalg.norm(points - center, axis=1)
    cluster = points[np.argsort(distances)[:n_points]]
    return cluster - cluster.mean(axis=0)


def search_ground_state(
    box: PeriodicBox,
    p: float,
    n_particles: int,
    *,
    spacing: float,
    n_starts: int,
    seed: int = 0,
) -> list[State]:
    """Local minima found from random clusters, by increasing energy.

    The first state is the candidate for the ground state. Its energy is an upper
    bound on J(N), up to the discretization error. There is no guarantee that it is
    the global minimum.
    """
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(n_starts):
        centers = random_cluster(n_particles, spacing, box.dim, rng)
        orbitals = gaussian_orbitals(box, centers, width=spacing / 3)
        states.append(minimize_energy(box, p, orbitals, tol=1e-9))
    states.sort(key=lambda state: state.energy)
    # The search uses a loose tolerance: we refine the best state.
    states[0] = minimize_energy(box, p, states[0].orbitals)
    return states
