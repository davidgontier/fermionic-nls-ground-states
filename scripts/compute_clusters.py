"""Search for the two-dimensional ground states, and save them for Figures 2 and 3.

Usage: python scripts/compute_clusters.py [--help]
The default parameters take about ten minutes on two CPU cores.
"""

import os

# One thread per process: the parallelism is over the values of N. This must be set
# before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from fermionic_nls import (
    PeriodicBox,
    gaussian_orbitals,
    minimize_energy,
    search_ground_state,
)

DEFAULT_OUTPUT = Path(__file__).parents[1] / "data" / "clusters.npz"

P = 1.5  # exponent of the nonlinearity
SPACING = 18.5  # typical distance between neighboring particles when p = 1.5


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-max", type=int, default=9, help="largest N")
    parser.add_argument("--n-starts", type=int, default=40, help="starts for each N")
    parser.add_argument("--n-points", type=int, default=128)
    parser.add_argument("--length", type=float, default=160.0)
    parser.add_argument("--n-processes", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def best_state(n_particles, box, n_starts):
    """Best state found for N particles, and all the energies per particle."""
    states = search_ground_state(
        box, P, n_particles, spacing=SPACING, n_starts=n_starts, seed=n_particles
    )
    energies = np.array([state.energy for state in states]) / n_particles
    return states[0], energies


def article_state(n_particles, box):
    """The configurations of the article for N = 5 and N = 7.

    The minimization preserves the symmetries of the initial guess. For N = 5, two
    triangles share a vertex. For N = 7, we take a hexagon and its center.
    """
    if n_particles == 5:
        angles = np.pi / 3 * np.array([1, 2, 4, 5])
    elif n_particles == 7:
        angles = np.pi / 3 * np.arange(6)
    else:
        raise ValueError("Only N = 5 and N = 7 differ from the article.")
    ring = SPACING * np.column_stack([np.cos(angles), np.sin(angles)])
    centers = np.concatenate([np.zeros((1, 2)), ring])
    return minimize_energy(box, P, gaussian_orbitals(box, centers, SPACING / 3))


def main():
    args = parse_arguments()
    box = PeriodicBox(args.n_points, args.length, dim=2)
    sizes = np.arange(1, args.n_max + 1)
    results = {"p": P, "length": args.length, "n_particles": sizes}

    # The largest N are the slowest, so we start with them.
    search = partial(best_state, box=box, n_starts=args.n_starts)
    densities, energies = {}, {}
    with ProcessPoolExecutor(args.n_processes) as pool:
        order = [int(n) for n in sizes[::-1]]
        for n, (state, found) in zip(order, pool.map(search, order), strict=True):
            densities[n], energies[n] = state.density, found
            hits = np.count_nonzero(found - found[0] < 1e-7)
            print(
                f"N = {n}: J(N)/N <= {found[0]:.8f}, "
                f"reached from {hits} of {len(found)} starts",
                flush=True,
            )

    article_sizes = np.array([5, 7])
    article_energies = [article_state(n, box).energy / n for n in article_sizes]
    for n, energy in zip(article_sizes, article_energies, strict=True):
        print(f"Configuration of the article, N = {n}: {energy:.8f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **results,
        energies=np.array([energies[n] for n in sizes]),
        densities=np.array([densities[n] for n in sizes], dtype=np.float32),
        article_sizes=article_sizes,
        article_energies=article_energies,
    )
    print(f"Saved in {args.output}")


if __name__ == "__main__":
    main()
