"""Compute a large cluster in dimension two, starting from several lattices.

Usage: python scripts/compute_large_cluster.py [--help]
A cluster of 64 particles takes a few minutes for each start, on one CPU core.
"""

import os

# One thread per process: the parallelism is over the starts. This must be set before
# NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len

from fermionic_nls import (
    PeriodicBox,
    gaussian_orbitals,
    lattice_cluster,
    minimize_energy,
    random_cluster,
)

DEFAULT_OUTPUT = Path(__file__).parents[1] / "data" / "large_cluster.npz"

P = 1.5  # exponent of the nonlinearity
SPACING = 18.5  # typical distance between neighboring particles when p = 1.5
MARGIN = 42.0  # distance between the cluster and the boundary of the box
GRID_SPACING = 1.25
LATTICES = ("triangular", "snub-square", "square")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-particles", type=int, default=64)
    parser.add_argument("--n-seeds", type=int, default=1, help="seeds per lattice")
    parser.add_argument(
        "--starts", nargs="+", choices=[*LATTICES, "random"], default=LATTICES
    )
    parser.add_argument("--n-processes", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def solve(job, n_particles):
    """Local minimum of the energy, for one start."""
    seed, start = job
    rng = np.random.default_rng(seed)
    if start == "random":
        centers = random_cluster(n_particles, SPACING, 2, rng)
    else:
        centers = lattice_cluster(start, n_particles, SPACING, rng)
    length = 2 * (np.abs(centers).max() + MARGIN)
    box = PeriodicBox(next_fast_len(int(length / GRID_SPACING), real=True), length, 2)
    orbitals = gaussian_orbitals(box, centers, SPACING / 3)
    state = minimize_energy(box, P, orbitals, tol=3e-10)
    return state.energy / n_particles, length, state.density


def main():
    args = parse_arguments()
    jobs = list(product(range(args.n_seeds), args.starts))
    best_energy, energies = np.inf, []
    with ProcessPoolExecutor(args.n_processes) as pool:
        results = pool.map(partial(solve, n_particles=args.n_particles), jobs)
        for (seed, start), result in zip(jobs, results, strict=True):
            energy, length, density = result
            energies.append(energy)
            print(f"{start} (seed {seed}): J(N)/N <= {energy:.8f}", flush=True)
            if energy >= best_energy:
                continue
            # We save the best state each time it is improved.
            best_energy = energy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.output,
                p=P,
                n_particles=args.n_particles,
                energy=energy,
                start=start,
                length=length,
                density=density.astype(np.float32),
            )
    print(f"Best state saved in {args.output}")


if __name__ == "__main__":
    main()
