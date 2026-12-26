"""Reproduce the four figures of the article in the folder ``figures/``.

Usage: python scripts/plot_figures.py
Figures 2 and 3 read ``data/clusters.npz`` (see ``compute_clusters.py``), and the
figure with a large cluster reads ``data/large_cluster.npz``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter

from fermionic_nls import PeriodicBox, gaussian_orbitals, minimize_energy
from fermionic_nls.minimization import occupation_numbers

ROOT = Path(__file__).parents[1]

INK, MUTED = "#191919", "#666666"
BLUE, RED = "#257de0", "#dc3c3d"

STYLE = {
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlesize": 10,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}

P_1D = 1.3  # exponent of the one-dimensional figures
SPACING_1D = 7.3  # distance between two neighboring maxima when d = 1


def save(figure, name):
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(f"Saved {path.relative_to(ROOT)}")


def solve_1d(box, mass):
    """Ground state of mass ``mass`` in dimension one."""
    occupations = occupation_numbers(mass)
    n = len(occupations)
    centers = SPACING_1D * (np.arange(n) - (n - 1) / 2)
    orbitals = gaussian_orbitals(box, centers, width=2.5)
    return minimize_energy(box, P_1D, orbitals, occupations)


def plot_density(ax, rho, length, half_width, title):
    """Plot a density of the plane, centered, with its longest axis vertical."""
    n = len(rho)
    x = (np.arange(n) - n // 2) * length / n
    mesh = np.array(np.meshgrid(x, x, indexing="ij"))
    # The clusters stay away from the boundary, so the center of mass makes sense.
    mesh -= np.tensordot(mesh, rho, axes=2)[:, None, None] / rho.sum()

    # We rotate the mesh, to put the furthest maximum at the top.
    is_maximum = (rho == maximum_filter(rho, 5, mode="wrap")) & (rho > rho.max() / 4)
    maxima = mesh[:, is_maximum]
    top = maxima[:, np.argmax(np.sum(maxima**2, axis=0))]
    norm = np.linalg.norm(top)
    c, s = top / norm if norm > 1 else (0.0, 1.0)
    horizontal, vertical = s * mesh[0] - c * mesh[1], c * mesh[0] + s * mesh[1]

    ax.contourf(horizontal, vertical, rho, levels=60, cmap="Blues")
    ax.set_facecolor(plt.get_cmap("Blues")(0))
    ax.spines[:].set_visible(False)
    window = (-half_width, half_width)
    ax.set(aspect="equal", xlim=window, ylim=window, xticks=[], yticks=[], title=title)


def figure_1():
    """Crystallization in dimension d = 1."""
    box = PeriodicBox(1000, length=200.0, dim=1)
    state = solve_1d(box, 15.0)
    figure, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    ax.plot(box.x, state.density, color=BLUE)
    ax.set(
        xlabel="$x$",
        ylabel=r"density $\rho_N$",
        xlim=(-80, 80),
        ylim=(0, None),
        title=f"$d = 1$, $p = {P_1D}$, $N = 15$",
    )
    save(figure, "fig1_density_1d")


def figure_2():
    """Densities of the best states found in dimension d = 2."""
    data = np.load(ROOT / "data" / "clusters.npz")
    figure, axes = plt.subplots(3, 3, figsize=(7, 7.6), layout="constrained")
    for ax, n, rho in zip(
        axes.flat, data["n_particles"], data["densities"], strict=True
    ):
        plot_density(ax, rho, data["length"], 48, f"$N = {n}$")
    save(figure, "fig2_densities_2d")


def figure_3():
    """Energy per particle in dimension d = 2."""
    data = np.load(ROOT / "data" / "clusters.npz")
    figure, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(
        data["n_particles"],
        1e3 * data["energies"][:, 0],
        "o-",
        color=BLUE,
        label="best state found",
    )
    ax.plot(
        data["article_sizes"],
        1e3 * data["article_energies"],
        "o",
        markerfacecolor="white",
        markeredgewidth=2,
        color=RED,
        label="states of the article",
    )
    ax.set(
        xlabel="number of particles $N$",
        ylabel=r"$J(N)/N$ ($\times 10^{-3}$)",
        xticks=data["n_particles"],
        title=f"$d = 2$, $p = {data['p']}$",
    )
    ax.legend()
    save(figure, "fig3_energies_2d")


def figure_4():
    """The functions J(lambda) and J(lambda)/lambda in dimension d = 1."""
    box = PeriodicBox(300, length=130.0, dim=1)
    masses = np.linspace(0.1, 6, 119)
    energies = np.array([solve_1d(box, mass).energy for mass in masses])
    integers = np.isclose(masses, np.round(masses))

    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    shown = masses < 2 + 1e-9
    chord = shown & integers
    left.plot([0, *masses[shown]], [0, *energies[shown]], color=BLUE)
    left.plot([0, *masses[chord]], [0, *energies[chord]], ":", color=INK, linewidth=1.2)
    left.set(xlabel=r"mass $\lambda$", ylabel=r"$J(\lambda)$", xlim=(0, 2))

    right.plot(masses, energies / masses, color=BLUE)
    right.plot(
        masses[integers],
        (energies / masses)[integers],
        "o:",
        color=INK,
        linewidth=1.2,
        markersize=4,
    )
    right.set(
        xlabel=r"mass $\lambda$",
        ylabel=r"$J(\lambda)/\lambda$",
        xlim=(0.5, 6.1),
        ylim=(-0.363, -0.275),
    )
    save(figure, "fig4_energy_1d")


def figure_large_cluster():
    """A large cluster in dimension d = 2 (not in the article)."""
    data = np.load(ROOT / "data" / "large_cluster.npz")
    n = int(data["n_particles"])
    figure, ax = plt.subplots(figsize=(6, 6.3), layout="constrained")
    title = f"$d = 2$, $p = {data['p']}$, $N = {n}$"
    plot_density(ax, data["density"], data["length"], 88, title)
    save(figure, "large_cluster_2d")


def main():
    plt.rcParams.update(STYLE)
    for figure in (figure_1, figure_2, figure_3, figure_4, figure_large_cluster):
        figure()


if __name__ == "__main__":
    main()
