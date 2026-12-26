"""Periodic box and Fourier discretization, in any dimension."""

import numpy as np
from scipy import fft


class PeriodicBox:
    """Uniform grid on the periodic box ``[-length/2, length/2)^dim``.

    The ground states decay exponentially, so the periodic problem in a large box is
    an exponentially good approximation of the problem in the whole space. They are
    also smooth, so the Fourier discretization converges faster than any power of the
    grid spacing.

    Functions are arrays whose last ``dim`` axes are the space axes.

    Parameters
    ----------
    n_points : int
        Number of grid points per direction.
    length : float
        Side length of the box.
    dim : int
        Space dimension.
    """

    def __init__(self, n_points: int, length: float, dim: int):
        self.n_points, self.length, self.dim = n_points, length, dim
        self.shape = (n_points,) * dim
        self.spacing = length / n_points
        self.cell_volume = self.spacing**dim
        self.x = (np.arange(n_points) - n_points // 2) * self.spacing

        k = 2 * np.pi * fft.fftfreq(n_points, self.spacing)
        k_half = 2 * np.pi * fft.rfftfreq(n_points, self.spacing)
        momenta = np.meshgrid(*[k] * (dim - 1), k_half, indexing="ij")
        #: Symbol of ``-Laplacian``, for the real Fourier transform.
        self.k_squared = sum(component**2 for component in momenta)

    def apply_multiplier(self, multiplier: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Apply a real Fourier multiplier to each function in ``u``."""
        axes = tuple(range(-self.dim, 0))
        return fft.irfftn(multiplier * fft.rfftn(u, axes=axes), s=self.shape, axes=axes)

    def minus_laplacian(self, u: np.ndarray) -> np.ndarray:
        """Compute ``-Laplacian u``."""
        return self.apply_multiplier(self.k_squared, u)

    def integrate(self, f: np.ndarray) -> float:
        """Integral of ``f`` over the box."""
        return float(np.sum(f) * self.cell_volume)
