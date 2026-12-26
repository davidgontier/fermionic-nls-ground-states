import numpy as np
import pytest

from fermionic_nls import PeriodicBox


@pytest.mark.parametrize(("dim", "n_points"), [(1, 32), (2, 24), (3, 16)])
def test_laplacian_of_a_plane_wave(dim, n_points):
    box = PeriodicBox(n_points, length=10.0, dim=dim)
    k = 2 * np.pi / box.length * np.arange(1, dim + 1)
    phase = sum(
        k_i * x_i
        for k_i, x_i in zip(k, np.meshgrid(*[box.x] * dim, indexing="ij"), strict=True)
    )
    u = np.cos(phase)[None]
    np.testing.assert_allclose(box.minus_laplacian(u), np.sum(k**2) * u, atol=1e-11)


def test_integral_of_a_gaussian():
    box = PeriodicBox(64, length=20.0, dim=2)
    gaussian = np.exp(-(box.x[:, None] ** 2 + box.x**2))
    assert box.integrate(gaussian) == pytest.approx(np.pi, rel=1e-12)
