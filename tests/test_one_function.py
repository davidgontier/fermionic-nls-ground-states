import numpy as np
import pytest
from scipy.special import beta

from fermionic_nls import critical_exponent, nls_energy
from fermionic_nls.critical_exponent import (
    lieb_thirring_bound,
    semiclassical_constant,
    thomas_fermi_energy,
)
from fermionic_nls.minimization import gaussian_bound
from fermionic_nls.one_function import ground_state_mass


@pytest.mark.parametrize("p", [1.2, 1.5, 2.0, 2.5])
def test_explicit_solution_in_dimension_one(p):
    """Q(x) = p^(1/(2p-2)) / cosh((p-1) x)^(1/(p-1)) when d = 1."""
    mass = p ** (1 / (p - 1)) / (p - 1) * beta(1 / (p - 1), 1 / 2)
    assert ground_state_mass(p, d=1) == pytest.approx(mass, rel=1e-6)


def test_cubic_equation_in_dimension_two():
    """The mass of the Townes soliton is known numerically: 11.7009."""
    assert ground_state_mass(2.0, d=2) == pytest.approx(11.7009, abs=1e-4)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_bounds_on_the_energy(d):
    """Inequality (59), and J(1) >= e_LT from Lemma 12."""
    p = 1 + 1 / d
    energy = nls_energy(p, d)
    assert thomas_fermi_energy(p, d, lieb_thirring_bound(d)) < energy
    assert energy < gaussian_bound(p, d) < 0


def test_scaling_in_the_mass():
    assert nls_energy(1.5, 1, mass=2.0) < 2 * nls_energy(1.5, 1)


@pytest.mark.parametrize(
    ("d", "exact", "gaussian"),
    [(1, 1.614, 1.612), (2, 1.530, 1.526), (3, 1.444, 1.440)],
)
def test_critical_exponents_of_the_article(d, exact, gaussian):
    """Values (13) and (60)."""
    assert critical_exponent(d) == pytest.approx(exact, abs=5e-4)
    assert critical_exponent(d, gaussian=True) == pytest.approx(gaussian, abs=5e-4)


def test_critical_exponent_with_the_lieb_thirring_conjecture():
    """Remark 23."""
    exponent = critical_exponent(3, constant=semiclassical_constant(3))
    assert exponent == pytest.approx(1.494, abs=5e-4)


def test_invalid_exponent():
    with pytest.raises(ValueError, match="1 < p"):
        nls_energy(3.5, d=1)
    assert np.isfinite(nls_energy(2.5, d=1))
