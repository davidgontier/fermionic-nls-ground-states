"""Lower bounds on the critical exponent p_c(d) of Theorem 3."""

import numpy as np
from scipy.optimize import brentq

from fermionic_nls.minimization import gaussian_bound
from fermionic_nls.one_function import nls_energy, sphere_area

#: Factor in the lower bound (58) on the Lieb-Thirring constant, due to R. L. Frank,
#: D. Hundertmark, M. Jex and P. T. Nam, https://arxiv.org/abs/1808.09017
FHJN_FACTOR = 0.471851


def semiclassical_constant(d: int) -> float:
    """Semi-classical constant (26)."""
    return 4 * np.pi**2 * d / (d + 2) * (d / sphere_area(d)) ** (2 / d)


def lieb_thirring_bound(d: int) -> float:
    """Lower bound (58) on the Lieb-Thirring constant."""
    return FHJN_FACTOR ** (1 / d) * semiclassical_constant(d)


def thomas_fermi_energy(p: float, d: int, constant: float) -> float:
    """Thomas-Fermi energy per particle of Lemma 9, for the given constant."""
    power = 1 + 2 / d - p
    base = d * (p - 1) / (2 * p * constant)
    return -power * d / (2 * p) * base ** ((p - 1) / power)


def critical_exponent(
    d: int, *, constant: float | None = None, gaussian: bool = False
) -> float:
    """Lower bound on p_c(d), from Section 2.5.

    Parameters
    ----------
    d : int
        Space dimension: 1, 2 or 3.
    constant : float, optional
        Lower bound on the Lieb-Thirring constant. The default is (58).
    gaussian : bool
        If True, use the explicit bound (59) instead of the exact NLS energy.
    """
    if constant is None:
        constant = lieb_thirring_bound(d)
    one_function_energy = gaussian_bound if gaussian else nls_energy

    def gap(p):
        ratio = one_function_energy(p, d) / thomas_fermi_energy(p, d, constant)
        ratio *= (2 - d * (p - 1)) / (2 * p - d * (p - 1))
        return 1 + np.sqrt(ratio) - p

    return brentq(gap, 1.2, min(2, 1 + 2 / d) - 0.02, xtol=1e-9)
