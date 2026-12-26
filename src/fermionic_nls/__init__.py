"""Ground states of the nonlinear Schrodinger equation for orthonormal functions.

Companion code of D. Gontier, M. Lewin and F. Q. Nazar, Arch. Rational Mech. Anal.
240, 2021, https://arxiv.org/abs/2002.04963. Equation numbers refer to that article.
"""

from fermionic_nls.box import PeriodicBox
from fermionic_nls.critical_exponent import critical_exponent
from fermionic_nls.minimization import State, gaussian_orbitals, minimize_energy
from fermionic_nls.one_function import nls_energy
from fermionic_nls.search import lattice_cluster, random_cluster, search_ground_state

__all__ = [
    "PeriodicBox",
    "State",
    "critical_exponent",
    "gaussian_orbitals",
    "lattice_cluster",
    "minimize_energy",
    "nls_energy",
    "random_cluster",
    "search_ground_state",
]

__version__ = "1.0.0"
