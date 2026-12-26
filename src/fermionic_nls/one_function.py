"""The usual NLS ground state (one function), by a shooting method.

Up to dilations, the ground state is the positive radial solution of

    -Q'' - (d-1)/r Q' - Q^(2p-1) + Q = 0,    Q'(0) = 0,    Q -> 0 at infinity.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma


def sphere_area(d: int) -> float:
    """Area of the unit sphere of R^d."""
    return 2 * np.pi ** (d / 2) / gamma(d / 2)


def _shoot(initial_value, p, d, r_max=80.0):
    """Integrate the equation until ``Q`` vanishes or starts to increase.

    Returns whether ``Q`` vanished, and the integral of ``r^(d-1) Q^2``.
    """

    def equation(r, y):
        q, dq, _ = y
        return [
            dq,
            -(d - 1) / r * dq - abs(q) ** (2 * p - 2) * q + q,
            q**2 * r ** (d - 1),
        ]

    def vanishes(r, y):
        return y[0]

    def increases(r, y):
        return y[1]

    vanishes.terminal = increases.terminal = True
    increases.direction = 1

    # Taylor expansion at the origin, where the equation is singular.
    r_0 = 1e-6
    curvature = (initial_value - initial_value ** (2 * p - 1)) / d
    start = [
        initial_value + curvature * r_0**2 / 2,
        curvature * r_0,
        initial_value**2 * r_0**d / d,
    ]
    solution = solve_ivp(
        equation,
        [r_0, r_max],
        start,
        events=[vanishes, increases],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    return solution.t_events[0].size > 0, solution.y[2, -1]


def ground_state_mass(p: float, d: int) -> float:
    """Mass ``int Q^2`` of the positive solution of ``-Q'' ... + Q = 0``."""
    # If Q(0) is too large, then Q vanishes. If it is too small, Q oscillates around 1.
    low, high = 1.0 + 1e-9, 2.0
    while not _shoot(high, p, d)[0]:
        low, high = high, 2 * high
        if high > 1e3:
            raise RuntimeError(f"No solution found for p = {p} and d = {d}.")
    while (middle := (low + high) / 2) not in (low, high):
        if _shoot(middle, p, d)[0]:
            high = middle
        else:
            low = middle
    return sphere_area(d) * _shoot(low, p, d)[1]


def nls_energy(p: float, d: int, mass: float = 1.0) -> float:
    """Minimal energy I(d, p, mass) of one function, see (5) and (6)."""
    if not 1 < p < 1 + 2 / d:
        raise ValueError("We need 1 < p < 1 + 2/d.")
    exponent = 2 / d * (p - 1) / (1 + 2 / d - p)
    # The energy of Q comes from the virial identity (44), with mu = -1.
    ratio = (2 - d * (p - 1)) / (2 * p - d * (p - 1))
    return -ratio * ground_state_mass(p, d) ** (-exponent) * mass ** (1 + exponent)
