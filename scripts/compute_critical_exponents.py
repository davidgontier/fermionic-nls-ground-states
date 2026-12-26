"""Print the lower bounds (13) and (60) on the critical exponents p_c(d).

Usage: python scripts/compute_critical_exponents.py
"""

from fermionic_nls import critical_exponent
from fermionic_nls.critical_exponent import semiclassical_constant


def main():
    print("d   NLS energy (13)   Gaussian bound (60)")
    for d in (1, 2, 3):
        exact, gaussian = critical_exponent(d), critical_exponent(d, gaussian=True)
        print(f"{d}   {exact:.5f}           {gaussian:.5f}")
    conjectured = critical_exponent(3, constant=semiclassical_constant(3))
    print(f"With the Lieb-Thirring conjecture, for d = 3: {conjectured:.5f}")


if __name__ == "__main__":
    main()
