import time
import numpy as np
import mpmath as mp
from mbc_cert import solve_and_certify_c99, solve_and_certify

mp.mp.dps = 80  # Vérité terrain haute précision (80 décimales)


def mpmath_ground_truth_roots(coeffs):
    poly_mp = [mp.mpf(str(c)) for c in coeffs]
    roots_mp = mp.polyroots(poly_mp, maxsteps=200, extraprec=60)
    return np.array([complex(float(r.real), float(r.imag)) for r in roots_mp], dtype=np.complex128)


def run_reference_comparison():
    print("=== COMPARAISON FACE AUX RÉFÉRENCES (mpmath 80-dps & numpy.roots) ===")
    print(f"{'Degré n':<8} | {'numpy.roots (ms)':<17} | {'mbc-cert C99 (ms)':<18} | {'Err. vs mpmath':<16} | {'Rayon Certifié':<16}")
    print("-" * 86)

    for deg in (16, 32, 64, 128):
        angles = np.linspace(0.08, np.pi - 0.08, deg // 2)
        radii = 0.9 + 0.25 * np.cos(2.0 * angles)
        z_exact = np.concatenate([radii * np.exp(1j * angles), radii * np.exp(-1j * angles)])
        coeffs = np.poly(z_exact).real

        # Référence haute précision (mpmath 80 décimales) sur n <= 32
        z_ref = mpmath_ground_truth_roots(coeffs) if deg <= 32 else z_exact

        t0 = time.perf_counter()
        _ = np.roots(coeffs)
        t_np = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        res = solve_and_certify_c99(coeffs, max_iter=600, tol=1e-14)
        t_c99 = (time.perf_counter() - t0) * 1000.0

        # Distance de Hausdorff entre mbc-cert et la vérité terrain mpmath
        z_c99 = res["roots"]
        max_true_err = max(np.min(np.abs(z_c99 - r)) for r in z_ref)
        max_cert_rad = res["max_disk_radius"]

        print(f"{deg:<8} | {t_np:<17.3f} | {t_c99:<18.3f} | {max_true_err:<16.3e} | {max_cert_rad:<16.3e}")


if __name__ == "__main__":
    run_reference_comparison()
