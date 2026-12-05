import time
import numpy as np
from mbc_cert import c_poly_mod_quad_eft, solve_and_certify


def _py_two_sum(a, b):
    x = a + b
    z = x - a
    y = (a - (x - z)) + (b - z)
    return x, y


def _py_two_prod(a, b):
    x = a * b
    c = 134217729.0
    ac = c * a
    a_hi = ac - (ac - a)
    a_lo = a - a_hi
    bc = c * b
    b_hi = bc - (bc - b)
    b_lo = b - b_hi
    y = a_lo * b_lo - (((x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo)
    return x, y


def py_poly_mod_quad_eft(P, S, P_val):
    r1 = e1 = r0 = e0 = 0.0
    for c in P:
        t, et = r1, e1
        p1, ep1 = _py_two_prod(-S, t)
        s1, es1 = _py_two_sum(r0, p1)
        r1, es2 = _py_two_sum(s1, float(c))
        e1 = (e0 + ep1 + es1 + es2) - S * et
        p0, ep0 = _py_two_prod(-P_val, t)
        r0 = p0
        e0 = ep0 - P_val * et
    res1, _ = _py_two_sum(r1, e1)
    res0, _ = _py_two_sum(r0, e0)
    return res1, res0


def run_speed_benchmark():
    print("=== 1. BENCHMARK VITESSE : C99 EFT vs PYTHON PUR EFT ===")
    print(f"{'Degré n':<10} | {'Python EFT (ms)':<18} | {'C99 EFT (ms)':<15} | {'Accélération':<12}")
    print("-" * 65)

    rng = np.random.default_rng(42)
    for deg in (50, 200, 500, 1000):
        P = rng.standard_normal(deg + 1)
        P[0] = 1.0
        S, P_val = -1.25, 0.75
        repeats = 200 if deg <= 200 else 100

        c_poly_mod_quad_eft(P, S, P_val)

        t0 = time.perf_counter()
        for _ in range(repeats):
            py_poly_mod_quad_eft(P, S, P_val)
        t_py = (time.perf_counter() - t0) * 1000.0 / repeats

        t0 = time.perf_counter()
        for _ in range(repeats):
            c_poly_mod_quad_eft(P, S, P_val)
        t_c = (time.perf_counter() - t0) * 1000.0 / repeats

        speedup = t_py / max(t_c, 1e-9)
        print(f"{deg:<10} | {t_py:<18.4f} | {t_c:<15.4f} | {speedup:>8.1f}x")


def run_certification_benchmark():
    print("\n=== 2. BENCHMARK CERTIFICATION IEEE-754 (<fenv.h>) ===")
    cases = [
        ("Racines multiples (x-1)^6 (x^2+1)^2", np.convolve(np.poly([1.0] * 6), np.poly([1j, -1j, 1j, -1j])).real),
        ("Wilkinson mis à l'échelle (n=20)", np.poly(np.linspace(-1.0, 1.0, 20))),
        ("Racines sur cercle unité (n=32)", np.poly(np.exp(1j * np.linspace(0.1, 2 * np.pi - 0.1, 32))).real),
    ]

    print(f"{'Famille de polynômes':<38} | {'Borne Certifiée Sup.':<22} | {'Statut':<10}")
    print("-" * 76)
    for name, coeffs in cases:
        res = solve_and_certify(coeffs)
        err = res["certified_upper_backward_error"]
        status = "CERTIFIED" if res["certified"] else "FAIL"
        print(f"{name:<38} | {err:<22.3e} | {status:<10}")


if __name__ == "__main__":
    run_speed_benchmark()
    run_certification_benchmark()
def run_world_scale_duel():
    from mbc_cert import solve_and_certify_c99
    print("\n=== 3. DUEL MONDIAL : mbc-cert C99+OpenMP vs numpy.roots (LAPACK) ===")
    print(f"{'Degré n':<10} | {'numpy.roots (ms)':<18} | {'mbc-cert C99 (ms)':<18} | {'Rayon Disque Cert.':<20}")
    print("-" * 74)

    for deg in (32, 64, 128, 256):
        angles = np.linspace(0.05, np.pi - 0.05, deg // 2)
        radii = 0.8 + 0.4 * np.sin(3.0 * angles)
        z_true = np.concatenate([radii * np.exp(1j * angles), radii * np.exp(-1j * angles)])
        coeffs = np.poly(z_true).real

        t0 = time.perf_counter()
        _ = np.roots(coeffs)
        t_np = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        res = solve_and_certify_c99(coeffs, max_iter=500, tol=1e-14)
        t_c99 = (time.perf_counter() - t0) * 1000.0

        print(f"{deg:<10} | {t_np:<18.3f} | {t_c99:<18.3f} | {res['max_disk_radius']:<20.3e}")
