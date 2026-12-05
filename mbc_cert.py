import ctypes
import os
import subprocess
import numpy as np


def _load_c_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, "libmbccert.so")
    c_path = os.path.join(here, "mbc_cert.c")
    if not os.path.exists(so_path):
        subprocess.run(
            ["gcc", "-O3", "-std=c99", "-fopenmp", "-frounding-math", "-fPIC", "-shared", c_path, "-o", so_path, "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(so_path)
    f64_ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")

    lib.poly_mod_quad_eft.argtypes = [
        f64_ptr, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.poly_mod_quad_eft.restype = None

    lib.solve_aberth_c99.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, ctypes.c_int, ctypes.c_double]
    lib.solve_aberth_c99.restype = ctypes.c_int

    lib.certify_root_disks.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, f64_ptr]
    lib.certify_root_disks.restype = ctypes.c_int

    lib.certify_quadratic_factors.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, ctypes.c_int]
    lib.certify_quadratic_factors.restype = ctypes.c_double
    return lib


_LIB = _load_c_lib()


def c_poly_mod_quad_eft(P, S, P_val):
    arr = np.ascontiguousarray(P, dtype=np.float64)
    r1, r0 = ctypes.c_double(0.0), ctypes.c_double(0.0)
    _LIB.poly_mod_quad_eft(arr, len(arr) - 1, float(S), float(P_val), ctypes.byref(r1), ctypes.byref(r0))
    return float(r1.value), float(r0.value)


def solve_and_certify_c99(P_coeffs, max_iter=1000, tol=1e-14):
    """Résout et certifie les disques d'inclusion complexes D(z_j, r_j) 100% en C99 + OpenMP."""
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    if len(P_orig) < 2 or abs(P_orig[0]) < 1e-300:
        raise ValueError("Coefficient dominant nul ou degré insuffisant.")
    P_norm = np.ascontiguousarray(P_orig / P_orig[0], dtype=np.float64)
    deg = len(P_norm) - 1

    z_re = np.zeros(deg, dtype=np.float64)
    z_im = np.zeros(deg, dtype=np.float64)
    radii = np.zeros(deg, dtype=np.float64)

    iters = int(_LIB.solve_aberth_c99(P_norm, deg, z_re, z_im, int(max_iter), float(tol)))
    all_disjoint = bool(_LIB.certify_root_disks(P_norm, deg, z_re, z_im, radii))
    roots = z_re + 1j * z_im

    return {
        "roots": roots,
        "certified_radii": radii,
        "max_disk_radius": float(np.max(radii)),
        "all_disks_disjoint": all_disjoint,
        "iterations": iters,
    }


def certify_blocks(P, blocks):
    arr = np.ascontiguousarray(P, dtype=np.float64)
    b = np.ascontiguousarray(blocks, dtype=np.float64)
    S_arr = np.ascontiguousarray(b[:, 0], dtype=np.float64)
    P_arr = np.ascontiguousarray(b[:, 1], dtype=np.float64)
    return float(_LIB.certify_quadratic_factors(arr, len(arr) - 1, S_arr, P_arr, len(b)))


def solve_and_certify(P_coeffs, tol=1e-13):
    """Factorise P(x) en blocs quadratiques réels via C99 Aberth-Ehrlich et certifie en IEEE-754."""
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    if len(P_orig) < 2 or abs(P_orig[0]) < 1e-15:
        raise ValueError("Coefficient dominant nul ou degré insuffisant.")
    P_norm = P_orig / P_orig[0]
    is_odd = ((len(P_norm) - 1) % 2 != 0)
    if is_odd:
        P_norm = np.append(P_norm, 0.0)

    res_c = solve_and_certify_c99(P_norm, max_iter=1200, tol=1e-14)
    z = res_c["roots"]
    n = len(z)
    used = [False] * n
    blocks = []

    for i in range(n):
        if used[i]:
            continue
        if abs(z[i].imag) > 1e-6:
            best_j, best_d = -1, np.inf
            target = np.conj(z[i])
            for j in range(i + 1, n):
                if not used[j]:
                    d = abs(z[j] - target)
                    if d < best_d:
                        best_d, best_j = d, j
            if best_j != -1:
                used[i] = used[best_j] = True
                r1, r2 = z[i], z[best_j]
                blocks.append([-(r1 + r2).real, (r1 * r2).real])

    real_idx = sorted([i for i in range(n) if not used[i]], key=lambda idx: z[idx].real)
    for k in range(0, len(real_idx) - 1, 2):
        r1, r2 = z[real_idx[k]].real, z[real_idx[k + 1]].real
        blocks.append([-(r1 + r2), r1 * r2])

    blocks = np.array(blocks, dtype=np.float64)
    cert_upper_err = certify_blocks(P_norm, blocks)
    return {
        "blocks": blocks,
        "certified_upper_backward_error": cert_upper_err,
        "certified": bool(cert_upper_err <= tol * 100.0),
        "is_odd_degree": is_odd,
        "max_disk_radius": res_c["max_disk_radius"],
        "all_disks_disjoint": res_c["all_disks_disjoint"],
    }
