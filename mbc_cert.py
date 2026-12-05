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
            ["gcc", "-O3", "-std=c99", "-frounding-math", "-fPIC", "-shared", c_path, "-o", so_path, "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(so_path)
    lib.poly_mod_quad_eft.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.poly_mod_quad_eft.restype = None

    lib.certify_quadratic_factors.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
    ]
    lib.certify_quadratic_factors.restype = ctypes.c_double
    return lib


_LIB = _load_c_lib()


def c_poly_mod_quad_eft(P, S, P_val):
    arr = np.ascontiguousarray(P, dtype=np.float64)
    r1 = ctypes.c_double(0.0)
    r0 = ctypes.c_double(0.0)
    _LIB.poly_mod_quad_eft(arr, len(arr) - 1, float(S), float(P_val), ctypes.byref(r1), ctypes.byref(r0))
    return float(r1.value), float(r0.value)


def certify_blocks(P, blocks):
    arr = np.ascontiguousarray(P, dtype=np.float64)
    b = np.ascontiguousarray(blocks, dtype=np.float64)
    S_arr = np.ascontiguousarray(b[:, 0], dtype=np.float64)
    P_arr = np.ascontiguousarray(b[:, 1], dtype=np.float64)
    return float(_LIB.certify_quadratic_factors(arr, len(arr) - 1, S_arr, P_arr, len(b)))


def solve_and_certify(P_coeffs, tol=1e-13):
    """Factorise P(x) en blocs quadratiques réels et certifie l'erreur arrière en IEEE-754."""
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    if len(P_orig) < 2 or abs(P_orig[0]) < 1e-15:
        raise ValueError("Coefficient dominant nul ou degré insuffisant.")
    P_norm = P_orig / P_orig[0]
    is_odd = ((len(P_norm) - 1) % 2 != 0)
    if is_odd:
        P_norm = np.append(P_norm, 0.0)

    n = len(P_norm) - 1
    z = np.roots(P_norm)
    used = [False] * n
    blocks = []

    for i in range(n):
        if used[i]:
            continue
        if abs(z[i].imag) > 1e-7:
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
    }
