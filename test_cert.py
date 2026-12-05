import numpy as np
from mbc_cert import c_poly_mod_quad_eft, solve_and_certify


def test_c99_eft_division():
    poly = np.poly([1.0, 1.0, 1.0, 1.0])
    r1, r0 = c_poly_mod_quad_eft(poly, -2.0, 1.0)
    assert abs(r1) < 1e-15 and abs(r0) < 1e-15


def test_certified_multiple_and_complex():
    # (x - 1)^4 * (x^2 + 1)
    coeffs = [1.0, -4.0, 7.0, -8.0, 7.0, -4.0, 1.0]
    res = solve_and_certify(coeffs)
    assert res["certified"]
    assert res["certified_upper_backward_error"] < 1e-13


def test_certified_high_degree_wilkinson_scaled():
    roots = np.linspace(-1.0, 1.0, 20)
    coeffs = np.poly(roots)
    res = solve_and_certify(coeffs)
    assert res["certified"]
    assert res["certified_upper_backward_error"] < 1e-12
