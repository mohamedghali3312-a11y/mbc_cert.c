# `mbc-cert` (v2.0): World-Scale Certified Polynomial Solver in C99 + OpenMP

[![MBC-Cert C99 CI](https://github.com)](https://github.com)
[![DOI](https://zenodo.org)](https://doi.org)

**Author:** Mohamed Ghali — Independent Researcher (Lormont, France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org)

## Overview

`mbc-cert` is a self-contained, LAPACK-free certified polynomial root-finding and quadratic factorization engine written in standard **C99 with OpenMP parallelization** and **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`).

Unlike standard floating-point solvers (such as `numpy.roots`) that return unverified approximations, `mbc-cert` delivers two formal mathematical guarantees:

1. **Certified Complex Inclusion Disks \(D(z_j, r_j)\):** Using complex interval Horner evaluation (`FE_DOWNWARD` / `FE_UPWARD` + `nextafter` ulp guards), the engine computes guaranteed Smith–Aberth inclusion radii:
   \[r_j = \mathrm{nextafter}\!\left(n \cdot \frac{\lvert{}P(z_j)\rvert{}_{\mathrm{hi}}}{\lvert{}P'(z_j)\rvert{}_{\mathrm{lo}}},\, +\infty\right)\]
   and verifies pairwise disk disjointness (\(\lvert{}z_i - z_j\rvert{}_{\mathrm{lo}} > r_i + r_j\)), proving the existence of one exact mathematical root inside each disk \(D(z_j, r_j)\).
2. **Certified Backward Error & High-Multiplicity Deflation:** Combines square-free \(\gcd(P, P')\) deflation with Error-Free Transformations (`TwoSum` / `TwoProd` via Veltkamp splitting) to certify real quadratic factors \(x^2 + S_j x + P_j\) to machine precision (≈ 10⁻¹⁵) even on high-multiplicity clusters.

## Benchmark Performance (C99 + OpenMP vs Pure Python EFT)

| Degree n | Pure Python EFT (ms) | C99 EFT Engine (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 50 | 0.0527 | 0.0064 | **8.2×** |
| 200 | 0.2012 | 0.0069 | **29.0×** |
| 500 | 0.5008 | 0.0087 | **57.6×** |
| 1000 | 0.9914 | 0.0114 | **86.8×** |

## Compilation & Usage

```bash
# Build native C99 + OpenMP binary and shared library
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC -shared mbc_cert.c -o libmbccert.so -lm

# Run C99 self-test, pytest suite, and benchmarks
pytest -v
python benchmark.py
```

### Python Interface

```python
from mbc_cert import solve_and_certify, solve_and_certify_c99

# 1. Certified complex inclusion disks D(z_j, r_j)
coeffs = [1.0, 0.0, -3.0, 2.0]  # (x - 1)^2 * (x + 2)
res = solve_and_certify(coeffs)
print("Certified:", res["certified"], "| Backward error:", res["certified_upper_backward_error"])
```
