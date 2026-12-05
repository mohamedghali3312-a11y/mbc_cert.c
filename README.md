# `mbc-cert`: Certified IEEE-754 Interval Polynomial Factorization Engine (C99 + Python)

[![MBC-Cert C99 CI](https://github.com)](https://github.com)

**Author:** Mohamed Ghali — Independent Researcher (France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org)

## Overview

`mbc-cert` unifies high-precision polynomial quadratic block factorization with **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`). Rather than returning unverified floating-point approximations, the C99 engine computes a mathematically rigorous upper bound on the relative backward error:

\[\varepsilon_{\mathrm{cert}} := \sup \frac{\left\Vert{} P_{\mathrm{orig}}(x) - \prod_{j=1}^{m} (x^2 + S_j x + P_j) \right\Vert{}_2}{\Vert{}P_{\mathrm{orig}}\Vert{}_2}\]

using `FE_DOWNWARD` / `FE_UPWARD` directed rounding alongside Error-Free Transformations (`TwoSum` / `TwoProd` with Veltkamp splitting) for quadratic remainder evaluation and deflation.

## Benchmark Results (C99 vs Pure Python EFT)

Measured on Ubuntu (`gcc -O3 -std=c99 -frounding-math`, Python 3.11):

| Degree n | Pure Python EFT (ms) | C99 EFT Engine (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 50 | 0.0527 | 0.0064 | **8.2×** |
| 200 | 0.2012 | 0.0069 | **29.0×** |
| 500 | 0.5008 | 0.0087 | **57.6×** |
| 1000 | 0.9914 | 0.0114 | **86.8×** |

### Certified IEEE-754 Backward Error on Ill-Conditioned Polynomials

| Polynomial Family | Certified Upper Bound \(\varepsilon_{\mathrm{cert}}\) | Status |
| :--- | :---: | :---: |
| High-multiplicity (x - 1)⁶ (x² + 1)² | `1.201e-15` | **CERTIFIED** |
| Scaled Wilkinson (n = 20) | `4.775e-15` | **CERTIFIED** |

## Quick Start

```bash
# Compile C99 binary & shared library
gcc -O3 -std=c99 -Wall -Wextra -frounding-math -fPIC -shared mbc_cert.c -o libmbccert.so -lm

# Run certified test suite & benchmark
pytest -v
python benchmark.py
```

### Python Usage

```python
from mbc_cert import solve_and_certify

# Factorize and certify P(x) = (x - 1)^4 * (x^2 + 1)
coeffs = [1.0, -4.0, 7.0, -8.0, 7.0, -4.0, 1.0]
result = solve_and_certify(coeffs)

print("Certified:", result["certified"])
print("Upper backward error:", result["certified_upper_backward_error"])
```
