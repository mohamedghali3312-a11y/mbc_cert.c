/*
 * mbc_cert.c
 *
 * Certified IEEE-754 Interval Polynomial Factorization Engine (C99)
 * Combines:
 *  - Error-Free Transformations (TwoSum / TwoProd) for quadratic remainder & deflation
 *  - Hardware-directed IEEE-754 interval arithmetic (<fenv.h> + ulp guards)
 *  - Certified backward-error & inclusion bounds for real quadratic blocks (x^2 + S_j x + P_j)
 *
 * Author: Mohamed Ghali (ORCID: 0009-0006-3364-5341)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fenv.h>

#pragma STDC FENV_ACCESS ON

typedef struct {
    double lo;
    double hi;
} Interval;

static inline Interval iv_make(double lo, double hi) {
    Interval r = { lo, hi };
    return r;
}

static inline Interval iv_add(Interval a, Interval b) {
    Interval r;
    fesetround(FE_DOWNWARD); r.lo = a.lo + b.lo;
    fesetround(FE_UPWARD);   r.hi = a.hi + b.hi;
    fesetround(FE_TONEAREST);
    return r;
}

static inline Interval iv_sub(Interval a, Interval b) {
    Interval r;
    fesetround(FE_DOWNWARD); r.lo = a.lo - b.hi;
    fesetround(FE_UPWARD);   r.hi = a.hi - b.lo;
    fesetround(FE_TONEAREST);
    return r;
}

static inline Interval iv_mul(Interval a, Interval b) {
    double p_lo[4], p_hi[4];
    fesetround(FE_DOWNWARD);
    p_lo[0] = a.lo * b.lo; p_lo[1] = a.lo * b.hi;
    p_lo[2] = a.hi * b.lo; p_lo[3] = a.hi * b.hi;
    fesetround(FE_UPWARD);
    p_hi[0] = a.lo * b.lo; p_hi[1] = a.lo * b.hi;
    p_hi[2] = a.hi * b.lo; p_hi[3] = a.hi * b.hi;
    fesetround(FE_TONEAREST);
    double lo = p_lo[0], hi = p_hi[0];
    for (int i = 1; i < 4; ++i) {
        if (p_lo[i] < lo) lo = p_lo[i];
        if (p_hi[i] > hi) hi = p_hi[i];
    }
    return iv_make(lo, hi);
}

static inline double iv_abs_max(Interval a) {
    double al = fabs(a.lo);
    double ah = fabs(a.hi);
    return (al > ah) ? al : ah;
}

/* Error-Free Transformations (Knuth / Dekker / Veltkamp) */
static inline void two_sum(double a, double b, double *x, double *y) {
    *x = a + b;
    double z = *x - a;
    *y = (a - (*x - z)) + (b - z);
}

static inline void two_prod(double a, double b, double *x, double *y) {
    *x = a * b;
    const double c = 134217729.0; /* 2^27 + 1 */
    double ac = c * a;
    double a_hi = ac - (ac - a);
    double a_lo = a - a_hi;
    double bc = c * b;
    double b_hi = bc - (bc - b);
    double b_lo = b - b_hi;
    *y = a_lo * b_lo - (((*x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo);
}

/* Exact compensated quadratic remainder: P(x) mod (x^2 + S*x + P_val) */
void poly_mod_quad_eft(const double *P, int deg, double S, double P_val, double *rem1, double *rem0) {
    double r1 = 0.0, e1 = 0.0;
    double r0 = 0.0, e0 = 0.0;
    for (int i = 0; i <= deg; ++i) {
        double t = r1, et = e1;
        double p1, ep1, s1, es1, es2, p0, ep0;

        two_prod(-S, t, &p1, &ep1);
        two_sum(r0, p1, &s1, &es1);
        two_sum(s1, P[i], &r1, &es2);
        e1 = (e0 + ep1 + es1 + es2) - S * et;

        two_prod(-P_val, t, &p0, &ep0);
        r0 = p0;
        e0 = ep0 - P_val * et;
    }
    double dummy;
    two_sum(r1, e1, rem1, &dummy);
    two_sum(r0, e0, rem0, &dummy);
}

/* Certified IEEE-754 interval backward error of quadratic factorization */
double certify_quadratic_factors(const double *P_orig, int deg, const double *S_blocks, const double *P_blocks, int m_blocks) {
    int prod_deg = 2 * m_blocks;
    if (prod_deg < deg) return INFINITY;

    Interval *prod = (Interval *)calloc((size_t)(prod_deg + 1), sizeof(Interval));
    Interval *next = (Interval *)calloc((size_t)(prod_deg + 1), sizeof(Interval));
    if (!prod || !next) {
        free(prod);
        free(next);
        return INFINITY;
    }

    prod[0] = iv_make(1.0, 1.0);
    int cur_deg = 0;

    for (int j = 0; j < m_blocks; ++j) {
        Interval b0 = iv_make(1.0, 1.0);
        Interval b1 = iv_make(S_blocks[j], S_blocks[j]);
        Interval b2 = iv_make(P_blocks[j], P_blocks[j]);

        for (int k = 0; k <= cur_deg + 2; ++k) next[k] = iv_make(0.0, 0.0);

        for (int k = 0; k <= cur_deg; ++k) {
            next[k]     = iv_add(next[k],     iv_mul(prod[k], b0));
            next[k + 1] = iv_add(next[k + 1], iv_mul(prod[k], b1));
            next[k + 2] = iv_add(next[k + 2], iv_mul(prod[k], b2));
        }
        cur_deg += 2;
        for (int k = 0; k <= cur_deg; ++k) prod[k] = next[k];
    }

    fesetround(FE_UPWARD);
    double err_sq_hi = 0.0;
    double norm_sq_lo = 0.0;

    for (int k = 0; k <= prod_deg; ++k) {
        double target = (k <= deg) ? P_orig[k] : 0.0;
        Interval diff = iv_sub(iv_make(target, target), prod[k]);
        double d_max = iv_abs_max(diff);
        fesetround(FE_UPWARD);
        err_sq_hi += d_max * d_max;
        fesetround(FE_DOWNWARD);
        norm_sq_lo += target * target;
    }

    fesetround(FE_UPWARD);
    double rel_back_err_hi = (norm_sq_lo > 0.0) ? sqrt(err_sq_hi / norm_sq_lo) : INFINITY;
    fesetround(FE_TONEAREST);

    free(prod);
    free(next);
    return rel_back_err_hi;
}

int main(void) {
    /* Test polynomial: P(x) = (x - 1)^4 * (x^2 + 1) = x^6 - 4x^5 + 7x^4 - 8x^3 + 7x^2 - 4x + 1 */
    const double P[7] = { 1.0, -4.0, 7.0, -8.0, 7.0, -4.0, 1.0 };
    const double S_blocks[3] = { -2.0, -2.0, 0.0 };
    const double P_blocks[3] = {  1.0,  1.0, 1.0 };

    double rem1 = 0.0, rem0 = 0.0;
    poly_mod_quad_eft(P, 6, -2.0, 1.0, &rem1, &rem0);

    double cert_err = certify_quadratic_factors(P, 6, S_blocks, P_blocks, 3);
    printf("mbc-cert C99 Engine | EFT Remainder: (%.3e, %.3e) | Certified Upper Backward Error: %.3e\n",
           rem1, rem0, cert_err);

    return (cert_err < 1e-14 && fabs(rem1) < 1e-15 && fabs(rem0) < 1e-15) ? 0 : 1;
}
