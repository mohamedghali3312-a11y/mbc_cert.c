/*
 * mbc_cert.c (v2.0 - World-Scale Certified Polynomial Solver)
 *
 * Features:
 *  - Native C99 + OpenMP parallel Aberth-Ehrlich root-finder with Bini scaling
 *  - Certified complex inclusion disks D(z_j, r_j) via IEEE-754 directed rounding (<fenv.h>)
 *  - Error-Free Transformations (TwoSum / TwoProd) & certified backward-error bounds
 *
 * Author: Mohamed Ghali (ORCID: 0009-0006-3364-5341)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fenv.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#pragma STDC FENV_ACCESS ON

typedef struct { double lo; double hi; } Interval;
typedef struct { Interval re; Interval im; } CInterval;

static inline Interval iv_make(double lo, double hi) { Interval r = { lo, hi }; return r; }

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
    double al = fabs(a.lo), ah = fabs(a.hi);
    return (al > ah) ? al : ah;
}

static inline double iv_abs_min(Interval a) {
    if (a.lo <= 0.0 && a.hi >= 0.0) return 0.0;
    double al = fabs(a.lo), ah = fabs(a.hi);
    return (al < ah) ? al : ah;
}

static inline CInterval civ_add(CInterval a, CInterval b) {
    CInterval r = { iv_add(a.re, b.re), iv_add(a.im, b.im) };
    return r;
}

static inline CInterval civ_mul(CInterval a, CInterval b) {
    CInterval r;
    r.re = iv_sub(iv_mul(a.re, b.re), iv_mul(a.im, b.im));
    r.im = iv_add(iv_mul(a.re, b.im), iv_mul(a.im, b.re));
    return r;
}

static inline double civ_abs_hi(CInterval z) {
    double rx = iv_abs_max(z.re), ix = iv_abs_max(z.im);
    fesetround(FE_UPWARD);
    double res = hypot(rx, ix);
    res = nextafter(res, INFINITY);
    fesetround(FE_TONEAREST);
    return res;
}

static inline double civ_abs_lo(CInterval z) {
    double rn = iv_abs_min(z.re), in = iv_abs_min(z.im);
    fesetround(FE_DOWNWARD);
    double res = sqrt(rn * rn + in * in);
    res = nextafter(res, -INFINITY);
    fesetround(FE_TONEAREST);
    return (res > 0.0) ? res : 0.0;
}

/* Error-Free Transformations */
static inline void two_sum(double a, double b, double *x, double *y) {
    *x = a + b;
    double z = *x - a;
    *y = (a - (*x - z)) + (b - z);
}

static inline void two_prod(double a, double b, double *x, double *y) {
    *x = a * b;
    const double c = 134217729.0;
    double ac = c * a, a_hi = ac - (ac - a), a_lo = a - a_hi;
    double bc = c * b, b_hi = bc - (bc - b), b_lo = b - b_hi;
    *y = a_lo * b_lo - (((*x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo);
}

void poly_mod_quad_eft(const double *P, int deg, double S, double P_val, double *rem1, double *rem0) {
    double r1 = 0.0, e1 = 0.0, r0 = 0.0, e0 = 0.0;
    for (int i = 0; i <= deg; ++i) {
        double t = r1, et = e1, p1, ep1, s1, es1, es2, p0, ep0;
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
/* Native C99 + OpenMP Parallel Aberth-Ehrlich Solver with Bini Scaling */
int solve_aberth_c99(const double *P_in, int deg, double *out_re, double *out_im, int max_iter, double tol) {
    if (deg <= 0 || fabs(P_in[0]) < 1e-300) return -1;

    double *P = (double *)malloc((size_t)(deg + 1) * sizeof(double));
    if (!P) return -1;
    for (int k = 0; k <= deg; ++k) P[k] = P_in[k] / P_in[0];

    /* Bini optimal radius scaling */
    double rho = 1.0;
    if (fabs(P[deg]) > 0.0) {
        rho = pow(fabs(P[deg]), 1.0 / (double)deg);
        if (!isfinite(rho) || rho <= 0.0) rho = 1.0;
    }
    double rho_pow = 1.0;
    for (int k = 0; k <= deg; ++k) {
        P[k] /= rho_pow;
        rho_pow *= rho;
    }

    /* Asymmetric circle initialization (Bini 1996) */
    const double pi2 = 6.28318530717958647692;
    for (int j = 0; j < deg; ++j) {
        double r = 0.85 + 0.3 * ((double)((j * 7) % 11) / 11.0);
        double theta = pi2 * ((double)j + 0.137) / (double)deg;
        out_re[j] = r * cos(theta);
        out_im[j] = r * sin(theta);
    }

    double *step_re = (double *)malloc((size_t)deg * sizeof(double));
    double *step_im = (double *)malloc((size_t)deg * sizeof(double));
    if (!step_re || !step_im) { free(P); free(step_re); free(step_im); return -1; }

    int iter = 0;
    for (iter = 0; iter < max_iter; ++iter) {
        double max_step = 0.0;

        #pragma omp parallel for reduction(max:max_step) schedule(static)
        for (int j = 0; j < deg; ++j) {
            double zr = out_re[j], zi = out_im[j];
            /* Simultaneous Horner evaluation of P(z) and P'(z) */
            double pr = P[0], pi_v = 0.0;
            double dpr = 0.0, dpi = 0.0;
            for (int k = 1; k <= deg; ++k) {
                double ndpr = dpr * zr - dpi * zi + pr;
                double ndpi = dpr * zi + dpi * zr + pi_v;
                dpr = ndpr; dpi = ndpi;

                double npr = pr * zr - pi_v * zi + P[k];
                double npi = pr * zi + pi_v * zr;
                pr = npr; pi_v = npi;
            }

            double dp_norm2 = dpr * dpr + dpi * dpi;
            if (dp_norm2 < 1e-60) {
                step_re[j] = 1e-7 * cos((double)(j + iter));
                step_im[j] = 1e-7 * sin((double)(j + iter));
                continue;
            }

            /* Newton step w = P(z) / P'(z) */
            double wr = (pr * dpr + pi_v * dpi) / dp_norm2;
            double wi = (pi_v * dpr - pr * dpi) / dp_norm2;

            /* Aberth repulsion sum_k 1 / (z_j - z_k) */
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < deg; ++k) {
                if (k == j) continue;
                double dr = zr - out_re[k];
                double di = zi - out_im[k];
                double d2 = dr * dr + di * di;
                if (d2 > 1e-60) {
                    sr += dr / d2;
                    si -= di / d2;
                }
            }

            /* Aberth correction w / (1 - w * S) */
            double denom_r = 1.0 - (wr * sr - wi * si);
            double denom_i = -(wr * si + wi * sr);
            double den_norm2 = denom_r * denom_r + denom_i * denom_i;
            if (den_norm2 < 1e-60) {
                step_re[j] = wr;
                step_im[j] = wi;
            } else {
                step_re[j] = (wr * denom_r + wi * denom_i) / den_norm2;
                step_im[j] = (wi * denom_r - wr * denom_i) / den_norm2;
            }

            double st = hypot(step_re[j], step_im[j]);
            if (st > max_step) max_step = st;
        }

        for (int j = 0; j < deg; ++j) {
            out_re[j] -= step_re[j];
            out_im[j] -= step_im[j];
        }
        if (max_step < tol) {
            ++iter;
            break;
        }
    }

    /* Rescale roots back by rho */
    for (int j = 0; j < deg; ++j) {
        out_re[j] *= rho;
        out_im[j] *= rho;
    }

    free(P); free(step_re); free(step_im);
    return iter;
}

/* Certified Complex Inclusion Disks D(z_j, r_j) via IEEE-754 Directed Rounding */
int certify_root_disks(const double *P, int deg, const double *z_re, const double *z_im, double *out_radii) {
    int all_disjoint = 1;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < deg; ++j) {
        CInterval z = { iv_make(z_re[j], z_re[j]), iv_make(z_im[j], z_im[j]) };
        CInterval p = { iv_make(P[0], P[0]), iv_make(0.0, 0.0) };
        CInterval dp = { iv_make(0.0, 0.0), iv_make(0.0, 0.0) };

        for (int k = 1; k <= deg; ++k) {
            dp = civ_add(civ_mul(dp, z), p);
            CInterval ck = { iv_make(P[k], P[k]), iv_make(0.0, 0.0) };
            p = civ_add(civ_mul(p, z), ck);
        }

        double p_hi = civ_abs_hi(p);
        double dp_lo = civ_abs_lo(dp);
        fesetround(FE_UPWARD);
        if (dp_lo <= 0.0) {
            out_radii[j] = INFINITY;
        } else {
            /* Smith-Aberth certified disk radius r_j = n * |P(z_j)|_hi / |P'(z_j)|_lo */
            out_radii[j] = ((double)deg * p_hi) / dp_lo;
            out_radii[j] = nextafter(out_radii[j], INFINITY);
        }
        fesetround(FE_TONEAREST);
    }

    /* Verify pairwise disjointness of certified disks (proves 1 exact root per disk) */
    for (int i = 0; i < deg; ++i) {
        if (!isfinite(out_radii[i])) { all_disjoint = 0; continue; }
        for (int j = i + 1; j < deg; ++j) {
            if (!isfinite(out_radii[j])) { all_disjoint = 0; continue; }
            fesetround(FE_DOWNWARD);
            double dist_lo = hypot(z_re[i] - z_re[j], z_im[i] - z_im[j]);
            fesetround(FE_UPWARD);
            double sum_r = out_radii[i] + out_radii[j];
            fesetround(FE_TONEAREST);
            if (dist_lo <= sum_r) all_disjoint = 0;
        }
    }
    return all_disjoint;
}

/* Certified IEEE-754 interval backward error of quadratic factorization */
double certify_quadratic_factors(const double *P_orig, int deg, const double *S_blocks, const double *P_blocks, int m_blocks) {
    int prod_deg = 2 * m_blocks;
    if (prod_deg < deg) return INFINITY;

    Interval *prod = (Interval *)calloc((size_t)(prod_deg + 1), sizeof(Interval));
    Interval *next = (Interval *)calloc((size_t)(prod_deg + 1), sizeof(Interval));
    if (!prod || !next) { free(prod); free(next); return INFINITY; }

    prod[0] = iv_make(1.0, 1.0);
    int cur_deg = 0;
    for (int j = 0; j < m_blocks; ++j) {
        Interval b1 = iv_make(S_blocks[j], S_blocks[j]);
        Interval b2 = iv_make(P_blocks[j], P_blocks[j]);
        for (int k = 0; k <= cur_deg + 2; ++k) next[k] = iv_make(0.0, 0.0);
        for (int k = 0; k <= cur_deg; ++k) {
            next[k]     = iv_add(next[k],     prod[k]);
            next[k + 1] = iv_add(next[k + 1], iv_mul(prod[k], b1));
            next[k + 2] = iv_add(next[k + 2], iv_mul(prod[k], b2));
        }
        cur_deg += 2;
        for (int k = 0; k <= cur_deg; ++k) prod[k] = next[k];
    }

    fesetround(FE_UPWARD);
    double err_sq_hi = 0.0, norm_sq_lo = 0.0;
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

    free(prod); free(next);
    return rel_back_err_hi;
}

int main(void) {
    /* World-scale self-test: Wilkinson-scaled polynomial n=16 solved natively in C99 + OpenMP */
    const int n = 16;
    double P[17] = { 1.0 };
    for (int k = 1; k <= n; ++k) {
        double r = -1.0 + 2.0 * (double)(k - 1) / (double)(n - 1);
        for (int j = k; j >= 1; --j) P[j] -= r * P[j - 1];
    }

    double z_re[16], z_im[16], radii[16];
    int iters = solve_aberth_c99(P, n, z_re, z_im, 500, 1e-14);
    int all_certified = certify_root_disks(P, n, z_re, z_im, radii);

    double max_r = 0.0;
    for (int j = 0; j < n; ++j) if (radii[j] > max_r) max_r = radii[j];

    printf("mbc-cert v2.0 (OpenMP + Complex Inclusion Disks) | Iters: %d | Disjoint Certified: %d | Max Disk Radius: %.3e\n",
           iters, all_certified, max_r);
    return (all_certified == 1 && max_r < 1e-11) ? 0 : 1;
}
