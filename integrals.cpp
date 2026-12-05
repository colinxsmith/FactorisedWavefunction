#include "integrals.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

constexpr double PI = 3.14159265358979323846;

static double double_factorial(int n) {
    if (n <= 0) return 1.0;
    double res = 1.0;
    for (int i = n; i > 0; i -= 2) res *= i;
    return res;
}

void BasisFunction::normalize() {
    int lx = ang[0], ly = ang[1], lz = ang[2];
    int L = lx + ly + lz;
    double denom = double_factorial(2 * lx - 1) *
                   double_factorial(2 * ly - 1) *
                   double_factorial(2 * lz - 1);

    for (auto& p : prims) {
        double pre = std::pow(2.0 * p.alpha / PI, 0.75);
        double ang_part = std::pow(4.0 * p.alpha, 0.5 * L) / std::sqrt(denom);
        p.coeff *= pre * ang_part;
    }

    double norm = 0.0;
    for (size_t i = 0; i < prims.size(); ++i) {
        for (size_t j = 0; j < prims.size(); ++j) {
            double gamma = prims[i].alpha + prims[j].alpha;
            double ovlp = std::pow(PI / gamma, 1.5) * denom / std::pow(2.0 * gamma, L);
            norm += prims[i].coeff * prims[j].coeff * ovlp;
        }
    }
    double inv_sqrt = 1.0 / std::sqrt(norm);
    for (auto& p : prims) p.coeff *= inv_sqrt;
}

static inline void boys_array(int m_max, double T, double* F) {
    if (T < 1e-12) {
        for (int m = 0; m <= m_max; ++m) {
            F[m] = 1.0 / (2.0 * m + 1.0) - T / (2.0 * m + 3.0);
        }
        return;
    }
    if (T > 36.0) {
        F[0] = 0.5 * std::sqrt(PI / T);
        double inv_2T = 0.5 / T;
        for (int m = 0; m < m_max; ++m) {
            F[m + 1] = (2.0 * m + 1.0) * inv_2T * F[m];
        }
        return;
    }
    double exp_neg_T = std::exp(-T);
    int k_start = m_max + static_cast<int>(1.45 * T) + 14;
    double f = 0.0;
    for (int k = k_start; k >= 0; --k) {
        f = (2.0 * T * f + exp_neg_T) / (2.0 * k + 1.0);
        if (k <= m_max) F[k] = f;
    }
}

double boys(int m, double T) {
    double buf[32];
    if (m < 32) {
        boys_array(m, T, buf);
        return buf[m];
    }
    std::vector<double> v(m + 1);
    boys_array(m, T, v.data());
    return v[m];
}

double E_coeff(int i, int j, int t, double Qx, double a, double b) {
    if (t < 0 || t > i + j) return 0.0;
    double p = a + b, q = (a * b) / p;
    if (i == 0 && j == 0 && t == 0) return std::exp(-q * Qx * Qx);
    if (j == 0) {
        return (1.0 / (2.0 * p)) * E_coeff(i - 1, 0, t - 1, Qx, a, b)
             - (q * Qx / a)      * E_coeff(i - 1, 0, t,     Qx, a, b)
             + (t + 1)           * E_coeff(i - 1, 0, t + 1, Qx, a, b);
    }
    return (1.0 / (2.0 * p)) * E_coeff(i, j - 1, t - 1, Qx, a, b)
         + (q * Qx / b)      * E_coeff(i, j - 1, t,     Qx, a, b)
         + (t + 1)           * E_coeff(i, j - 1, t + 1, Qx, a, b);
}

static inline double R_hermite_fast(int t, int u, int v, int n, double p,
                                    const Eigen::Vector3d& PC, const double* F,
                                    const double* neg2p_pow) {
    if (t == 0 && u == 0 && v == 0) {
        return neg2p_pow[n] * F[n];
    }
    if (t > 0) {
        double val = PC.x() * R_hermite_fast(t - 1, u, v, n + 1, p, PC, F, neg2p_pow);
        if (t > 1) val += (t - 1) * R_hermite_fast(t - 2, u, v, n + 1, p, PC, F, neg2p_pow);
        return val;
    }
    if (u > 0) {
        double val = PC.y() * R_hermite_fast(0, u - 1, v, n + 1, p, PC, F, neg2p_pow);
        if (u > 1) val += (u - 1) * R_hermite_fast(0, u - 2, v, n + 1, p, PC, F, neg2p_pow);
        return val;
    }
    double val = PC.z() * R_hermite_fast(0, 0, v - 1, n + 1, p, PC, F, neg2p_pow);
    if (v > 1) val += (v - 1) * R_hermite_fast(0, 0, v - 2, n + 1, p, PC, F, neg2p_pow);
    return val;
}

double prim_overlap(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb) {
    Eigen::Vector3d Q = A - B;
    return E_coeff(la[0], lb[0], 0, Q.x(), a, b) *
           E_coeff(la[1], lb[1], 0, Q.y(), a, b) *
           E_coeff(la[2], lb[2], 0, Q.z(), a, b) * std::pow(PI / (a + b), 1.5);
}

double prim_kinetic(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb) {
    double term0 = b * (2 * (lb[0] + lb[1] + lb[2]) + 3) * prim_overlap(a, A, la, b, B, lb);
    double term1 = 0.0, term2 = 0.0;
    for (int dir = 0; dir < 3; ++dir) {
        auto lb_p = lb; lb_p[dir] += 2;
        term1 += -2.0 * b * b * prim_overlap(a, A, la, b, B, lb_p);
        if (lb[dir] >= 2) {
            auto lb_m = lb; lb_m[dir] -= 2;
            term2 += -0.5 * lb[dir] * (lb[dir] - 1) * prim_overlap(a, A, la, b, B, lb_m);
        }
    }
    return term0 + term1 + term2;
}

double prim_nuclear(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
                    const Eigen::Vector3d& C) {
    double p = a + b;
    Eigen::Vector3d PC = (a * A + b * B) / p - C, Q = A - B;
    int tmax = la[0] + lb[0], umax = la[1] + lb[1], vmax = la[2] + lb[2];
    int nmax = tmax + umax + vmax;

    double F[24], neg2p_pow[24];
    boys_array(nmax, p * PC.squaredNorm(), F);
    neg2p_pow[0] = 1.0;
    for (int n = 1; n <= nmax; ++n) neg2p_pow[n] = neg2p_pow[n - 1] * (-2.0 * p);

    double Ex[9], Ey[9], Ez[9];
    for (int t = 0; t <= tmax; ++t) Ex[t] = E_coeff(la[0], lb[0], t, Q.x(), a, b);
    for (int u = 0; u <= umax; ++u) Ey[u] = E_coeff(la[1], lb[1], u, Q.y(), a, b);
    for (int v = 0; v <= vmax; ++v) Ez[v] = E_coeff(la[2], lb[2], v, Q.z(), a, b);

    double val = 0.0;
    for (int t = 0; t <= tmax; ++t) {
        for (int u = 0; u <= umax; ++u) {
            double Exy = Ex[t] * Ey[u];
            for (int v = 0; v <= vmax; ++v) {
                val += Exy * Ez[v] * R_hermite_fast(t, u, v, 0, p, PC, F, neg2p_pow);
            }
        }
    }
    return -val * (2.0 * PI / p);
}

double prim_eri(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
                double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
                double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld) {
    double p = a + b, q = c + d, alpha = (p * q) / (p + q);
    Eigen::Vector3d PQ = (a * A + b * B) / p - (c * C + d * D) / q;
    Eigen::Vector3d AB = A - B, CD = C - D;

    int tmax1 = la[0] + lb[0], umax1 = la[1] + lb[1], vmax1 = la[2] + lb[2];
    int tmax2 = lc[0] + ld[0], umax2 = lc[1] + ld[1], vmax2 = lc[2] + ld[2];
    int nmax = tmax1 + tmax2 + umax1 + umax2 + vmax1 + vmax2;

    double F[24], neg2p_pow[24];
    boys_array(nmax, alpha * PQ.squaredNorm(), F);
    neg2p_pow[0] = 1.0;
    for (int n = 1; n <= nmax; ++n) neg2p_pow[n] = neg2p_pow[n - 1] * (-2.0 * alpha);

    double Ex1[9], Ey1[9], Ez1[9], Ex2[9], Ey2[9], Ez2[9];
    for (int t = 0; t <= tmax1; ++t) Ex1[t] = E_coeff(la[0], lb[0], t, AB.x(), a, b);
    for (int u = 0; u <= umax1; ++u) Ey1[u] = E_coeff(la[1], lb[1], u, AB.y(), a, b);
    for (int v = 0; v <= vmax1; ++v) Ez1[v] = E_coeff(la[2], lb[2], v, AB.z(), a, b);
    for (int tau = 0; tau <= tmax2; ++tau) Ex2[tau] = E_coeff(lc[0], ld[0], tau, CD.x(), c, d);
    for (int nu = 0; nu <= umax2; ++nu) Ey2[nu] = E_coeff(lc[1], ld[1], nu, CD.y(), c, d);
    for (int phi = 0; phi <= vmax2; ++phi) Ez2[phi] = E_coeff(lc[2], ld[2], phi, CD.z(), c, d);

    double val = 0.0;
    for (int t = 0; t <= tmax1; ++t) {
        for (int u = 0; u <= umax1; ++u) {
            double Exy1 = Ex1[t] * Ey1[u];
            for (int v = 0; v <= vmax1; ++v) {
                double E1 = Exy1 * Ez1[v];
                if (std::abs(E1) < 1e-15) continue;
                for (int tau = 0; tau <= tmax2; ++tau) {
                    for (int nu = 0; nu <= umax2; ++nu) {
                        double Exy2 = Ex2[tau] * Ey2[nu];
                        for (int phi = 0; phi <= vmax2; ++phi) {
                            double E2 = Exy2 * Ez2[phi];
                            if (std::abs(E2) < 1e-15) continue;
                            double sgn = ((tau + nu + phi) % 2 == 0) ? 1.0 : -1.0;
                            val += E1 * E2 * sgn * R_hermite_fast(
                                t + tau, u + nu, v + phi, 0, alpha, PQ, F, neg2p_pow);
                        }
                    }
                }
            }
        }
    }
    return val * (2.0 * std::pow(PI, 2.5)) / (p * q * std::sqrt(p + q));
}
