#include "integrals.hpp"
#include <cmath>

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

double boys(int m, double T) {
    if (T < 1e-12) return 1.0 / (2.0 * m + 1.0) - T / (2.0 * m + 3.0);
    if (T > 30.0) {
        double df = 1.0;
        for (int i = 1; i <= 2 * m - 1; i += 2) df *= i;
        return df * std::sqrt(PI / std::pow(T, 2 * m + 1)) / std::pow(2.0, m + 1);
    }
    double F = 0.0, exp_neg_T = std::exp(-T);
    for (int k = m + 25; k >= m; --k) {
        F = (2.0 * T * F + exp_neg_T) / (2.0 * k + 1.0);
    }
    return F;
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

static double R_hermite(int t, int u, int v, int n, double p, const Eigen::Vector3d& PC) {
    if (t == 0 && u == 0 && v == 0) {
        return std::pow(-2.0 * p, n) * boys(n, p * PC.squaredNorm());
    }
    if (t > 0) {
        double val = PC.x() * R_hermite(t - 1, u, v, n + 1, p, PC);
        if (t > 1) val += (t - 1) * R_hermite(t - 2, u, v, n + 1, p, PC);
        return val;
    }
    if (u > 0) {
        double val = PC.y() * R_hermite(0, u - 1, v, n + 1, p, PC);
        if (u > 1) val += (u - 1) * R_hermite(0, u - 2, v, n + 1, p, PC);
        return val;
    }
    double val = PC.z() * R_hermite(0, 0, v - 1, n + 1, p, PC);
    if (v > 1) val += (v - 1) * R_hermite(0, 0, v - 2, n + 1, p, PC);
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
    double val = 0.0;
    for (int t = 0; t <= la[0] + lb[0]; ++t) {
        double Ex = E_coeff(la[0], lb[0], t, Q.x(), a, b);
        for (int u = 0; u <= la[1] + lb[1]; ++u) {
            double Ey = E_coeff(la[1], lb[1], u, Q.y(), a, b);
            for (int v = 0; v <= la[2] + lb[2]; ++v) {
                val += Ex * Ey * E_coeff(la[2], lb[2], v, Q.z(), a, b) * R_hermite(t, u, v, 0, p, PC);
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

    double val = 0.0;
    for (int t = 0; t <= la[0] + lb[0]; ++t) {
        double Ex1 = E_coeff(la[0], lb[0], t, AB.x(), a, b);
        for (int u = 0; u <= la[1] + lb[1]; ++u) {
            double Ey1 = E_coeff(la[1], lb[1], u, AB.y(), a, b);
            for (int v = 0; v <= la[2] + lb[2]; ++v) {
                double E1 = Ex1 * Ey1 * E_coeff(la[2], lb[2], v, AB.z(), a, b);
                if (std::abs(E1) < 1e-15) continue;
                for (int tau = 0; tau <= lc[0] + ld[0]; ++tau) {
                    double Ex2 = E_coeff(lc[0], ld[0], tau, CD.x(), c, d);
                    for (int nu = 0; nu <= lc[1] + ld[1]; ++nu) {
                        double Ey2 = E_coeff(lc[1], ld[1], nu, CD.y(), c, d);
                        for (int phi = 0; phi <= lc[2] + ld[2]; ++phi) {
                            double E2 = Ex2 * Ey2 * E_coeff(lc[2], ld[2], phi, CD.z(), c, d);
                            if (std::abs(E2) < 1e-15) continue;
                            double sgn = ((tau + nu + phi) % 2 == 0) ? 1.0 : -1.0;
                            val += E1 * E2 * sgn * R_hermite(t + tau, u + nu, v + phi, 0, alpha, PQ);
                        }
                    }
                }
            }
        }
    }
    return val * (2.0 * std::pow(PI, 2.5)) / (p * q * std::sqrt(p + q));
}

