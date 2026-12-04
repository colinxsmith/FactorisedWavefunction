#include "geminals.hpp"
#include <cmath>

constexpr double PI = 3.14159265358979323846;

static double hermite_geminal_1d(int t, int u, double p, double q, double gamma, double Px, double Qx) {
    double denom = p * q + gamma * (p + q);
    double alpha = (p * q * gamma) / denom;
    double PQ = Px - Qx;
    double I00 = (PI / std::sqrt(denom)) * std::exp(-alpha * PQ * PQ);

    int n = t + u;
    if (n == 0) return I00;

    double c = -2.0 * alpha;
    double H_prev2 = 1.0;
    double H_prev1 = c * PQ;
    for (int k = 2; k <= n; ++k) {
        double H_curr = c * PQ * H_prev1 + (k - 1) * c * H_prev2;
        H_prev2 = H_prev1;
        H_prev1 = H_curr;
    }
    double sgn = (u % 2 == 0) ? 1.0 : -1.0;
    return sgn * H_prev1 * I00;
}

double prim_geminal_overlap(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {

    double p = a + c, q = b + d;
    Eigen::Vector3d P = (a * A + c * C) / p;
    Eigen::Vector3d Q = (b * B + d * D) / q;
    Eigen::Vector3d AC = A - C, BD = B - D;

    double res = 1.0;
    for (int dir = 0; dir < 3; ++dir) {
        double sum_dir = 0.0;
        for (int t = 0; t <= la[dir] + lc[dir]; ++t) {
            double E1 = E_coeff(la[dir], lc[dir], t, AC[dir], a, c);
            if (std::abs(E1) < 1e-16) continue;
            for (int u = 0; u <= lb[dir] + ld[dir]; ++u) {
                double E2 = E_coeff(lb[dir], ld[dir], u, BD[dir], b, d);
                if (std::abs(E2) < 1e-16) continue;
                sum_dir += E1 * E2 * hermite_geminal_1d(t, u, p, q, gamma, P[dir], Q[dir]);
            }
        }
        res *= sum_dir;
    }
    return res;
}

double prim_geminal_r2(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {

    double total = 0.0;
    Eigen::Vector3d CD = C - D;

    for (int dir = 0; dir < 3; ++dir) {
        auto lc_p1 = lc; lc_p1[dir] += 1;
        auto lc_p2 = lc; lc_p2[dir] += 2;
        auto ld_p1 = ld; ld_p1[dir] += 1;
        auto ld_p2 = ld; ld_p2[dir] += 2;

        double R = CD[dir];
        double I_00 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld,    gamma);
        double I_20 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p2, d, D, ld,    gamma);
        double I_02 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld_p2, gamma);
        double I_11 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p1, d, D, ld_p1, gamma);
        double I_10 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p1, d, D, ld,    gamma);
        double I_01 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld_p1, gamma);

        total += I_20 + I_02 - 2.0 * I_11 + 2.0 * R * (I_10 - I_01) + R * R * I_00;
    }
    return total;
}

double prim_geminal_drift(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {

    double total = 0.0;
    Eigen::Vector3d CD = C - D;

    for (int dir = 0; dir < 3; ++dir) {
        double R = CD[dir];
        auto ld_p1 = ld; ld_p1[dir] += 1;

        auto lc_p1 = lc; lc_p1[dir] += 1;
        auto lc_p2 = lc; lc_p2[dir] += 2;
        double term_plus = -2.0 * c * (
            prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p2, d, D, ld,    gamma)
          - prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p1, d, D, ld_p1, gamma)
          + R * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p1, d, D, ld, gamma)
        );

        double term_minus = 0.0;
        if (lc[dir] > 0) {
            auto lc_m1 = lc; lc_m1[dir] -= 1;
            term_minus = lc[dir] * (
                prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld,    gamma)
              - prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_m1, d, D, ld_p1, gamma)
              + R * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_m1, d, D, ld, gamma)
            );
        }

        total += -2.0 * gamma * (term_plus + term_minus);
    }
    return total;
}

GeminalTensors build_geminal_tensors(const std::vector<BasisFunction>& basis, double gamma) {
    int N = static_cast<int>(basis.size());
    GeminalTensors gt{N,
        std::vector<double>(N * N * N * N, 0.0),
        std::vector<double>(N * N * N * N, 0.0),
        std::vector<double>(N * N * N * N, 0.0)
    };
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                for (int l = 0; l < N; ++l) {
                    double s_val = 0.0, r2_val = 0.0, d1_val = 0.0;
                    for (const auto& pi : basis[i].prims)
                        for (const auto& pj : basis[j].prims)
                            for (const auto& pk : basis[k].prims)
                                for (const auto& pl : basis[l].prims) {
                                    double w = pi.coeff * pj.coeff * pk.coeff * pl.coeff;
                                    s_val  += w * prim_geminal_overlap(pi.alpha, basis[i].center, basis[i].ang,
                                                                       pj.alpha, basis[j].center, basis[j].ang,
                                                                       pk.alpha, basis[k].center, basis[k].ang,
                                                                       pl.alpha, basis[l].center, basis[l].ang, gamma);
                                    r2_val += w * prim_geminal_r2(pi.alpha, basis[i].center, basis[i].ang,
                                                                   pj.alpha, basis[j].center, basis[j].ang,
                                                                   pk.alpha, basis[k].center, basis[k].ang,
                                                                   pl.alpha, basis[l].center, basis[l].ang, gamma);
                                    d1_val += w * prim_geminal_drift(pi.alpha, basis[i].center, basis[i].ang,
                                                                     pj.alpha, basis[j].center, basis[j].ang,
                                                                     pk.alpha, basis[k].center, basis[k].ang,
                                                                     pl.alpha, basis[l].center, basis[l].ang, gamma);
                                }
                    gt.S_gem[idx4(i,j,k,l)]  = s_val;
                    gt.R2_gem[idx4(i,j,k,l)] = r2_val;
                    gt.D1_gem[idx4(i,j,k,l)] = d1_val;
                }
    return gt;
}

