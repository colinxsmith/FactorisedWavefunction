#include "geminals.hpp"
#include <cmath>
#include <algorithm>

constexpr double PI = 3.14159265358979323846;

static inline void build_hermite_geminal_1d(int tmax, int umax, double p, double q,
                                            double gamma, double Px, double Qx,
                                            double H_tab[8][8]) {
    double denom = p * q + gamma * (p + q);
    double alpha = (p * q * gamma) / denom;
    double PQ = Px - Qx;
    double I00 = (PI / std::sqrt(denom)) * std::exp(-alpha * PQ * PQ);

    int nmax = tmax + umax;
    double H[16];
    H[0] = I00;
    if (nmax >= 1) {
        double c = -2.0 * alpha;
        H[1] = c * PQ * I00;
        for (int k = 2; k <= nmax; ++k) {
            H[k] = c * PQ * H[k - 1] + (k - 1) * c * H[k - 2];
        }
    }
    for (int t = 0; t <= tmax; ++t) {
        for (int u = 0; u <= umax; ++u) {
            double sgn = (u % 2 == 0) ? 1.0 : -1.0;
            H_tab[t][u] = sgn * H[t + u];
        }
    }
}

static inline double eval_1d_overlap(int la_d, int lc_d, const double* E1,
                                     int lb_d, int ld_d, double BD_d, double b, double d,
                                     const double H_tab[8][8]) {
    int umax = lb_d + ld_d;
    double E2[8];
    for (int u = 0; u <= umax; ++u) {
        E2[u] = E_coeff(lb_d, ld_d, u, BD_d, b, d);
    }
    double sum = 0.0;
    for (int t = 0; t <= la_d + lc_d; ++t) {
        if (std::abs(E1[t]) < 1e-16) continue;
        double row = 0.0;
        for (int u = 0; u <= umax; ++u) {
            row += E2[u] * H_tab[t][u];
        }
        sum += E1[t] * row;
    }
    return sum;
}

static inline void prim_geminal_all(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma, double& s_out, double& r2_out, double& d1_out) {

    double p = a + c, q = b + d;
    Eigen::Vector3d P = (a * A + c * C) / p;
    Eigen::Vector3d Q = (b * B + d * D) / q;
    Eigen::Vector3d AC = A - C, BD = B - D, CD = C - D;

    double I0[3];
    double E1_arr[3][8];
    double H_tab[3][8][8];

    for (int dir = 0; dir < 3; ++dir) {
        int tmax = la[dir] + lc[dir] + 2;
        int umax = lb[dir] + ld[dir] + 2;
        build_hermite_geminal_1d(tmax, umax, p, q, gamma, P[dir], Q[dir], H_tab[dir]);

        for (int t = 0; t <= la[dir] + lc[dir]; ++t) {
            E1_arr[dir][t] = E_coeff(la[dir], lc[dir], t, AC[dir], a, c);
        }
        I0[dir] = eval_1d_overlap(la[dir], lc[dir], E1_arr[dir],
                                  lb[dir], ld[dir], BD[dir], b, d, H_tab[dir]);
    }

    s_out = I0[0] * I0[1] * I0[2];
    double r2_tot = 0.0, d1_tot = 0.0;

    for (int dir = 0; dir < 3; ++dir) {
        double other = (dir == 0) ? (I0[1] * I0[2])
                     : (dir == 1) ? (I0[0] * I0[2])
                                  : (I0[0] * I0[1]);
        if (std::abs(other) < 1e-18) continue;

        double R = CD[dir];
        int lca = la[dir], lcc = lc[dir], lbb = lb[dir], ldd = ld[dir];

        double E1_p1[8], E1_p2[8];
        for (int t = 0; t <= lca + lcc + 1; ++t) E1_p1[t] = E_coeff(lca, lcc + 1, t, AC[dir], a, c);
        for (int t = 0; t <= lca + lcc + 2; ++t) E1_p2[t] = E_coeff(lca, lcc + 2, t, AC[dir], a, c);

        double i00 = I0[dir];
        double i20 = eval_1d_overlap(lca, lcc + 2, E1_p2,       lbb, ldd,     BD[dir], b, d, H_tab[dir]);
        double i02 = eval_1d_overlap(lca, lcc,     E1_arr[dir], lbb, ldd + 2, BD[dir], b, d, H_tab[dir]);
        double i11 = eval_1d_overlap(lca, lcc + 1, E1_p1,       lbb, ldd + 1, BD[dir], b, d, H_tab[dir]);
        double i10 = eval_1d_overlap(lca, lcc + 1, E1_p1,       lbb, ldd,     BD[dir], b, d, H_tab[dir]);
        double i01 = eval_1d_overlap(lca, lcc,     E1_arr[dir], lbb, ldd + 1, BD[dir], b, d, H_tab[dir]);

        r2_tot += other * (i20 + i02 - 2.0 * i11 + 2.0 * R * (i10 - i01) + R * R * i00);

        double term_plus = -2.0 * c * (i20 - i11 + R * i10);
        double term_minus = 0.0;
        if (lcc > 0) {
            double E1_m1[8];
            for (int t = 0; t <= lca + lcc - 1; ++t) E1_m1[t] = E_coeff(lca, lcc - 1, t, AC[dir], a, c);
            double im1_01 = eval_1d_overlap(lca, lcc - 1, E1_m1, lbb, ldd + 1, BD[dir], b, d, H_tab[dir]);
            double im1_00 = eval_1d_overlap(lca, lcc - 1, E1_m1, lbb, ldd,     BD[dir], b, d, H_tab[dir]);
            term_minus = lcc * (i00 - im1_01 + R * im1_00);
        }
        d1_tot += other * (-2.0 * gamma * (term_plus + term_minus));
    }

    r2_out = r2_tot;
    d1_out = d1_tot;
}

double prim_geminal_overlap(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {
    double s, r2, d1;
    prim_geminal_all(a, A, la, b, B, lb, c, C, lc, d, D, ld, gamma, s, r2, d1);
    return s;
}

double prim_geminal_r2(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {
    double s, r2, d1;
    prim_geminal_all(a, A, la, b, B, lb, c, C, lc, d, D, ld, gamma, s, r2, d1);
    return r2;
}

double prim_geminal_drift(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {
    double s, r2, d1;
    prim_geminal_all(a, A, la, b, B, lb, c, C, lc, d, D, ld, gamma, s, r2, d1);
    return d1;
}

GeminalTensors build_geminal_tensors(const std::vector<BasisFunction>& basis, double gamma) {
    int N = static_cast<int>(basis.size());
    GeminalTensors gt{N,
        std::vector<double>(N * N * N * N, 0.0),
        std::vector<double>(N * N * N * N, 0.0),
        std::vector<double>(N * N * N * N, 0.0)
    };
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                for (int l = 0; l < N; ++l) {
                    double s_val = 0.0, r2_val = 0.0, d1_val = 0.0;
                    for (const auto& pi : basis[i].prims) {
                        for (const auto& pj : basis[j].prims) {
                            for (const auto& pk : basis[k].prims) {
                                for (const auto& pl : basis[l].prims) {
                                    double w = pi.coeff * pj.coeff * pk.coeff * pl.coeff;
                                    double s, r2, d1;
                                    prim_geminal_all(pi.alpha, basis[i].center, basis[i].ang,
                                                     pj.alpha, basis[j].center, basis[j].ang,
                                                     pk.alpha, basis[k].center, basis[k].ang,
                                                     pl.alpha, basis[l].center, basis[l].ang,
                                                     gamma, s, r2, d1);
                                    s_val  += w * s;
                                    r2_val += w * r2;
                                    d1_val += w * d1;
                                }
                            }
                        }
                    }
                    gt.S_gem[idx4(i,j,k,l)]  = s_val;
                    gt.R2_gem[idx4(i,j,k,l)] = r2_val;
                    gt.D1_gem[idx4(i,j,k,l)] = d1_val;
                }
            }
        }
    }
    return gt;
}
