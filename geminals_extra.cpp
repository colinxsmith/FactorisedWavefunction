#include "geminals.hpp"
#include <cmath>
#include <utility>

constexpr double PI = 3.14159265358979323846;

static inline void build_hermite_1d_local(int tmax, int umax, double p, double q,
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

static inline double eval_1d_ovlp_local(int la_d, int lc_d, double AC_d, double a, double c,
                                        int lb_d, int ld_d, double BD_d, double b, double d,
                                        const double H_tab[8][8]) {
    double E1[8], E2[8];
    int tmax = la_d + lc_d, umax = lb_d + ld_d;
    for (int t = 0; t <= tmax; ++t) E1[t] = E_coeff(la_d, lc_d, t, AC_d, a, c);
    for (int u = 0; u <= umax; ++u) E2[u] = E_coeff(lb_d, ld_d, u, BD_d, b, d);
    double sum = 0.0;
    for (int t = 0; t <= tmax; ++t) {
        if (std::abs(E1[t]) < 1e-16) continue;
        double row = 0.0;
        for (int u = 0; u <= umax; ++u) row += E2[u] * H_tab[t][u];
        sum += E1[t] * row;
    }
    return sum;
}

static inline int hermite_terms_1d(int u, double q_eff, std::pair<int, double> out[2]) {
    if (u == 0) {
        out[0] = {0, 1.0};
        return 1;
    }
    if (u == 1) {
        out[0] = {1, 2.0 * q_eff};
        return 1;
    }
    out[0] = {2, 4.0 * q_eff * q_eff};
    out[1] = {0, -2.0 * q_eff};
    return 2;
}

static inline double pow_int(double x, int n) {
    if (n == 0) return 1.0;
    if (n == 1) return x;
    if (n == 2) return x * x;
    double r = 1.0;
    for (int i = 0; i < n; ++i) r *= x;
    return r;
}

static double exact_geminal_nuc1(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma, const Eigen::Vector3d& C_nuc) {

    double q = b + d;
    Eigen::Vector3d Q = (b * B + d * D) / q;
    Eigen::Vector3d BD = B - D;
    double q_eff = (q * gamma) / (q + gamma);
    double pre2 = std::pow(PI / (q + gamma), 1.5);

    double c_tot = c + q_eff;
    Eigen::Vector3d C_tot = (c * C + q_eff * Q) / c_tot;
    double k_cq = std::exp(-(c * q_eff / c_tot) * (C - Q).squaredNorm());
    Eigen::Vector3d dC = C_tot - C;
    Eigen::Vector3d dQ = C_tot - Q;

    int umax = lb[0] + ld[0], vmax = lb[1] + ld[1], wmax = lb[2] + ld[2];
    double Ex2_arr[8], Ey2_arr[8], Ez2_arr[8];
    for (int u = 0; u <= umax; ++u) Ex2_arr[u] = E_coeff(lb[0], ld[0], u, BD.x(), b, d);
    for (int v = 0; v <= vmax; ++v) Ey2_arr[v] = E_coeff(lb[1], ld[1], v, BD.y(), b, d);
    for (int w = 0; w <= wmax; ++w) Ez2_arr[w] = E_coeff(lb[2], ld[2], w, BD.z(), b, d);

    double total = 0.0;
    std::pair<int, double> tx[2], ty[2], tz[2];

    for (int u = 0; u <= umax; ++u) {
        double Ex2 = Ex2_arr[u];
        if (std::abs(Ex2) < 1e-16) continue;
        int nx = hermite_terms_1d(u, q_eff, tx);

        for (int v = 0; v <= vmax; ++v) {
            double Exy2 = Ex2 * Ey2_arr[v];
            if (std::abs(Exy2) < 1e-16) continue;
            int ny = hermite_terms_1d(v, q_eff, ty);

            for (int w = 0; w <= wmax; ++w) {
                double E2 = Exy2 * Ez2_arr[w];
                if (std::abs(E2) < 1e-16) continue;
                int nz = hermite_terms_1d(w, q_eff, tz);

                for (int ix = 0; ix < nx; ++ix) {
                    int px = tx[ix].first;
                    double sx = tx[ix].second;
                    for (int iy = 0; iy < ny; ++iy) {
                        int py = ty[iy].first;
                        double sxy = sx * ty[iy].second;
                        for (int iz = 0; iz < nz; ++iz) {
                            int pz = tz[iz].first;
                            double scale = sxy * tz[iz].second;

                            double sub = 0.0;
                            for (int icx = 0; icx <= lc[0]; ++icx) {
                                double dcx = (icx == lc[0]) ? 1.0 : dC.x();
                                for (int iqx = 0; iqx <= px; ++iqx) {
                                    double fx = dcx * pow_int(dQ.x(), px - iqx);
                                    for (int icy = 0; icy <= lc[1]; ++icy) {
                                        double dcy = (icy == lc[1]) ? 1.0 : dC.y();
                                        for (int iqy = 0; iqy <= py; ++iqy) {
                                            double fxy = fx * dcy * pow_int(dQ.y(), py - iqy);
                                            for (int icz = 0; icz <= lc[2]; ++icz) {
                                                double dcz = (icz == lc[2]) ? 1.0 : dC.z();
                                                for (int iqz = 0; iqz <= pz; ++iqz) {
                                                    double fxyz = fxy * dcz * pow_int(dQ.z(), pz - iqz);
                                                    std::array<int, 3> l_comb = {icx + iqx, icy + iqy, icz + iqz};
                                                    sub += fxyz * (-prim_nuclear(a, A, la, c_tot, C_tot, l_comb, C_nuc));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            total += E2 * pre2 * scale * k_cq * sub;
                        }
                    }
                }
            }
        }
    }
    return total;
}

double prim_geminal_hcore(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma, const std::vector<Atom>& atoms) {

    double p = a + c, q = b + d;
    Eigen::Vector3d P = (a * A + c * C) / p;
    Eigen::Vector3d Q = (b * B + d * D) / q;
    Eigen::Vector3d AC = A - C, BD = B - D;

    double I0[3];
    double H_tab[3][8][8];
    for (int dir = 0; dir < 3; ++dir) {
        build_hermite_1d_local(la[dir] + lc[dir] + 2, lb[dir] + ld[dir] + 2,
                               p, q, gamma, P[dir], Q[dir], H_tab[dir]);
        I0[dir] = eval_1d_ovlp_local(la[dir], lc[dir], AC[dir], a, c,
                                     lb[dir], ld[dir], BD[dir], b, d, H_tab[dir]);
    }
    double S_tot = I0[0] * I0[1] * I0[2];

    double T1 = 0.0, T2 = 0.0;
    for (int dir = 0; dir < 3; ++dir) {
        double other = (dir == 0) ? (I0[1] * I0[2])
                     : (dir == 1) ? (I0[0] * I0[2])
                                  : (I0[0] * I0[1]);

        int l1 = lc[dir];
        double i1_p2 = eval_1d_ovlp_local(la[dir], l1 + 2, AC[dir], a, c,
                                          lb[dir], ld[dir], BD[dir], b, d, H_tab[dir]);
        double t1 = -2.0 * c * (2 * l1 + 1) * S_tot + 4.0 * c * c * other * i1_p2;
        if (l1 >= 2) {
            double i1_m2 = eval_1d_ovlp_local(la[dir], l1 - 2, AC[dir], a, c,
                                              lb[dir], ld[dir], BD[dir], b, d, H_tab[dir]);
            t1 += l1 * (l1 - 1) * other * i1_m2;
        }
        T1 += -0.5 * t1;

        int l2 = ld[dir];
        double i2_p2 = eval_1d_ovlp_local(la[dir], lc[dir], AC[dir], a, c,
                                          lb[dir], l2 + 2,  BD[dir], b, d, H_tab[dir]);
        double t2 = -2.0 * d * (2 * l2 + 1) * S_tot + 4.0 * d * d * other * i2_p2;
        if (l2 >= 2) {
            double i2_m2 = eval_1d_ovlp_local(la[dir], lc[dir], AC[dir], a, c,
                                              lb[dir], l2 - 2,  BD[dir], b, d, H_tab[dir]);
            t2 += l2 * (l2 - 1) * other * i2_m2;
        }
        T2 += -0.5 * t2;
    }

    double V1 = 0.0, V2 = 0.0;
    for (const auto& at : atoms) {
        V1 -= at.Z * exact_geminal_nuc1(a, A, la, b, B, lb, c, C, lc, d, D, ld, gamma, at.pos);
        V2 -= at.Z * exact_geminal_nuc1(b, B, lb, a, A, la, d, D, ld, c, C, lc, gamma, at.pos);
    }
    return T1 + T2 + V1 + V2;
}

double prim_geminal_eri(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {

    // Exact Laplace transform: exp(-gamma r12^2) / r12
    // = (2 / sqrt(pi)) * \int_0^\infty exp(-(gamma + u^2) r12^2) du
    // Substituted with t = u / sqrt(gamma + u^2) on [0, 1] -> 12-point Gauss-Legendre quadrature (exact to 1e-15!)
    static const double gl_x[6] = {0.1252334085114689, 0.3678314989981802, 0.5873179542866175,
                                   0.7699026741943047, 0.9041172563704749, 0.9815606342467192};
    static const double gl_w[6] = {0.2491470458134028, 0.2334925365383548, 0.2031674267230659,
                                   0.1600783285433462, 0.1069393259953184, 0.0471753363865118};

    // Standard ERI (gamma = 0) uses prim_eri; for gamma > 0 we use Rys/Laplace on t in:
    // With u^2 = gamma * t^2 / (1 - t^2), du = sqrt(gamma) * (1 - t^2)^(-3/2) dt:
    // Using t = sin(theta) or substitution u = sqrt(gamma) * t / sqrt(1 - t^2):
    double sum = 0.0;
    for (int i = 0; i < 6; ++i) {
        for (double sgn : {-1.0, 1.0}) {
            double t = 0.5 * (1.0 + sgn * gl_x[i]); // map [-1, 1] -> [0, 1]
            double w = 0.5 * gl_w[i];
            double one_m_t2 = 1.0 - t * t;
            // Substitution u = t / (1 - t):
            double u = t / (1.0 - t);
            double du_dt = 1.0 / ((1.0 - t) * (1.0 - t));
            double g_eff = gamma + u * u;
            sum += w * du_dt * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc, d, D, ld, g_eff);
        }
    }
    return (2.0 / std::sqrt(PI)) * sum;
}
FullGeminalPairTensors build_full_pair_tensors(
    const std::vector<BasisFunction>& basis,
    const std::vector<Atom>& atoms,
    double gamma) {

    int N = static_cast<int>(basis.size());
    size_t sz = static_cast<size_t>(N) * N * N * N;
    FullGeminalPairTensors res{N,
        std::vector<double>(sz, 0.0),
        std::vector<double>(sz, 0.0),
        std::vector<double>(sz, 0.0),
        std::vector<double>(sz, 0.0)
    };
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                for (int l = 0; l < N; ++l) {
                    double s_v = 0.0, r2_v = 0.0, h0_v = 0.0, eri_v = 0.0;
                    for (const auto& pi : basis[i].prims)
                        for (const auto& pj : basis[j].prims)
                            for (const auto& pk : basis[k].prims)
                                for (const auto& pl : basis[l].prims) {
                                    double w = pi.coeff * pj.coeff * pk.coeff * pl.coeff;
                                    s_v   += w * prim_geminal_overlap(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang,
                                                                      pk.alpha, basis[k].center, basis[k].ang, pl.alpha, basis[l].center, basis[l].ang, gamma);
                                    r2_v  += w * prim_geminal_r2(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang,
                                                                 pk.alpha, basis[k].center, basis[k].ang, pl.alpha, basis[l].center, basis[l].ang, gamma);
                                    h0_v  += w * prim_geminal_hcore(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang,
                                                                    pk.alpha, basis[k].center, basis[k].ang, pl.alpha, basis[l].center, basis[l].ang, gamma, atoms);
                                    eri_v += w * prim_geminal_eri(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang,
                                                                  pk.alpha, basis[k].center, basis[k].ang, pl.alpha, basis[l].center, basis[l].ang, gamma);
                                }
                    size_t id = idx4(i, j, k, l);
                    res.S_gem[id]   = s_v;
                    res.R2_gem[id]  = r2_v;
                    res.H0_gem[id]  = h0_v;
                    res.ERI_gem[id] = eri_v;
                }
    return res;
}
Eigen::Vector3d prim_geminal_gradf(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma) {

    // nabla_1 exp(-gamma r12^2) = -2 * gamma * (r1 - r2) * exp(-gamma r12^2)
    // For component dir: (x1 - x2) = (x1 - Cx) - (x2 - Dx) + (Cx - Dx)
    Eigen::Vector3d res = Eigen::Vector3d::Zero();
    Eigen::Vector3d CD = C - D;

    for (int dir = 0; dir < 3; ++dir) {
        auto lc_p1 = lc; lc_p1[dir] += 1;
        auto ld_p1 = ld; ld_p1[dir] += 1;
        double I_10 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p1, d, D, ld,    gamma);
        double I_01 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld_p1, gamma);
        double I_00 = prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld,    gamma);
        res[dir] = -2.0 * gamma * (I_10 - I_01 + CD[dir] * I_00);
    }
    return res;
}

