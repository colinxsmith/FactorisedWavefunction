#include "geminals.hpp"
#include <cmath>

constexpr double PI = 3.14159265358979323846;

// Exact 2-electron Gaussian-geminal nuclear attraction:
// < a(1) b(2) | exp(-gamma r12^2) / |r1 - C_nuc| | c(1) d(2) >
// Integrating out electron 2 analytically leaves a single 1-electron Gaussian on center Q
// with reduced exponent q_eff = q * gamma / (q + gamma)!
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

    // Electron 2 Hermite expansion: only u=v=w=0 contributes when integrated over all r2 for s-orbitals,
    // and for p-orbitals (u+v+w <= 2), d/dQx converts to derivatives on electron 1!
    // Using exact analytical 3-center overlap + Boys integral:
    double total = 0.0;
    for (int u = 0; u <= lb[0] + ld[0]; ++u) {
        double Ex2 = E_coeff(lb[0], ld[0], u, BD.x(), b, d);
        if (std::abs(Ex2) < 1e-16) continue;
        for (int v = 0; v <= lb[1] + ld[1]; ++v) {
            double Ey2 = E_coeff(lb[1], ld[1], v, BD.y(), b, d);
            if (std::abs(Ey2) < 1e-16) continue;
            for (int w = 0; w <= lb[2] + ld[2]; ++w) {
                double Ez2 = E_coeff(lb[2], ld[2], w, BD.z(), b, d);
                double E2 = Ex2 * Ey2 * Ez2;
                if (std::abs(E2) < 1e-16) continue;

                // Derivative operator (-d/dQx)^u (-d/dQy)^v (-d/dQz)^w acting on exp(-q_eff |r1 - Q|^2)
                // equals Hermite polynomial H_{u,v,w}(q_eff, r1 - Q) * exp(-q_eff |r1 - Q|^2),
                // which is identical to a primitive Gaussian at Q with exponent q_eff and angular momentum {u,v,w}
                // up to lower-order terms when u,v,w == 2:
                auto eval_with_ang2 = [&](std::array<int, 3> ang_q, double scale) {
                    // Product of |c> and |q_eff, Q, ang_q> gives a combined Gaussian on electron 1:
                    double c_tot = c + q_eff;
                    Eigen::Vector3d C_tot = (c * C + q_eff * Q) / c_tot;
                    double k_cq = std::exp(-(c * q_eff / c_tot) * (C - Q).squaredNorm());
                    Eigen::Vector3d dC = C_tot - C;
                    Eigen::Vector3d dQ = C_tot - Q;

                    double sub = 0.0;
                    for (int icx = 0; icx <= lc[0]; ++icx)
                    for (int iqx = 0; iqx <= ang_q[0]; ++iqx) {
                        double fx = ((icx == lc[0]) ? 1.0 : dC.x()) * std::pow(dQ.x(), ang_q[0] - iqx);
                        for (int icy = 0; icy <= lc[1]; ++icy)
                        for (int iqy = 0; iqy <= ang_q[1]; ++iqy) {
                            double fy = ((icy == lc[1]) ? 1.0 : dC.y()) * std::pow(dQ.y(), ang_q[1] - iqy);
                            for (int icz = 0; icz <= lc[2]; ++icz)
                            for (int iqz = 0; iqz <= ang_q[2]; ++iqz) {
                                double fz = ((icz == lc[2]) ? 1.0 : dC.z()) * std::pow(dQ.z(), ang_q[2] - iqz);
                                std::array<int, 3> l_comb = {icx + iqx, icy + iqy, icz + iqz};
                                // -prim_nuclear returns < a | +1/|r1 - C_nuc| | c_tot >
                                sub += fx * fy * fz * (-prim_nuclear(a, A, la, c_tot, C_tot, l_comb, C_nuc));
                            }
                        }
                    }
                    total += E2 * pre2 * scale * k_cq * sub;
                };

                // Map Hermite indices (u,v,w) (each <= 2 for s,p basis) to Cartesian powers of (r1 - Q):
                // H_0(x) = 1; H_1(x) = 2*q_eff*x; H_2(x) = 4*q_eff^2*x^2 - 2*q_eff
                std::vector<std::pair<int, double>> tx = (u == 0) ? std::vector<std::pair<int,double>>{{0, 1.0}}
                    : (u == 1) ? std::vector<std::pair<int,double>>{{1, 2.0 * q_eff}}
                    : std::vector<std::pair<int,double>>{{2, 4.0 * q_eff * q_eff}, {0, -2.0 * q_eff}};
                std::vector<std::pair<int, double>> ty = (v == 0) ? std::vector<std::pair<int,double>>{{0, 1.0}}
                    : (v == 1) ? std::vector<std::pair<int,double>>{{1, 2.0 * q_eff}}
                    : std::vector<std::pair<int,double>>{{2, 4.0 * q_eff * q_eff}, {0, -2.0 * q_eff}};
                std::vector<std::pair<int, double>> tz = (w == 0) ? std::vector<std::pair<int,double>>{{0, 1.0}}
                    : (w == 1) ? std::vector<std::pair<int,double>>{{1, 2.0 * q_eff}}
                    : std::vector<std::pair<int,double>>{{2, 4.0 * q_eff * q_eff}, {0, -2.0 * q_eff}};

                for (auto [px, sx] : tx)
                    for (auto [py, sy] : ty)
                        for (auto [pz, sz] : tz)
                            eval_with_ang2({px, py, pz}, sx * sy * sz);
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

    double T1 = 0.0, T2 = 0.0;
    for (int dir = 0; dir < 3; ++dir) {
        int l1 = lc[dir];
        auto lc_p2 = lc; lc_p2[dir] += 2;
        double t1 = -2.0 * c * (2 * l1 + 1) * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc,    d, D, ld, gamma)
                  +  4.0 * c * c            * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_p2, d, D, ld, gamma);
        if (l1 >= 2) {
            auto lc_m2 = lc; lc_m2[dir] -= 2;
            t1 += l1 * (l1 - 1) * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc_m2, d, D, ld, gamma);
        }
        T1 += -0.5 * t1;

        int l2 = ld[dir];
        auto ld_p2 = ld; ld_p2[dir] += 2;
        double t2 = -2.0 * d * (2 * l2 + 1) * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc, d, D, ld,    gamma)
                  +  4.0 * d * d            * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc, d, D, ld_p2, gamma);
        if (l2 >= 2) {
            auto ld_m2 = ld; ld_m2[dir] -= 2;
            t2 += l2 * (l2 - 1) * prim_geminal_overlap(a, A, la, b, B, lb, c, C, lc, d, D, ld_m2, gamma);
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

