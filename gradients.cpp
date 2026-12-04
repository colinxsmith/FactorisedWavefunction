#include "gradients.hpp"
#include "geminals.hpp"
#include <cmath>

// Derivative of primitive Gaussian on center A with respect to A[dir]
template <typename Func>
static double deriv_center_A(
    Func&& eval_prim,
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la, int dir) {

    auto la_p1 = la; la_p1[dir] += 1;
    double res = 2.0 * a * eval_prim(a, A, la_p1);
    if (la[dir] > 0) {
        auto la_m1 = la; la_m1[dir] -= 1;
        res -= la[dir] * eval_prim(a, A, la_m1);
    }
    return res;
}

// Hellmann-Feynman derivative of <a | -1/|r - C| | b> with respect to nuclear coordinate C[dir]
// By translational invariance: d/dC <a|V_C|b> = -(d/dA + d/dB) <a|V_C|b>
static double prim_nuclear_hellmann_feynman(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    const Eigen::Vector3d& C, int dir) {

    double dA = deriv_center_A([&](double aa, const Eigen::Vector3d& AA, const std::array<int, 3>& laa) {
        return prim_nuclear(aa, AA, laa, b, B, lb, C);
    }, a, A, la, dir);

    double dB = deriv_center_A([&](double bb, const Eigen::Vector3d& BB, const std::array<int, 3>& lbb) {
        return prim_nuclear(a, A, la, bb, BB, lbb, C);
    }, b, B, lb, dir);

    return -(dA + dB);
}

std::vector<Eigen::Vector3d> compute_analytic_gradients(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const std::vector<int>& bf_atom_map,
    const Eigen::MatrixXd& P,
    const Eigen::MatrixXd& W,
    const std::vector<double>& c_gem,
    const std::vector<double>& gammas) {

    int n_atoms = static_cast<int>(atoms.size());
    int N = static_cast<int>(basis.size());
    std::vector<Eigen::Vector3d> grad(n_atoms, Eigen::Vector3d::Zero());

    // 1. Nuclear-Nuclear repulsion gradient
    for (int A = 0; A != n_atoms; ++A) {
        for (int B = 0; B != n_atoms; ++B) {
            if (A == B) continue;
            Eigen::Vector3d RAB = atoms[A].pos - atoms[B].pos;
            double r3 = std::pow(RAB.norm(), 3);
            grad[A] -= (atoms[A].Z * atoms[B].Z) * RAB / r3;
        }
    }

    // 2. One-electron gradients: Pulay (dS/dR, dT/dR, dV/dR) + Hellmann-Feynman
    for (int A = 0; A != n_atoms; ++A) {
        for (int dir = 0; dir < 3; ++dir) {
            double g1e = 0.0;
            for (int mu = 0; mu != N; ++mu) {
                for (int nu = 0; nu != N; ++nu) {
                    double p_mn = P(mu, nu);
                    double w_mn = W(mu, nu);
                    if (std::abs(p_mn) < 1e-14 && std::abs(w_mn) < 1e-14) continue;

                    for (const auto& pm : basis[mu].prims) {
                        for (const auto& pn : basis[nu].prims) {
                            double cc = pm.coeff * pn.coeff;

                            // Pulay derivative if basis function mu is centered on atom A
                            if (bf_atom_map[mu] == A) {
                                double dS = deriv_center_A([&](double a, const Eigen::Vector3d& pos, const std::array<int,3>& ang) {
                                    return prim_overlap(a, pos, ang, pn.alpha, basis[nu].center, basis[nu].ang);
                                }, pm.alpha, basis[mu].center, basis[mu].ang, dir);

                                double dT = deriv_center_A([&](double a, const Eigen::Vector3d& pos, const std::array<int,3>& ang) {
                                    return prim_kinetic(a, pos, ang, pn.alpha, basis[nu].center, basis[nu].ang);
                                }, pm.alpha, basis[mu].center, basis[mu].ang, dir);

                                double dV = 0.0;
                                for (const auto& at : atoms) {
                                    dV += at.Z * deriv_center_A([&](double a, const Eigen::Vector3d& pos, const std::array<int,3>& ang) {
                                        return prim_nuclear(a, pos, ang, pn.alpha, basis[nu].center, basis[nu].ang, at.pos);
                                    }, pm.alpha, basis[mu].center, basis[mu].ang, dir);
                                }
                                // Factor of 2 accounts for symmetric (mu, nu) + (nu, mu) Pulay contribution
                                g1e += 2.0 * cc * (p_mn * (dT + dV) - w_mn * dS);
                            }

                            // Hellmann-Feynman nuclear operator derivative on atom A
                            double dV_hf = atoms[A].Z * prim_nuclear_hellmann_feynman(
                                pm.alpha, basis[mu].center, basis[mu].ang,
                                pn.alpha, basis[nu].center, basis[nu].ang, atoms[A].pos, dir);
                            g1e += cc * p_mn * dV_hf;
                        }
                    }
                }
            }
            grad[A][dir] += g1e;
        }
    }

    // 3. Two-electron ERI + Gaussian Geminal Pulay derivatives
    for (int A = 0; A != n_atoms; ++A) {
        for (int dir = 0; dir < 3; ++dir) {
            double g2e = 0.0;
            for (int mu = 0; mu != N; ++mu) {
                if (bf_atom_map[mu] != A) continue;
                for (int nu = 0; nu != N; ++nu) {
                    for (int lam = 0; lam != N; ++lam) {
                        for (int sig = 0; sig != N; ++sig) {
                            double dens_J = P(mu, nu) * P(lam, sig);
                            double dens_K = P(mu, lam) * P(nu, sig);
                            double two_e_w = 0.5 * dens_J - 0.25 * dens_K;
                            if (std::abs(two_e_w) < 1e-13) continue;

                            for (const auto& pm : basis[mu].prims)
                                for (const auto& pn : basis[nu].prims)
                                    for (const auto& pl : basis[lam].prims)
                                        for (const auto& ps : basis[sig].prims) {
                                            double cc = pm.coeff * pn.coeff * pl.coeff * ps.coeff;
                                            double d_eri = deriv_center_A([&](double a, const Eigen::Vector3d& pos, const std::array<int,3>& ang) {
                                                return prim_eri(a, pos, ang, pn.alpha, basis[nu].center, basis[nu].ang,
                                                                pl.alpha, basis[lam].center, basis[lam].ang, ps.alpha, basis[sig].center, basis[sig].ang);
                                            }, pm.alpha, basis[mu].center, basis[mu].ang, dir);

                                            // Geminal correlation gradient contribution
                                            double d_gem = 0.0;
                                            for (size_t k = 0; k != gammas.size(); ++k) {
                                                if (std::abs(c_gem[k]) < 1e-12) continue;
                                                double gk = gammas[k];
                                                double d_lap = deriv_center_A([&](double a, const Eigen::Vector3d& pos, const std::array<int,3>& ang) {
                                                    return 4.0 * gk * gk * prim_geminal_r2(a, pos, ang, pl.alpha, basis[lam].center, basis[lam].ang,
                                                                                           pn.alpha, basis[nu].center, basis[nu].ang, ps.alpha, basis[sig].center, basis[sig].ang, gk)
                                                         - 6.0 * gk * prim_geminal_overlap(a, pos, ang, pl.alpha, basis[lam].center, basis[lam].ang,
                                                                                           pn.alpha, basis[nu].center, basis[nu].ang, ps.alpha, basis[sig].center, basis[sig].ang, gk);
                                                }, pm.alpha, basis[mu].center, basis[mu].ang, dir);
                                                d_gem -= c_gem[k] * d_lap;
                                            }
                                            // Factor of 4 accounts for all 4 equivalent index permutations of mu
                                            g2e += 4.0 * cc * two_e_w * (d_eri + d_gem);
                                        }
                        }
                    }
                }
            }
            grad[A][dir] += g2e;
        }
    }

    return grad;
}
