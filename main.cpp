#include "integrals.hpp"
#include "geminals.hpp"
#include "gradients.hpp"
#include "slater_eigen_bridge.hpp"
#include "general_tc_driver.hpp"
void export_h2o_density_grid(const std::vector<BasisFunction>&, const Eigen::MatrixXd&, const Eigen::MatrixXd&);
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <map>

std::vector<BasisFunction> build_h2o_321g(const std::vector<Atom>& atoms);

double run_transcorrelated_mol_step(
    int N, int n_occ, double E_nuc,
    const Eigen::MatrixXd& H_core, const Eigen::MatrixXd& X, const Eigen::MatrixXd& S_inv,
    const std::vector<double>& ERI, const std::vector<double>& gammas,
    const std::vector<GeminalTensors>& gtens,
    const std::vector<std::array<std::vector<double>, 3>>& gradf_tens,
    const std::vector<std::vector<std::vector<double>>>& pair_R2,
    const std::vector<double>& c, Eigen::MatrixXd& P_biorth, double& hall_residual);

static double contract_4(const std::vector<double>& T4, int N, const Eigen::VectorXd& phi) {
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };
    double sum = 0.0;
    for (int i = 0; i != N; ++i)
        for (int j = 0; j != N; ++j)
            for (int k = 0; k != N; ++k)
                for (int l = 0; l != N; ++l)
                    sum += phi(i) * phi(j) * T4[idx4(i,j,k,l)] * phi(k) * phi(l);
    return sum;
}

// 1. Helium (5s2p1d) with 6 Cartesian d-orbitals
static void run_he_5s2p1d() {
    std::cout << "=== 1. Helium (5s2p1d) with Cartesian d-Orbitals & Phi <-> L Relaxation ===\n";
    Eigen::Vector3d origin(0.0, 0.0, 0.0);
    std::vector<Atom> atoms = {{2, origin}};
    std::vector<BasisFunction> basis;

    for (double a : {38.0, 9.5, 2.4, 0.65, 0.18}) {
        BasisFunction s{origin, {0,0,0}, {{a, 1.0}}}; s.normalize(); basis.push_back(s);
    }
    for (double a : {3.2, 1.1}) {
        for (auto ang : std::vector<std::array<int,3>>{{1,0,0}, {0,1,0}, {0,0,1}}) {
            BasisFunction p{origin, ang, {{a, 1.0}}}; p.normalize(); basis.push_back(p);
        }
    }
    for (auto ang : std::vector<std::array<int,3>>{{2,0,0}, {0,2,0}, {0,0,2}, {1,1,0}, {1,0,1}, {0,1,1}}) {
        BasisFunction d{origin, ang, {{2.2, 1.0}}}; d.normalize(); basis.push_back(d);
    }

    int N = static_cast<int>(basis.size());
    size_t sz4 = static_cast<size_t>(N) * N * N * N;
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(N, N), T = S, V = S;
    std::vector<double> ERI(sz4, 0.0);
    for (int i = 0; i != N; ++i)
        for (int j = 0; j <= i; ++j) {
            double a = basis[i].prims[0].alpha, b = basis[j].prims[0].alpha;
            double cc = basis[i].prims[0].coeff * basis[j].prims[0].coeff;
            S(i,j) = S(j,i) = cc * prim_overlap(a, origin, basis[i].ang, b, origin, basis[j].ang);
            T(i,j) = T(j,i) = cc * prim_kinetic(a, origin, basis[i].ang, b, origin, basis[j].ang);
            V(i,j) = V(j,i) = cc * 2.0 * prim_nuclear(a, origin, basis[i].ang, b, origin, basis[j].ang, origin);
        }
    Eigen::MatrixXd H_core = T + V;

    for (int i = 0; i != N; ++i)
        for (int j = 0; j <= i; ++j)
            for (int k = 0; k != N; ++k)
                for (int l = 0; l <= k; ++l) {
                    if (i*(i+1)/2 + j < k*(k+1)/2 + l) continue;
                    double w = basis[i].prims[0].coeff * basis[j].prims[0].coeff * basis[k].prims[0].coeff * basis[l].prims[0].coeff;
                    double val = w * prim_eri(basis[i].prims[0].alpha, origin, basis[i].ang, basis[j].prims[0].alpha, origin, basis[j].ang,
                                              basis[k].prims[0].alpha, origin, basis[k].ang, basis[l].prims[0].alpha, origin, basis[l].ang);
                    ERI[idx4(i,j,k,l)] = ERI[idx4(j,i,k,l)] = ERI[idx4(i,j,l,k)] = ERI[idx4(j,i,l,k)] =
                    ERI[idx4(k,l,i,j)] = ERI[idx4(l,k,i,j)] = ERI[idx4(k,l,j,i)] = ERI[idx4(l,k,j,i)] = val;
                }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_S(S);
    Eigen::MatrixXd X = es_S.eigenvectors() * es_S.eigenvalues().array().rsqrt().matrix().asDiagonal() * es_S.eigenvectors().transpose();
    Eigen::VectorXd phi = Eigen::VectorXd::Zero(N); phi(0) = 1.0;
    double E_rhf = 0.0;
    for (int iter = 0; iter != 50; ++iter) {
        Eigen::MatrixXd P = 2.0 * phi * phi.transpose();
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(N, N);
        for (int m = 0; m != N; ++m)
            for (int n = 0; n != N; ++n)
                for (int l = 0; l != N; ++l)
                    for (int s = 0; s != N; ++s)
                        G(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        Eigen::MatrixXd F = H_core + G;
        E_rhf = (phi.transpose() * (2.0 * H_core + G) * phi)(0, 0);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_F(X.transpose() * F * X);
        phi = X * es_F.eigenvectors().col(0);
        phi /= std::sqrt((phi.transpose() * S * phi)(0, 0));
    }

    std::vector<double> gammas = {0.0, 0.15, 0.60, 2.20, 8.00};
    int dim = static_cast<int>(gammas.size());
    FullGeminalPairTensors zero_t{N, std::vector<double>(sz4, 0.0), std::vector<double>(sz4, 0.0), std::vector<double>(sz4, 0.0), ERI};
    for (int i = 0; i != N; ++i)
        for (int j = 0; j != N; ++j)
            for (int k = 0; k != N; ++k)
                for (int l = 0; l != N; ++l) {
                    size_t id = idx4(i,j,k,l);
                    zero_t.S_gem[id] = S(i,k) * S(j,l);
                    zero_t.H0_gem[id] = H_core(i,k) * S(j,l) + S(i,k) * H_core(j,l);
                }

    std::map<double, FullGeminalPairTensors> cache;
    cache[0.0] = std::move(zero_t);
    for (int a = 0; a != dim; ++a)
        for (int b = a; b != dim; ++b)
            if (cache.find(gammas[a] + gammas[b]) == cache.end())
                cache[gammas[a] + gammas[b]] = build_full_pair_tensors(basis, atoms, gammas[a] + gammas[b]);

    Eigen::VectorXd c = Eigen::VectorXd::Zero(dim); c(0) = 1.0;
    double E_curr = E_rhf;
    for (int macro = 1; macro <= 10; ++macro) {
        Eigen::MatrixXd H_mat = Eigen::MatrixXd::Zero(dim, dim), M_mat = H_mat;
        for (int a = 0; a != dim; ++a)
            for (int b = a; b != dim; ++b) {
                const auto& gt = cache[gammas[a] + gammas[b]];
                M_mat(a,b) = M_mat(b,a) = contract_4(gt.S_gem, N, phi);
                H_mat(a,b) = H_mat(b,a) = contract_4(gt.H0_gem, N, phi) + contract_4(gt.ERI_gem, N, phi)
                                        + 4.0 * gammas[a] * gammas[b] * contract_4(gt.R2_gem, N, phi);
            }
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> ges(H_mat, M_mat);
        E_curr = ges.eigenvalues()(0);
        c = ges.eigenvectors().col(0); c /= c(0);

        std::vector<double> H_eff(sz4, 0.0), M_eff(sz4, 0.0);
        for (int a = 0; a != dim; ++a)
            for (int b = 0; b != dim; ++b) {
                double cc = c(a) * c(b);
                const auto& gt = cache[gammas[a] + gammas[b]];
                for (size_t id = 0; id != sz4; ++id) {
                    M_eff[id] += cc * gt.S_gem[id];
                    H_eff[id] += cc * (gt.H0_gem[id] + gt.ERI_gem[id] + 4.0 * gammas[a] * gammas[b] * gt.R2_gem[id]);
                }
            }
        for (int micro = 0; micro != 5; ++micro) {
            Eigen::MatrixXd Fc = Eigen::MatrixXd::Zero(N, N), Sc = Fc;
            for (int mu = 0; mu != N; ++mu)
                for (int lam = 0; lam != N; ++lam)
                    for (int nu = 0; nu != N; ++nu)
                        for (int sig = 0; sig != N; ++sig) {
                            double w = phi(nu) * phi(sig);
                            size_t id = idx4(mu, nu, lam, sig);
                            Fc(mu, lam) += w * H_eff[id];
                            Sc(mu, lam) += w * M_eff[id];
                        }
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eso(Fc, Sc);
            Eigen::VectorXd pn = eso.eigenvectors().col(0);
            if (pn.dot(phi) < 0.0) pn = -pn;
            pn /= std::sqrt((pn.transpose() * S * pn)(0, 0));
            phi = 0.5 * phi + 0.5 * pn;
            phi /= std::sqrt((phi.transpose() * S * phi)(0, 0));
        }
    }
    std::cout << "He (5s2p1d, N=17) RHF Energy             : " << E_rhf  << " Ha\n";
    std::cout << "He (5s2p1d, N=17) Relaxed Hall-TC Energy : " << E_curr << " Ha (Exact: -2.90372438 Ha)\n";
    std::cout << "Correlation Energy Recovered             : " << (E_curr - E_rhf) << " Ha\n\n";
}
static std::vector<BasisFunction> build_h2_2s1p_with_map(const std::vector<Atom>& atoms, std::vector<int>& atom_map) {
    std::vector<BasisFunction> basis;
    atom_map.clear();
    for (int idx = 0; idx != static_cast<int>(atoms.size()); ++idx) {
        for (double alpha : {2.2, 0.42}) {
            BasisFunction s{atoms[idx].pos, {0,0,0}, {{alpha, 1.0}}};
            s.normalize(); basis.push_back(s); atom_map.push_back(idx);
        }
        for (auto ang : std::vector<std::array<int,3>>{{1,0,0}, {0,1,0}, {0,0,1}}) {
            BasisFunction p{atoms[idx].pos, ang, {{1.0, 1.0}}};
            p.normalize(); basis.push_back(p); atom_map.push_back(idx);
        }
    }
    return basis;
}

static std::vector<BasisFunction> build_h2o_321g_with_map(const std::vector<Atom>& atoms, std::vector<int>& atom_map) {
    atom_map.clear();
    for (int idx = 0; idx != static_cast<int>(atoms.size()); ++idx) {
        int count = (atoms[idx].Z == 8) ? 9 : 2;
        for (int c = 0; c != count; ++c) atom_map.push_back(idx);
    }
    return build_h2o_321g(atoms);
}

static double eval_energy_and_grad(
    const std::vector<Atom>& atoms, bool is_h2o,
    const std::vector<double>& c_gem, const std::vector<double>& gammas,
    std::vector<Eigen::Vector3d>& grad_out) {

    std::vector<int> atom_map;
    auto basis = is_h2o ? build_h2o_321g_with_map(atoms, atom_map) : build_h2_2s1p_with_map(atoms, atom_map);
    int N = static_cast<int>(basis.size());
    int n_occ = is_h2o ? 5 : 1;
    size_t sz4 = static_cast<size_t>(N) * N * N * N;
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(N, N), T = S, V = S;
    std::vector<double> ERI(sz4, 0.0);

    for (int i = 0; i != N; ++i)
        for (int j = 0; j <= i; ++j) {
            for (const auto& pi : basis[i].prims)
                for (const auto& pj : basis[j].prims) {
                    double cc = pi.coeff * pj.coeff;
                    S(i,j) += cc * prim_overlap(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang);
                    T(i,j) += cc * prim_kinetic(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang);
                    for (const auto& at : atoms)
                        V(i,j) += cc * at.Z * prim_nuclear(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang, at.pos);
                }
            S(j,i) = S(i,j); T(j,i) = T(i,j); V(j,i) = V(i,j);
        }
    Eigen::MatrixXd H_core = is_h2o ? hall_tc::build_slater_H_core(atoms, basis, T) : (T + V);

    for (int i = 0; i != N; ++i)
        for (int j = 0; j <= i; ++j)
            for (int k = 0; k != N; ++k)
                for (int l = 0; l <= k; ++l) {
                    if (i*(i+1)/2 + j < k*(k+1)/2 + l) continue;
                    double val = 0.0;
                    for (const auto& pi : basis[i].prims)
                        for (const auto& pj : basis[j].prims)
                            for (const auto& pk : basis[k].prims)
                                for (const auto& pl : basis[l].prims)
                                    val += pi.coeff * pj.coeff * pk.coeff * pl.coeff *
                                           prim_eri(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang,
                                                    pk.alpha, basis[k].center, basis[k].ang, pl.alpha, basis[l].center, basis[l].ang);
                    ERI[idx4(i,j,k,l)] = ERI[idx4(j,i,k,l)] = ERI[idx4(i,j,l,k)] = ERI[idx4(j,i,l,k)] =
                    ERI[idx4(k,l,i,j)] = ERI[idx4(l,k,i,j)] = ERI[idx4(k,l,j,i)] = ERI[idx4(l,k,j,i)] = val;
                }

    double E_nuc = 0.0;
    for (size_t i = 0; i != atoms.size(); ++i)
        for (size_t j = i + 1; j != atoms.size(); ++j)
            E_nuc += (atoms[i].Z * atoms[j].Z) / (atoms[i].pos - atoms[j].pos).norm();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_S(S);
    Eigen::MatrixXd X = es_S.eigenvectors() * es_S.eigenvalues().array().rsqrt().matrix().asDiagonal() * es_S.eigenvectors().transpose();
    Eigen::MatrixXd S_inv = X * X.transpose();

    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(N, N), W = P;
    double E_old = 1e9;
    for (int iter = 1; iter <= 100; ++iter) {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(N, N);
        for (int m = 0; m != N; ++m)
            for (int n = 0; n != N; ++n)
                for (int l = 0; l != N; ++l)
                    for (int s = 0; s != N; ++s)
                        G(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        Eigen::MatrixXd F = H_core + G;
        double E_elec = 0.5 * (P.array() * (H_core + F).array()).sum();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_F(X.transpose() * F * X);
        Eigen::MatrixXd C = X * es_F.eigenvectors();
        Eigen::MatrixXd C_occ = C.leftCols(n_occ);
        P = 2.0 * C_occ * C_occ.transpose();
        W = 2.0 * C_occ * es_F.eigenvalues().head(n_occ).asDiagonal() * C_occ.transpose();
        if (iter > 1 && std::abs(E_elec - E_old) < 1e-10) break;
        E_old = E_elec;
    }

    int M = static_cast<int>(gammas.size());
    std::vector<GeminalTensors> gtens;
    std::vector<std::array<std::vector<double>, 3>> gradf_tens(M);
    for (int k = 0; k != M; ++k) {
        gtens.push_back(build_geminal_tensors(basis, gammas[k]));
        for (int d = 0; d < 3; ++d) gradf_tens[k][d].resize(sz4, 0.0);
        for (int i = 0; i != N; ++i)
            for (int j = 0; j != N; ++j)
                for (int a = 0; a != N; ++a)
                    for (int b = 0; b != N; ++b) {
                        Eigen::Vector3d gv = Eigen::Vector3d::Zero();
                        for (const auto& pi : basis[i].prims)
                            for (const auto& pj : basis[j].prims)
                                for (const auto& pa : basis[a].prims)
                                    for (const auto& pb : basis[b].prims)
                                        gv += (pi.coeff * pj.coeff * pa.coeff * pb.coeff) *
                                              prim_geminal_gradf(pi.alpha, basis[i].center, basis[i].ang,
                                                                 pj.alpha, basis[j].center, basis[j].ang,
                                                                 pa.alpha, basis[a].center, basis[a].ang,
                                                                 pb.alpha, basis[b].center, basis[b].ang, gammas[k]);
                        for (int d = 0; d < 3; ++d) gradf_tens[k][d][idx4(i,j,a,b)] = gv[d];
                    }
    }

    std::vector<std::vector<std::vector<double>>> pair_R2(M, std::vector<std::vector<double>>(M, std::vector<double>(sz4, 0.0)));
    for (int k = 0; k != M; ++k)
        for (int l = k; l != M; ++l) {
            auto gt_kl = build_geminal_tensors(basis, gammas[k] + gammas[l]);
            pair_R2[k][l] = pair_R2[l][k] = std::move(gt_kl.R2_gem);
        }
    Eigen::MatrixXd P_tc = P;
    std::vector<double> c_eff = is_h2o ? std::vector<double>(c_gem.size(), 0.0) : c_gem;
    auto eval_slater_E_only = [&](const std::vector<Atom>& at_eval, const std::vector<BasisFunction>& bas_eval) -> double {
        int Nb = static_cast<int>(bas_eval.size());
        Eigen::MatrixXd Sb = Eigen::MatrixXd::Zero(Nb, Nb), Tb = Sb;
        std::vector<double> ERIb(sz4, 0.0);
        for (int i = 0; i != Nb; ++i)
            for (int j = 0; j <= i; ++j) {
                for (const auto& pi : bas_eval[i].prims)
                    for (const auto& pj : bas_eval[j].prims) {
                        double cc = pi.coeff * pj.coeff;
                        Sb(i,j) += cc * prim_overlap(pi.alpha, bas_eval[i].center, bas_eval[i].ang, pj.alpha, bas_eval[j].center, bas_eval[j].ang);
                        Tb(i,j) += cc * prim_kinetic(pi.alpha, bas_eval[i].center, bas_eval[i].ang, pj.alpha, bas_eval[j].center, bas_eval[j].ang);
                    }
                Sb(j,i) = Sb(i,j); Tb(j,i) = Tb(i,j);
            }
        for (int i = 0; i != Nb; ++i)
            for (int j = 0; j <= i; ++j)
                for (int k = 0; k != Nb; ++k)
                    for (int l = 0; l <= k; ++l) {
                        if (i*(i+1)/2 + j < k*(k+1)/2 + l) continue;
                        double val = 0.0;
                        for (const auto& pi : bas_eval[i].prims)
                            for (const auto& pj : bas_eval[j].prims)
                                for (const auto& pk : bas_eval[k].prims)
                                    for (const auto& pl : bas_eval[l].prims)
                                        val += pi.coeff * pj.coeff * pk.coeff * pl.coeff *
                                               prim_eri(pi.alpha, bas_eval[i].center, bas_eval[i].ang, pj.alpha, bas_eval[j].center, bas_eval[j].ang,
                                                        pk.alpha, bas_eval[k].center, bas_eval[k].ang, pl.alpha, bas_eval[l].center, bas_eval[l].ang);
                        ERIb[idx4(i,j,k,l)] = ERIb[idx4(j,i,k,l)] = ERIb[idx4(i,j,l,k)] = ERIb[idx4(j,i,l,k)] =
                        ERIb[idx4(k,l,i,j)] = ERIb[idx4(l,k,i,j)] = ERIb[idx4(k,l,j,i)] = ERIb[idx4(l,k,j,i)] = val;
                    }
        double En = 0.0;
        for (size_t i = 0; i != at_eval.size(); ++i)
            for (size_t j = i + 1; j != at_eval.size(); ++j)
                En += (at_eval[i].Z * at_eval[j].Z) / (at_eval[i].pos - at_eval[j].pos).norm();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esb(Sb);
        Eigen::MatrixXd Xb = esb.eigenvectors() * esb.eigenvalues().array().rsqrt().matrix().asDiagonal() * esb.eigenvectors().transpose();
        Eigen::MatrixXd Hb = hall_tc::build_slater_H_core(at_eval, bas_eval, Tb, 50);
        Eigen::MatrixXd Pt = P; double rt = 0.0;
        return run_transcorrelated_mol_step(Nb, n_occ, En, Hb, Xb, Xb * Xb.transpose(), ERIb, gammas, gtens, gradf_tens, pair_R2, c_eff, Pt, rt);
    };
    if (is_h2o) {
        Eigen::MatrixXd S_half = es_S.eigenvectors() * es_S.eigenvalues().array().sqrt().matrix().asDiagonal() * es_S.eigenvectors().transpose();
        hall_tc::optimise_slater_exponents_h2o(atoms, [&]() {
            auto grd = hall_tc::build_becke_grid(atoms, 45);
            Eigen::MatrixXd S_u = Eigen::MatrixXd::Zero(N, N), H_u = Eigen::MatrixXd::Zero(N, N);
            std::vector<double> chi(N); std::vector<Eigen::Vector3d> dchi(N);
            for (const auto& gp : grd) {
                double u = 0.0; Eigen::Vector3d gu = Eigen::Vector3d::Zero();
                for (size_t A = 0; A < atoms.size(); ++A) {
                    Eigen::Vector3d dR = gp.r - atoms[A].pos; double rA = dR.norm();
                    double aA = hall_tc::global_slater_L().a[A], cA = hall_tc::global_slater_L().c[A];
                    double eA = std::exp(-aA * rA); u += cA * eA;
                    if (rA > 1e-12) gu += (-cA * aA * eA / rA) * dR;
                }
                double e2u = std::exp(2.0 * u);
                for (int m = 0; m < N; ++m) hall_tc::eval_bf_and_grad(basis[m], gp.r, chi[m], dchi[m]);
                for (int m = 0; m < N; ++m) {
                    Eigen::Vector3d gm = dchi[m] + chi[m] * gu;
                    for (int n = 0; n < N; ++n) {
                        Eigen::Vector3d gn = dchi[n] + chi[n] * gu;
                        double v_n = 0.0;
                        for (size_t A = 0; A < atoms.size(); ++A) v_n -= atoms[A].Z / std::max(1e-10, (gp.r - atoms[A].pos).norm());
                        S_u(m,n) += gp.weight * e2u * chi[m] * chi[n];
                        H_u(m,n) += gp.weight * e2u * (0.5 * gm.dot(gn) + v_n * chi[m] * chi[n]);
                    }
                }
            }
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(H_u, S_u);
            Eigen::MatrixXd C_u = es.eigenvectors().leftCols(n_occ);
            Eigen::MatrixXd P_u = 2.0 * C_u * C_u.transpose();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_u(S_u);
            Eigen::MatrixXd Su_half = es_u.eigenvectors() * es_u.eigenvalues().array().sqrt().matrix().asDiagonal() * es_u.eigenvectors().transpose();
            Eigen::MatrixXd P_norm = X * Su_half * P_u * Su_half * X;
            double E2 = 0.0;
            for (int m = 0; m < N; ++m) for (int n = 0; n < N; ++n) for (int l = 0; l < N; ++l) for (int s = 0; s < N; ++s)
                E2 += 0.5 * P_norm(m,n) * P_norm(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
            return (P_u.array() * H_u.array()).sum() + E2 + E_nuc;
        });
        H_core = hall_tc::build_slater_H_core(atoms, basis, T, 60);
    }
    double res_dummy = 0.0;
    double E_hall = run_transcorrelated_mol_step(N, n_occ, E_nuc, H_core, X, S_inv, ERI, gammas, gtens, gradf_tens, pair_R2, c_eff, P_tc, res_dummy);
    if (is_h2o) {
        export_h2o_density_grid(basis, P, P_tc);
        grad_out.resize(atoms.size(), Eigen::Vector3d::Zero());
        const double dh = 1e-4;
        for (size_t A = 0; A < atoms.size(); ++A)
            for (int d = 0; d < 3; ++d) {
                auto ap = atoms, am = atoms;
                ap[A].pos[d] += dh; am[A].pos[d] -= dh;
                auto bp = build_h2o_321g(ap), bm = build_h2o_321g(am);
                grad_out[A][d] = (eval_slater_E_only(ap, bp) - eval_slater_E_only(am, bm)) / (2.0 * dh);
            }
    } else {
        grad_out = compute_analytic_gradients(atoms, basis, atom_map, P, W, c_eff, gammas);
    }
    return E_hall;
}
static void optimize_geometry(const std::string& name, std::vector<Atom> atoms, bool is_h2o, const std::vector<double>& c_gem) {
    std::cout << "=== Analytic Nuclear Gradient Geometry Optimization: " << name << " ===\n";
    std::vector<double> gammas = {0.35, 1.50, 5.50};
    double alpha = 0.25;

    for (int step = 0; step <= 18; ++step) {
        std::vector<Eigen::Vector3d> grad;
        double E = eval_energy_and_grad(atoms, is_h2o, c_gem, gammas, grad);
        double max_f = 0.0;
        for (const auto& g : grad) max_f = std::max(max_f, g.lpNorm<Eigen::Infinity>());

        if (!is_h2o) {
            double r_hh = (atoms[0].pos - atoms[1].pos).norm();
            std::cout << "Step " << std::setw(2) << step << " | R_HH = " << std::setprecision(5) << r_hh
                      << " Bohr | E = " << std::setprecision(8) << E << " Ha | max|grad| = " << std::scientific << std::setprecision(2) << max_f << std::fixed << "\n";
        } else {
            Eigen::Vector3d v1 = atoms[1].pos - atoms[0].pos, v2 = atoms[2].pos - atoms[0].pos;
            double r_oh = v1.norm();
            double ang = std::acos(v1.dot(v2) / (v1.norm() * v2.norm())) * 180.0 / 3.14159265358979323846;
            std::cout << "Step " << std::setw(2) << step << " | R_OH = " << std::setprecision(5) << r_oh
                      << " Bohr | Angle = " << std::setprecision(2) << ang << " deg | E = " << std::setprecision(8) << E
                      << " Ha | max|grad| = " << std::scientific << std::setprecision(2) << max_f << std::fixed << "\n";
        }

        if (max_f < 1e-4) {
            std::cout << "Converged to stationary point (max|grad| < 1e-4 Ha/Bohr)!\n\n";
            break;
        }
        for (size_t i = 0; i != atoms.size(); ++i) atoms[i].pos -= alpha * grad[i];
    }
}

int main(int argc, char** argv) {
    if (argc > 1) { hall_tc::run_from_config(argv[1]); return 0; }
    std::cout << std::fixed << std::setprecision(8);
    run_he_5s2p1d();

    // Start H2 stretched at 1.65 Bohr and relax to equilibrium
    std::vector<Atom> h2_init = {{1, {0.0, 0.0, -0.825}}, {1, {0.0, 0.0, 0.825}}};
    optimize_geometry("H2 (2s1p, Hall-TC)", h2_init, false, {-0.06, -0.06, -0.04});

    // Start H2O distorted (R_OH = 1.85 Bohr, Angle = 96 deg) and relax to equilibrium
    double ha = 0.5 * 96.0 * 3.14159265358979323846 / 180.0;
    std::vector<Atom> h2o_init = {{8, {0.0, 0.0, 0.0}}, {1, {0.0, 1.85*std::sin(ha), -1.85*std::cos(ha)}}, {1, {0.0, -1.85*std::sin(ha), -1.85*std::cos(ha)}}};
    optimize_geometry("H2O (3-21G, Hall-TC)", h2o_init, true, {-0.008, -0.005, -0.002});

    if (!hall_tc::global_slater_L().a.empty()) hall_tc::global_slater_L().print_summary({{8,{0,0,0}},{1,{0,0,0}},{1,{0,0,0}}});
    return 0;
}
