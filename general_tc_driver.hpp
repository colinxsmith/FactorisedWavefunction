#pragma once
#include "tc_extensions.hpp"

double run_transcorrelated_mol_step(
    int N, int n_occ, double E_nuc,
    const Mat& H_core, const Mat& X, const Mat& S_inv,
    const DVec& ERI, const DVec& gammas,
    const std::vector<GeminalTensors>& gtens,
    const std::vector<std::array<DVec, 3>>& gradf_tens,
    const std::vector<std::vector<DVec>>& pair_R2,
    const DVec& c, Mat& P_biorth, double& hall_residual);

namespace hall_tc {

template <typename EnergyFunc>
inline void optimise_slater_exponents_general(const std::vector<Atom>& atoms, EnergyFunc&& eval_E) {
    auto& L = global_slater_L();
    IVec uZ;
    for (const auto& at : atoms)
        if (std::find(uZ.begin(), uZ.end(), at.Z) == uZ.end()) uZ.push_back(at.Z);
    DVec aZ(uZ.size());
    for (size_t k = 0; k < uZ.size(); ++k)
        for (size_t A = 0; A < atoms.size(); ++A)
            if (atoms[A].Z == uZ[k]) { aZ[k] = L.a[A]; break; }

    auto apply = [&](const DVec& v) {
        for (size_t A = 0; A < atoms.size(); ++A)
            for (size_t k = 0; k < uZ.size(); ++k)
                if (atoms[A].Z == uZ[k]) L.a[A] = v[k];
        L.sync_cusp(atoms);
    };
    auto obj = [&](const DVec& v) -> double {
        for (size_t k = 0; k < uZ.size(); ++k) {
            double lo = (uZ[k] == 1) ? 0.85 : (uZ[k] - 1.2);
            double hi = (uZ[k] == 1) ? 1.65 : (uZ[k] + 1.2);
            if (v[k] < lo || v[k] > hi) return 1e9;
        }
        apply(v);
        double E = eval_E();
        return std::isfinite(E) ? E : 1e9;
    };
    double E_best = obj(aZ);
    DVec steps(uZ.size());
    for (size_t k = 0; k < uZ.size(); ++k) steps[k] = (uZ[k] == 1) ? 0.08 : 0.25;
    for (int cyc = 0; cyc < 7; ++cyc) {
        bool imp = false;
        for (size_t k = 0; k < uZ.size(); ++k)
            for (double d : {-1.0, 1.0}) {
                DVec vt = aZ; vt[k] += d * steps[k];
                double Et = obj(vt);
                if (Et < E_best - 1e-7) { aZ = vt; E_best = Et; imp = true; }
            }
        if (!imp) for (double& s : steps) s *= 0.5;
    }
    apply(aZ);
}
inline std::vector<BasisFunction> build_raw_custom_basis(const SimulationConfig& cfg, const std::vector<Atom>& atoms, std::vector<int>& amap) {
    if (cfg.floating_shells.empty()) return build_basis(atoms, cfg.basis_set, amap);
    std::vector<BasisFunction> basis; amap.clear();
    for (const auto& sh : cfg.floating_shells) {
        std::vector<std::array<int,3>> angs = (sh.type=="px")?std::vector<std::array<int,3>>{{1,0,0}}:(sh.type=="py")?std::vector<std::array<int,3>>{{0,1,0}}:(sh.type=="pz")?std::vector<std::array<int,3>>{{0,0,1}}:(sh.type=="p")?std::vector<std::array<int,3>>{{1,0,0},{0,1,0},{0,0,1}}:std::vector<std::array<int,3>>{{0,0,0}};
        int near = 0; double bd = 1e18;
        for (int a = 0; a < (int)cfg.atoms.size(); ++a) { double d = (cfg.atoms[a].pos - sh.center).norm(); if (d < bd) { bd = d; near = a; } }
        Vec3 moved_center = atoms[near].pos + (sh.center - cfg.atoms[near].pos);
        // If shell sits in the yz bond plane between atom 0 and atom 1 or 2, scale along instantaneous O-H vector!
        if (atoms.size() >= 3 && std::abs(sh.center[0]) < 1e-6 && std::abs(sh.center[1]) > 0.15 && std::abs(sh.center[1]) < 1.1) {
            int h_idx = (sh.center[1] > 0.0) ? 1 : 2;
            double frac = (sh.center - cfg.atoms[0].pos).norm() / (cfg.atoms[h_idx].pos - cfg.atoms[0].pos).norm();
            moved_center = atoms[0].pos + frac * (atoms[h_idx].pos - atoms[0].pos);
        }
        for (const auto& ang : angs) { basis.push_back(BasisFunction{moved_center, ang, sh.prims}); amap.push_back(near); }
    }
    return basis;
}
inline std::vector<BasisFunction> normalize_copy(const std::vector<BasisFunction>& raw) {
    auto out = raw;
    for (auto& bf : out) bf.normalize();
    return out;
}
inline std::vector<BasisFunction> build_custom_basis(const SimulationConfig& cfg, const std::vector<Atom>& atoms, std::vector<int>& amap) {
    auto raw = build_raw_custom_basis(cfg, atoms, amap);
    return cfg.floating_shells.empty() ? raw : normalize_copy(raw);
}
template <typename F> inline double optimise_floating_basis(std::vector<BasisFunction>& raw_b, int cyc, F&& fn) {
    auto norm_b = normalize_copy(raw_b);
    double Eb = fn(norm_b), sr = 0.06, sa = 0.10, sc = 0.08;
    auto best_raw = raw_b;
    for (int c = 0; c < cyc; ++c) {
        bool imp = false;
        for (size_t i = 0; i < best_raw.size(); ++i) {
            for (int d = 0; d < 3; ++d) for (double s : {-1.0, 1.0}) {
                auto try_raw = best_raw; try_raw[i].center[d] += s * sr;
                auto tn = normalize_copy(try_raw); double Et = fn(tn);
                if (std::isfinite(Et) && Et < Eb - 1e-7) { Eb = Et; best_raw = try_raw; imp = true; break; }
            }
            for (size_t k = 0; k < best_raw[i].prims.size(); ++k) {
                for (double s : {-1.0, 1.0}) {
                    auto try_raw = best_raw; try_raw[i].prims[k].alpha *= std::exp(s * sa);
                    if (try_raw[i].prims[k].alpha > 0.04 && try_raw[i].prims[k].alpha < 1500.0) {
                        auto tn = normalize_copy(try_raw); double Et = fn(tn);
                        if (std::isfinite(Et) && Et < Eb - 1e-7) { Eb = Et; best_raw = try_raw; imp = true; break; }
                    }
                }
                if (best_raw[i].prims.size() > 1) for (double s : {-1.0, 1.0}) {
                    auto try_raw = best_raw; try_raw[i].prims[k].coeff += s * sc;
                    auto tn = normalize_copy(try_raw); double Et = fn(tn);
                    if (std::isfinite(Et) && Et < Eb - 1e-7) { Eb = Et; best_raw = try_raw; imp = true; break; }
                }
            }
        }
        if (!imp) { sr *= 0.5; sa *= 0.5; sc *= 0.5; }
    }
    raw_b = best_raw;
    return Eb;
}
inline double eval_basis_energy(SimulationConfig& cfg, const std::vector<Atom>& atoms, std::vector<BasisFunction>& basis, bool macro_opt, bool export_dens = false, double* res_out = nullptr)
{
    const int N = static_cast<int>(basis.size());
    int ne = 0; for (const auto& at : atoms) ne += at.Z;
    const int n_occ = ne / 2;
    const size_t sz4 = static_cast<size_t>(N)*N*N*N;
    auto idx4 = [N](int i, int j, int k, int l) { return ((i*N + j)*N + k)*N + l; };

    Mat S = Mat::Zero(N, N), T = S, V = S;
    DVec ERI(sz4, 0.0);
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

    Eigen::SelfAdjointEigenSolver<Mat> es_S(S);
    if (es_S.eigenvalues().minCoeff() < 5e-3) return 1e9;
    Mat X = es_S.eigenvectors() * es_S.eigenvalues().array().rsqrt().matrix().asDiagonal() * es_S.eigenvectors().transpose();
    Mat S_inv = X * X.transpose(), H_rhf = T + V, P = Mat::Zero(N, N);
    bool scf_ok = false;
    for (int it = 0; it < 250; ++it) {
        Mat G = Mat::Zero(N, N);
        for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
            G(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        Eigen::SelfAdjointEigenSolver<Mat> es_F(X.transpose() * (H_rhf + G) * X);
        Mat Co = (X * es_F.eigenvectors()).leftCols(n_occ);
        Mat P_new = 2.0 * Co * Co.transpose();
        if ((P_new - P).norm() < 1e-9) { P = P_new; scf_ok = true; break; }
        P = 0.4 * P + 0.6 * P_new;
    }
    if (!scf_ok) {
        Mat G = Mat::Zero(N, N);
        for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
            G(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        Eigen::SelfAdjointEigenSolver<Mat> es_F(X.transpose() * (H_rhf + G) * X);
        Mat Co = (X * es_F.eigenvectors()).leftCols(n_occ);
        P = 2.0 * Co * Co.transpose();
        scf_ok = true;
    }
    if (!scf_ok) return 1e9;
    if (cfg.l_type == LType::None) {
        Mat G_fin = Mat::Zero(N, N);
        for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
            G_fin(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        double E_rhf = (P.array() * (H_rhf + 0.5 * G_fin).array()).sum() + E_nuc;
        if (res_out) *res_out = 0.0;
        if (export_dens) export_general_density(cfg, atoms, basis, P, P, false);
        return E_rhf;
    }
    if (cfg.l_type == LType::None) {
        Mat G_fin = Mat::Zero(N, N);
        for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
            G_fin(m,n) += P(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
        double E_rhf = (P.array() * (H_rhf + 0.5 * G_fin).array()).sum() + E_nuc;
        if (res_out) *res_out = 0.0;
        if (export_dens) export_general_density(cfg, atoms, basis, P, P, false);
        return E_rhf;
    }
    bool use_gem = (cfg.l_type == LType::Geminal || cfg.l_type == LType::Hybrid);
    bool use_sl  = (cfg.l_type == LType::Slater1B || cfg.l_type == LType::Hybrid);
    DVec gammas = use_gem ? cfg.geminal_gammas : DVec{1.0};
    if (!use_gem) cfg.geminal_coeffs = DVec{0.0};
    int M = static_cast<int>(gammas.size());
    std::vector<GeminalTensors> gtens(M);
    std::vector<std::array<DVec, 3>> gf_tens(M);
    std::vector<std::vector<DVec>> pair_R2(M, std::vector<DVec>(M, DVec(sz4, 0.0)));
    if (use_gem) {
        for (int k = 0; k != M; ++k) {
            gtens[k] = build_geminal_tensors(basis, gammas[k]);
            for (int d = 0; d < 3; ++d) gf_tens[k][d].resize(sz4, 0.0);
            for (int i = 0; i != N; ++i) for (int j = 0; j != N; ++j) for (int a = 0; a != N; ++a) for (int b = 0; b != N; ++b) {
                Vec3 gv = Vec3::Zero();
                for (const auto& pi : basis[i].prims) for (const auto& pj : basis[j].prims)
                    for (const auto& pa : basis[a].prims) for (const auto& pb : basis[b].prims)
                        gv += (pi.coeff*pj.coeff*pa.coeff*pb.coeff) * prim_geminal_gradf(pi.alpha, basis[i].center, basis[i].ang, pj.alpha, basis[j].center, basis[j].ang, pa.alpha, basis[a].center, basis[a].ang, pb.alpha, basis[b].center, basis[b].ang, gammas[k]);
                for (int d = 0; d < 3; ++d) gf_tens[k][d][idx4(i,j,a,b)] = gv[d];
            }
        }
        for (int k = 0; k != M; ++k) for (int l = k; l != M; ++l)
            pair_R2[k][l] = pair_R2[l][k] = build_geminal_tensors(basis, gammas[k] + gammas[l]).R2_gem;
    } else {
        gtens[0].S_gem.assign(sz4, 0.0); gtens[0].R2_gem.assign(sz4, 0.0); gtens[0].D1_gem.assign(sz4, 0.0);
        for (int d = 0; d < 3; ++d) gf_tens[0][d].assign(sz4, 0.0);
    }

    auto& L = global_slater_L();
    if (use_sl && L.a.size() != atoms.size()) { L.a = cfg.slater_a; L.enforce_cusp = cfg.slater_cusp; L.sync_cusp(atoms); }

    double E_tot = 0.0, E_prev = 1e9, res = 0.0;
    Mat P_tc = P;
    int n_mac = (macro_opt && cfg.optimize_L && cfg.l_type != LType::None) ? cfg.macro_cycles : 1;
    for (int mc = 0; mc < n_mac; ++mc) {
        Mat H_core = use_sl ? build_slater_H_core(atoms, basis, T, 90) : H_rhf;
        P_tc = P;
        E_tot = run_transcorrelated_mol_step(N, n_occ, E_nuc, H_core, X, S_inv, ERI, gammas, gtens, gf_tens, pair_R2, cfg.geminal_coeffs, P_tc, res);
        if (!std::isfinite(E_tot) && use_sl) {
            auto grd = build_becke_grid(atoms, 90);
            Mat S_u = Mat::Zero(N, N), H_u = S_u;
            DVec chi(N); std::vector<Vec3> dchi(N);
            for (const auto& gp : grd) {
                double u = 0.0; Vec3 gu = Vec3::Zero();
                for (size_t A = 0; A < atoms.size(); ++A) {
                    Vec3 dR = gp.r - atoms[A].pos; double rA = dR.norm();
                    double eA = std::exp(-L.a[A] * rA); u += L.c[A] * eA;
                    if (rA > 1e-12) gu += (-L.c[A] * L.a[A] * eA / rA) * dR;
                }
                double e2u = std::exp(2.0 * u);
                for (int m = 0; m < N; ++m) eval_bf_and_grad(basis[m], gp.r, chi[m], dchi[m]);
                for (int m = 0; m < N; ++m) {
                    Vec3 gm = dchi[m] + chi[m] * gu;
                    for (int n = 0; n < N; ++n) {
                        Vec3 gn = dchi[n] + chi[n] * gu;
                        double vn = 0.0;
                        for (size_t A = 0; A < atoms.size(); ++A) vn -= atoms[A].Z / std::max(1e-10, (gp.r - atoms[A].pos).norm());
                        S_u(m,n) += gp.weight * e2u * chi[m] * chi[n];
                        H_u(m,n) += gp.weight * e2u * (0.5 * gm.dot(gn) + vn * chi[m] * chi[n]);
                    }
                }
            }
            Eigen::GeneralizedSelfAdjointEigenSolver<Mat> es(H_u, S_u);
            Mat Pu = 2.0 * es.eigenvectors().leftCols(n_occ) * es.eigenvectors().leftCols(n_occ).transpose();
            Eigen::SelfAdjointEigenSolver<Mat> esu(S_u);
            Mat Suh = esu.eigenvectors() * esu.eigenvalues().array().max(1e-12).sqrt().matrix().asDiagonal() * esu.eigenvectors().transpose();
            Mat Pn = X * Suh * Pu * Suh * X;
            double E2 = 0.0;
            for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
                E2 += 0.5 * Pn(m,n) * Pn(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
            E_tot = (Pu.array() * H_u.array()).sum() + E2 + E_nuc;
            P_tc = Pu; res = 0.0;
        }
        if (mc > 0 && std::abs(E_tot - E_prev) < 1e-7) break;
        E_prev = E_tot;
        if (macro_opt && cfg.optimize_L && use_gem) {
            optimise_geminal_coeffs(cfg.geminal_coeffs, [&](const DVec& c_try) {
                Mat Pt = P; double rt = 0.0;
                run_transcorrelated_mol_step(N, n_occ, E_nuc, H_core, X, S_inv, ERI, gammas, gtens, gf_tens, pair_R2, c_try, Pt, rt);
                return rt;
            });
        }
        if (macro_opt && cfg.optimize_L && use_sl) {
            optimise_slater_exponents_general(atoms, [&]() {
                auto grd = build_becke_grid(atoms, 40);
                Mat S_u = Mat::Zero(N, N), H_u = S_u;
                DVec chi(N); std::vector<Vec3> dchi(N);
                for (const auto& gp : grd) {
                    double u = 0.0; Vec3 gu = Vec3::Zero();
                    for (size_t A = 0; A < atoms.size(); ++A) {
                        Vec3 dR = gp.r - atoms[A].pos; double rA = dR.norm();
                        double eA = std::exp(-L.a[A] * rA); u += L.c[A] * eA;
                        if (rA > 1e-12) gu += (-L.c[A] * L.a[A] * eA / rA) * dR;
                    }
                    double e2u = std::exp(2.0 * u);
                    for (int m = 0; m < N; ++m) eval_bf_and_grad(basis[m], gp.r, chi[m], dchi[m]);
                    for (int m = 0; m < N; ++m) {
                        Vec3 gm = dchi[m] + chi[m] * gu;
                        for (int n = 0; n < N; ++n) {
                            Vec3 gn = dchi[n] + chi[n] * gu;
                            double vn = 0.0;
                            for (size_t A = 0; A < atoms.size(); ++A) vn -= atoms[A].Z / std::max(1e-10, (gp.r - atoms[A].pos).norm());
                            S_u(m,n) += gp.weight * e2u * chi[m] * chi[n];
                            H_u(m,n) += gp.weight * e2u * (0.5 * gm.dot(gn) + vn * chi[m] * chi[n]);
                        }
                    }
                }
                Eigen::GeneralizedSelfAdjointEigenSolver<Mat> es(H_u, S_u);
                Mat Pu = 2.0 * es.eigenvectors().leftCols(n_occ) * es.eigenvectors().leftCols(n_occ).transpose();
                Eigen::SelfAdjointEigenSolver<Mat> esu(S_u);
                Mat Suh = esu.eigenvectors() * esu.eigenvalues().array().max(1e-12).sqrt().matrix().asDiagonal() * esu.eigenvectors().transpose();
                Mat Pn = X * Suh * Pu * Suh * X;
                double E2 = 0.0;
                for (int m = 0; m != N; ++m) for (int n = 0; n != N; ++n) for (int l = 0; l != N; ++l) for (int s = 0; s != N; ++s)
                    E2 += 0.5 * Pn(m,n) * Pn(l,s) * (ERI[idx4(m,n,l,s)] - 0.5 * ERI[idx4(m,l,n,s)]);
                return (Pu.array() * H_u.array()).sum() + E2 + E_nuc;
            });
        }
    }
    if (res_out) *res_out = res;
    if (export_dens) export_general_density(cfg, atoms, basis, P, P_tc, use_sl);
    return E_tot;
}

inline double eval_general_energy(SimulationConfig& cfg, const std::vector<Atom>& atoms, bool macro_opt, bool export_dens = false, double* res_out = nullptr) {
    IVec amap; auto basis = build_custom_basis(cfg, atoms, amap);
    return eval_basis_energy(cfg, atoms, basis, macro_opt, export_dens, res_out);
}

inline void run_from_config(const std::string& path) {
    auto cfg = load_config(path);
    auto atoms = cfg.atoms;
    std::cout << "\n=== General Factorised Solver | " << cfg.molecule_name << " (" << cfg.basis_set << ") ===" << std::endl;
    int steps = cfg.optimize_geom ? cfg.max_geom_steps : 0;
    double last_res = 0.0;
    for (int st = 0; st <= steps; ++st) {
        double E = eval_general_energy(cfg, atoms, true, false, &last_res);
        std::vector<Vec3> grad(atoms.size(), Vec3::Zero());
        double max_f = 0.0;
        if (cfg.optimize_geom) {
            const double dh = 1e-4;
            for (size_t A = 0; A < atoms.size(); ++A)
                for (int d = 0; d < 3; ++d) {
                    auto ap = atoms, am = atoms; ap[A].pos[d] += dh; am[A].pos[d] -= dh;
                    grad[A][d] = (eval_general_energy(cfg, ap, false) - eval_general_energy(cfg, am, false)) / (2.0 * dh);
                }
            for (const auto& g : grad) max_f = std::max(max_f, g.lpNorm<Eigen::Infinity>());
        }
        std::cout << "Step " << std::setw(2) << st << " | E = " << std::fixed << std::setprecision(8) << E << " Ha";
        if (atoms.size() >= 2) std::cout << " | R(0-1) = " << std::setprecision(5) << (atoms[0].pos - atoms[1].pos).norm() << " Bohr";
        if (atoms.size() >= 3) {
            Vec3 v1 = atoms[1].pos - atoms[0].pos, v2 = atoms[2].pos - atoms[0].pos;
            std::cout << " | Ang(1-0-2) = " << std::setprecision(2) << std::acos(v1.dot(v2)/(v1.norm()*v2.norm()))*180.0/M_PI << " deg";
        }
        if (cfg.optimize_geom) std::cout << " | max|grad| = " << std::scientific << std::setprecision(2) << max_f << std::fixed;
        std::cout << std::endl;
        if (!cfg.optimize_geom || max_f < cfg.grad_tol) break;
        for (size_t i = 0; i < atoms.size(); ++i) { Vec3 step_v = cfg.geom_step_alpha * grad[i]; if (step_v.norm() > 0.06) step_v *= (0.06 / step_v.norm()); atoms[i].pos -= step_v; }
    }
    if (cfg.optimize_basis) {
        IVec amap; auto raw_fb = build_raw_custom_basis(cfg, atoms, amap);
        auto fb0 = normalize_copy(raw_fb);
        double E0 = eval_basis_energy(cfg, atoms, fb0, false);
        optimise_floating_basis(raw_fb, cfg.basis_opt_cycles, [&](std::vector<BasisFunction>& bt){ return eval_basis_energy(cfg, atoms, bt, false); });
        auto fb = normalize_copy(raw_fb);
        double E1 = eval_basis_energy(cfg, atoms, fb, true, true, &last_res);
        std::cout << "\n=== Variational Floating Basis (s, px, py, pz) ===" << std::endl;
        std::cout << "E_init = " << std::fixed << std::setprecision(8) << E0 << " Ha -> E_opt = " << E1 << " Ha (dE = " << (E1-E0)*1000.0 << " mHa)\n";
        for (size_t i = 0; i < fb.size(); ++i) {
            const char* tp = (fb[i].ang[0])?"px":(fb[i].ang[1])?"py":(fb[i].ang[2])?"pz":"s ";
            std::cout << std::setw(2) << i << " [" << tp << "] R=(" << std::setprecision(4) << fb[i].center[0] << "," << fb[i].center[1] << "," << fb[i].center[2] << ")";
            for (const auto& pr : fb[i].prims) std::cout << " (" << pr.alpha << "," << pr.coeff << ")";
            std::cout << "\n";
        }
    } else {
        eval_general_energy(cfg, atoms, false, true, &last_res);
    }
    if (cfg.l_type == LType::Slater1B) {
        IVec amap; auto raw_v = build_raw_custom_basis(cfg, atoms, amap);
        auto fb_opt = normalize_copy(raw_v);
        cfg.l_type = LType::None;
        double E_fgo_rhf = eval_basis_energy(cfg, atoms, fb_opt, false);
        cfg.l_type = LType::Slater1B;
        std::cout << "\n=== Floating Basis RHF Reference ===\n";
        std::cout << "Floating Basis RHF Energy E_FGO = " << std::fixed << std::setprecision(8) << E_fgo_rhf << " Ha\n";
    }
    if (cfg.l_type == LType::Slater1B || cfg.l_type == LType::Hybrid) global_slater_L().print_summary(atoms);
    if (cfg.l_type == LType::Geminal  || cfg.l_type == LType::Hybrid) print_geminal_summary(cfg.geminal_gammas, cfg.geminal_coeffs, last_res);
}
} // namespace hall_tc
