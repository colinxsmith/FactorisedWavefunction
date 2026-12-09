#include "integrals.hpp"
#include "geminals.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>

std::vector<BasisFunction> build_h2o_321g(const std::vector<Atom>& atoms) {
    std::vector<BasisFunction> basis;
    for (const auto& at : atoms) {
        if (at.Z == 1) {
            BasisFunction s_in{at.pos, {0,0,0}, {{5.4471780, 0.1562850}, {0.8245470, 0.9046910}}};
            s_in.normalize(); basis.push_back(s_in);
            BasisFunction s_out{at.pos, {0,0,0}, {{0.1831920, 1.0}}};
            s_out.normalize(); basis.push_back(s_out);
        } else if (at.Z == 8) {
            BasisFunction s1{at.pos, {0,0,0}, {{322.03700, 0.0592394}, {48.430800, 0.3515000}, {10.420600, 0.7076580}}};
            s1.normalize(); basis.push_back(s1);
            BasisFunction s2_in{at.pos, {0,0,0}, {{7.4029400, -0.4044530}, {1.5762000, 1.2215600}}};
            s2_in.normalize(); basis.push_back(s2_in);
            BasisFunction s2_out{at.pos, {0,0,0}, {{0.3736840, 1.0}}};
            s2_out.normalize(); basis.push_back(s2_out);

            for (auto ang : std::vector<std::array<int,3>>{{1,0,0}, {0,1,0}, {0,0,1}}) {
                BasisFunction p_in{at.pos, ang, {{7.4029400, 0.2445860}, {1.5762000, 0.8539550}}};
                p_in.normalize(); basis.push_back(p_in);
                BasisFunction p_out{at.pos, ang, {{0.3736840, 1.0}}};
                p_out.normalize(); basis.push_back(p_out);
            }
        }
    }
    return basis;
}

double run_transcorrelated_mol_step(
    int N, int n_occ, double E_nuc,
    const Eigen::MatrixXd& H_core, const Eigen::MatrixXd& X, const Eigen::MatrixXd& S_inv,
    const std::vector<double>& ERI, const std::vector<double>& gammas,
    const std::vector<GeminalTensors>& gtens,
    const std::vector<std::array<std::vector<double>, 3>>& gradf_tens,
    const std::vector<std::vector<std::vector<double>>>& pair_R2,
    const std::vector<double>& c, Eigen::MatrixXd& P_biorth, double& hall_residual) {

    int M = static_cast<int>(gammas.size());
    size_t sz4 = static_cast<size_t>(N) * N * N * N;
    auto idx4 = [N](int i, int j, int k, int l) { return ((i * N + j) * N + k) * N + l; };

    std::vector<double> g_tilde(sz4, 0.0);
    for (int mu = 0; mu != N; ++mu)
        for (int nu = 0; nu != N; ++nu)
            for (int lam = 0; lam != N; ++lam)
                for (int sig = 0; sig != N; ++sig) {
                    size_t id = idx4(mu, nu, lam, sig);
                    double val = ERI[idx4(mu, lam, nu, sig)];
                    for (int k = 0; k != M; ++k) {
                        double gk = gammas[k];
                        double lap = 4.0 * gk * gk * gtens[k].R2_gem[id] - 6.0 * gk * gtens[k].S_gem[id];
                        double d12 = gtens[k].D1_gem[id] + gtens[k].D1_gem[idx4(nu, mu, sig, lam)];
                        val -= c[k] * (lap + d12);
                        for (int l = 0; l != M; ++l)
                            val -= 4.0 * c[k] * c[l] * gk * gammas[l] * pair_R2[k][l][id];
                    }
                    g_tilde[id] = val;
                }

    double E_tc = 0.0, E_prev_tc = 1e9;
    Eigen::MatrixXd CR_all = Eigen::MatrixXd::Identity(N, N);
    Eigen::MatrixXd CL_all = Eigen::MatrixXd::Identity(N, N);

    for (int iter = 1; iter <= 120; ++iter) {
        Eigen::MatrixXd G_tc = Eigen::MatrixXd::Zero(N, N);
        std::array<Eigen::MatrixXd, 3> J_vec = {Eigen::MatrixXd::Zero(N, N), Eigen::MatrixXd::Zero(N, N), Eigen::MatrixXd::Zero(N, N)};

        bool has_gem = false;
        for (int k = 0; k != M; ++k) if (std::abs(c[k]) > 1e-18) has_gem = true;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int mu = 0; mu != N; ++mu) {
            for (int lam = 0; lam != N; ++lam) {
                double g_acc = 0.0, j0 = 0.0, j1 = 0.0, j2 = 0.0;
                for (int nu = 0; nu != N; ++nu) {
                    for (int sig = 0; sig != N; ++sig) {
                        double p_ns = P_biorth(nu, sig);
                        if (std::abs(p_ns) < 1e-14) continue;
                        size_t id1 = idx4(mu, nu, lam, sig);
                        size_t id2 = idx4(mu, nu, sig, lam);
                        g_acc += p_ns * (g_tilde[id1] - 0.5 * g_tilde[id2]);
                        if (has_gem) {
                            for (int k = 0; k != M; ++k) {
                                double ck = c[k];
                                if (std::abs(ck) < 1e-18) continue;
                                j0 += p_ns * ck * gradf_tens[k][0][id1];
                                j1 += p_ns * ck * gradf_tens[k][1][id1];
                                j2 += p_ns * ck * gradf_tens[k][2][id1];
                            }
                        }
                    }
                }
                G_tc(mu, lam) = g_acc;
                if (has_gem) {
                    J_vec[0](mu, lam) = j0;
                    J_vec[1](mu, lam) = j1;
                    J_vec[2](mu, lam) = j2;
                }
            }
        }

        Eigen::MatrixXd F_3e = Eigen::MatrixXd::Zero(N, N);
        for (int d = 0; d != 3; ++d) F_3e -= J_vec[d] * S_inv * J_vec[d];

        Eigen::MatrixXd F_tilde = H_core + G_tc + F_3e;
        double E_elec = 0.5 * (P_biorth.transpose().array() * (H_core + F_tilde - (1.0 / 3.0) * F_3e).array()).sum();
        E_tc = E_elec + E_nuc;

        if (iter > 1 && std::abs(E_tc - E_prev_tc) < 1e-8) break;
        E_prev_tc = E_tc;

        Eigen::MatrixXd F_prime = X.transpose() * F_tilde * X;
        Eigen::EigenSolver<Eigen::MatrixXd> es_R(F_prime);
        std::vector<int> ord_R(N);
        for (int i = 0; i != N; ++i) ord_R[i] = i;
        std::sort(ord_R.begin(), ord_R.end(), [&](int a, int b) {
            double ia = std::abs(es_R.eigenvalues()[a].imag()) > 1e-4 ? 1e6 : 0.0;
            double ib = std::abs(es_R.eigenvalues()[b].imag()) > 1e-4 ? 1e6 : 0.0;
            return (es_R.eigenvalues()[a].real() + ia) < (es_R.eigenvalues()[b].real() + ib);
        });
        Eigen::MatrixXd CR_p(N, N);
        for (int i = 0; i != N; ++i) CR_p.col(i) = es_R.eigenvectors().col(ord_R[i]).real();

        Eigen::EigenSolver<Eigen::MatrixXd> es_L(F_prime.transpose());
        Eigen::MatrixXd CL_p(N, N);
        std::vector<bool> used_L(N, false);
        for (int i = 0; i < N; ++i) {
            int best_j = 0;
            double best_ov = -1.0;
            for (int j = 0; j < N; ++j) {
                if (used_L[j]) continue;
                double ov = std::abs(es_L.eigenvectors().col(j).real().dot(CR_p.col(i)));
                if (ov > best_ov) { best_ov = ov; best_j = j; }
            }
            used_L[best_j] = true;
            CL_p.col(i) = es_L.eigenvectors().col(best_j).real();
        }
        Eigen::MatrixXd ovlp = CL_p.transpose() * CR_p;
        if (std::abs(ovlp.determinant()) < 1e-8 || !ovlp.allFinite()) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_sym(0.5 * (F_prime + F_prime.transpose()));
            CR_p = es_sym.eigenvectors();
            CL_p = CR_p;
        } else {
            CL_p = CL_p * ovlp.inverse().transpose();
        }

        CR_all = X * CR_p;
        CL_all = X * CL_p;
        Eigen::MatrixXd P_new = 2.0 * CR_all.leftCols(n_occ) * CL_all.leftCols(n_occ).transpose();
        P_biorth = 0.25 * P_new + 0.75 * P_biorth;
    }

    int n_virt = N - n_occ;
    if (n_occ > 0 && n_virt > 0) {
        std::vector<double> T1(static_cast<size_t>(N) * N * N * n_occ, 0.0);
        auto idx_1 = [N, n_occ](int m, int n, int l, int j) { return ((m * N + n) * N + l) * n_occ + j; };
        #pragma omp parallel for collapse(2) schedule(static)
        for (int mu = 0; mu != N; ++mu) {
            for (int nu = 0; nu != N; ++nu) {
                for (int lam = 0; lam != N; ++lam) {
                    for (int j = 0; j != n_occ; ++j) {
                        double s = 0.0;
                        for (int sig = 0; sig != N; ++sig)
                            s += g_tilde[idx4(mu, nu, lam, sig)] * CR_all(sig, j);
                        T1[idx_1(mu, nu, lam, j)] = s;
                    }
                }
            }
        }

        std::vector<double> T2(static_cast<size_t>(N) * N * n_occ * n_occ, 0.0);
        auto idx_2 = [N, n_occ](int m, int n, int i, int j) { return ((m * N + n) * n_occ + i) * n_occ + j; };
        #pragma omp parallel for collapse(2) schedule(static)
        for (int mu = 0; mu != N; ++mu) {
            for (int nu = 0; nu != N; ++nu) {
                for (int i = 0; i != n_occ; ++i) {
                    for (int j = i; j != n_occ; ++j) {
                        double s = 0.0;
                        for (int lam = 0; lam != N; ++lam)
                            s += T1[idx_1(mu, nu, lam, j)] * CR_all(lam, i);
                        T2[idx_2(mu, nu, i, j)] = s;
                    }
                }
            }
        }

        std::vector<double> T3(static_cast<size_t>(N) * n_virt * n_occ * n_occ, 0.0);
        auto idx_3 = [n_virt, n_occ](int m, int vb, int i, int j) { return ((m * n_virt + vb) * n_occ + i) * n_occ + j; };
        #pragma omp parallel for collapse(2) schedule(static)
        for (int mu = 0; mu != N; ++mu) {
            for (int vb = 0; vb != n_virt; ++vb) {
                int b = n_occ + vb;
                for (int i = 0; i != n_occ; ++i) {
                    for (int j = i; j != n_occ; ++j) {
                        double s = 0.0;
                        for (int nu = 0; nu != N; ++nu)
                            s += T2[idx_2(mu, nu, i, j)] * CL_all(nu, b);
                        T3[idx_3(mu, vb, i, j)] = s;
                    }
                }
            }
        }

        double res_acc = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:res_acc) schedule(static)
        for (int va = 0; va != n_virt; ++va) {
            for (int vb = 0; vb != n_virt; ++vb) {
                if (vb != va && vb - va < 0) continue;
                int a = n_occ + va;
                for (int i = 0; i != n_occ; ++i) {
                    for (int j = i; j != n_occ; ++j) {
                        double mat_el = 0.0;
                        for (int mu = 0; mu != N; ++mu)
                            mat_el += CL_all(mu, a) * T3[idx_3(mu, vb, i, j)];
                        res_acc += mat_el * mat_el;
                    }
                }
            }
        }
        hall_residual = res_acc;
    } else {
        hall_residual = 0.0;
    }
    return E_tc;
}

#include <fstream>

void export_h2o_density_grid(
    const std::vector<BasisFunction>& basis,
    const Eigen::MatrixXd& P_rhf,
    const Eigen::MatrixXd& P_tc) {

    int N = static_cast<int>(basis.size());
    auto eval_ao = [&](int mu, const Eigen::Vector3d& r) {
        Eigen::Vector3d d = r - basis[mu].center;
        double ang_part = std::pow(d.x(), basis[mu].ang[0]) *
                          std::pow(d.y(), basis[mu].ang[1]) *
                          std::pow(d.z(), basis[mu].ang[2]);
        double rad_part = 0.0;
        double r2 = d.squaredNorm();
        for (const auto& p : basis[mu].prims)
            rad_part += p.coeff * std::exp(-p.alpha * r2);
        return ang_part * rad_part;
    };

    std::ofstream out("h2o_density.csv");
    out << "y_Bohr,z_Bohr,rho_RHF,rho_HallTC,delta_rho\n";

    int grid = 80;
    double lo = -3.0, hi = 3.0;
    for (int iy = 0; iy != grid; ++iy) {
        double y = lo + (hi - lo) * iy / (grid - 1);
        for (int iz = 0; iz != grid; ++iz) {
            double z = lo + (hi - lo) * iz / (grid - 1);
            Eigen::Vector3d r(0.0, y, z);

            std::vector<double> chi(N);
            for (int mu = 0; mu != N; ++mu) chi[mu] = eval_ao(mu, r);

            double rho_r = 0.0, rho_t = 0.0;
            for (int mu = 0; mu != N; ++mu)
                for (int nu = 0; nu != N; ++nu) {
                    double prod = chi[mu] * chi[nu];
                    rho_r += P_rhf(mu, nu) * prod;
                    rho_t += P_tc(mu, nu)  * prod;
                }
            out << y << "," << z << "," << rho_r << "," << rho_t << "," << (rho_t - rho_r) << "\n";
        }
    }
    out.close();
    std::cout << "Saved 80x80 electron density grid to h2o_density.csv\n";
}
