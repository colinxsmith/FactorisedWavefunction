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

    for (int iter = 1; iter <= 60; ++iter) {
        Eigen::MatrixXd G_tc = Eigen::MatrixXd::Zero(N, N);
        std::array<Eigen::MatrixXd, 3> J_vec = {Eigen::MatrixXd::Zero(N, N), Eigen::MatrixXd::Zero(N, N), Eigen::MatrixXd::Zero(N, N)};

        for (int mu = 0; mu != N; ++mu)
            for (int lam = 0; lam != N; ++lam)
                for (int nu = 0; nu != N; ++nu)
                    for (int sig = 0; sig != N; ++sig) {
                        double p_ns = P_biorth(nu, sig);
                        if (std::abs(p_ns) < 1e-14) continue;
                        G_tc(mu, lam) += p_ns * (g_tilde[idx4(mu, nu, lam, sig)] - 0.5 * g_tilde[idx4(mu, nu, sig, lam)]);
                        for (int k = 0; k != M; ++k)
                            for (int d = 0; d != 3; ++d)
                                J_vec[d](mu, lam) += p_ns * c[k] * gradf_tens[k][d][idx4(mu, nu, lam, sig)];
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
            return es_R.eigenvalues()[a].real() < es_R.eigenvalues()[b].real();
        });
        Eigen::MatrixXd CR_p(N, N);
        for (int i = 0; i != N; ++i) CR_p.col(i) = es_R.eigenvectors().col(ord_R[i]).real();

        Eigen::EigenSolver<Eigen::MatrixXd> es_L(F_prime.transpose());
        std::vector<int> ord_L(N);
        for (int i = 0; i != N; ++i) ord_L[i] = i;
        std::sort(ord_L.begin(), ord_L.end(), [&](int a, int b) {
            return es_L.eigenvalues()[a].real() < es_L.eigenvalues()[b].real();
        });
        Eigen::MatrixXd CL_p(N, N);
        for (int i = 0; i != N; ++i) CL_p.col(i) = es_L.eigenvectors().col(ord_L[i]).real();

        Eigen::MatrixXd ovlp = CL_p.transpose() * CR_p;
        CL_p = CL_p * ovlp.inverse().transpose();

        CR_all = X * CR_p;
        CL_all = X * CL_p;
        Eigen::MatrixXd P_new = 2.0 * CR_all.leftCols(n_occ) * CL_all.leftCols(n_occ).transpose();
        P_biorth = 0.6 * P_new + 0.4 * P_biorth;
    }

    hall_residual = 0.0;
    for (int i = 0; i != n_occ; ++i)
        for (int j = i; j != n_occ; ++j)
            for (int a = n_occ; a != N; ++a)
                for (int b = a; b != N; ++b) {
                    double mat_el = 0.0;
                    for (int mu = 0; mu != N; ++mu)
                        for (int nu = 0; nu != N; ++nu)
                            for (int lam = 0; lam != N; ++lam)
                                for (int sig = 0; sig != N; ++sig) {
                                    double w = CL_all(mu, a) * CL_all(nu, b) * CR_all(lam, i) * CR_all(sig, j);
                                    if (std::abs(w) > 1e-12)
                                        mat_el += w * g_tilde[idx4(mu, nu, lam, sig)];
                                }
                    hall_residual += mat_el * mat_el;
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
