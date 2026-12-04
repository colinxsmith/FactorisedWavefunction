#pragma once
#include <fstream>
#include "input_parser.hpp"
#include "basis_sets.hpp"
#include "slater_eigen_bridge.hpp"
#include "geminals.hpp"
using Mat = Eigen::MatrixXd; using Vec3 = Eigen::Vector3d; using DVec = std::vector<double>; using IVec = std::vector<int>;
using Mat = Eigen::MatrixXd; using Vec3 = Eigen::Vector3d; using DVec = std::vector<double>; using IVec = std::vector<int>;

namespace hall_tc {

inline void print_geminal_summary(const DVec& gammas, const DVec& c_gem, double hall_res) {
    std::cout << "\n=== Converged Two-Body Gaussian Geminal Factor f(r12) = sum_m c_m exp(-gamma_m r12^2) ===\n";
    std::cout << "  m |  gamma_m (Bohr^-2) |       c_m (opt)   |  -6 * c_m * gamma_m\n";
    std::cout << "----+--------------------+-------------------+--------------------\n";
    for (size_t m = 0; m < gammas.size(); ++m) {
        std::cout << std::setw(3) << m << " | "
                  << std::setw(18) << std::fixed << std::setprecision(6) << gammas[m] << " | "
                  << std::setw(17) << std::setprecision(8) << c_gem[m] << " | "
                  << std::setw(18) << std::setprecision(6) << (-6.0 * c_gem[m] * gammas[m]) << "\n";
    }
    std::cout << "Final Hall Residual J_2e = " << std::scientific << std::setprecision(4) << hall_res << std::fixed << "\n";
}

// Stage 2: Optimise c_gem by minimising Hall's double-excitation residual at fixed H_core & tensors
template <typename StepFunc>
inline void optimise_geminal_coeffs(DVec& c_gem, StepFunc&& eval_res) {
    double r_best = eval_res(c_gem);
    DVec steps(c_gem.size(), 0.015);
    for (int cyc = 0; cyc < 6; ++cyc) {
        bool imp = false;
        for (size_t m = 0; m < c_gem.size(); ++m) {
            for (double dir : {-1.0, 1.0}) {
                DVec c_try = c_gem;
                c_try[m] += dir * steps[m];
                if (c_try[m] > 0.02 || c_try[m] < -0.08) continue;
                double r_try = eval_res(c_try);
                if (std::isfinite(r_try) && r_try > 1e-14 && r_try < r_best - 1e-9) {
                    c_gem = c_try;
                    r_best = r_try;
                    imp = true;
                }
            }
        }
        if (!imp) for (double& s : steps) s *= 0.5;
    }
}
// Export 80x80 yz-plane electron density CSV (including renormalised e^{2u(r)} cusp factor)
inline void export_general_density(
    const SimulationConfig& cfg,
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const Mat& P_rhf,
    const Mat& P_tc,
    bool use_slater)
{
    const int N = static_cast<int>(basis.size());
    int ne = 0; for (const auto& at : atoms) ne += at.Z;
    auto& L = global_slater_L();

    auto eval_u = [&](const Vec3& r) -> double {
        if (!use_slater) return 0.0;
        double u = 0.0;
        for (size_t A = 0; A < atoms.size(); ++A)
            u += L.c[A] * std::exp(-L.a[A] * (r - atoms[A].pos).norm());
        return u;
    };

    // Compute exact normalisation integral int e^{2u(r)} rho_Phi(r) dr on Becke grid
    double norm_tc = static_cast<double>(ne);
    if (use_slater) {
        auto grd = build_becke_grid(atoms, 50);
        double acc = 0.0;
        DVec chi(N); Vec3 dummy;
        for (const auto& gp : grd) {
            for (int m = 0; m < N; ++m) eval_bf_and_grad(basis[m], gp.r, chi[m], dummy);
            double rp = 0.0;
            for (int m = 0; m < N; ++m)
                for (int n = 0; n < N; ++n)
                    rp += P_tc(m, n) * chi[m] * chi[n];
            acc += gp.weight * std::exp(2.0 * eval_u(gp.r)) * rp;
        }
        if (acc > 1e-10) norm_tc = acc;
    }
    double scale_tc = static_cast<double>(ne) / norm_tc;

    std::string fname = cfg.molecule_name + "_density.csv";
    std::ofstream out(fname);
    out << "y_Bohr,z_Bohr,rho_RHF,rho_HallTC,delta_rho\n";

    int grid = 80;
    double lo = -3.0, hi = 3.0;
    DVec chi(N); Vec3 dummy;
    for (int iy = 0; iy < grid; ++iy) {
        double y = lo + (hi - lo) * iy / (grid - 1);
        for (int iz = 0; iz < grid; ++iz) {
            double z = lo + (hi - lo) * iz / (grid - 1);
            Vec3 r(0.0, y, z);
            for (int m = 0; m < N; ++m) eval_bf_and_grad(basis[m], r, chi[m], dummy);
            double rr = 0.0, rt = 0.0;
            for (int m = 0; m < N; ++m)
                for (int n = 0; n < N; ++n) {
                    double prod = chi[m] * chi[n];
                    rr += P_rhf(m, n) * prod;
                    rt += P_tc(m, n) * prod;
                }
            rt *= scale_tc * std::exp(2.0 * eval_u(r));
            out << y << "," << z << "," << rr << "," << rt << "," << (rt - rr) << "\n";
        }
    }
    std::cout << "Saved 80x80 electron density grid to " << fname << std::endl;
}

} // namespace hall_tc
