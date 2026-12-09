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

    double xmin = -3.0, xmax = 3.0, ymin = -3.0, ymax = 3.0, zmin = -3.0, zmax = 3.0;
    for (const auto& at : atoms) {
        xmin = std::min(xmin, at.pos.x() - 3.0);
        xmax = std::max(xmax, at.pos.x() + 3.0);
        ymin = std::min(ymin, at.pos.y() - 3.0);
        ymax = std::max(ymax, at.pos.y() + 3.0);
        zmin = std::min(zmin, at.pos.z() - 3.0);
        zmax = std::max(zmax, at.pos.z() + 3.0);
    }

    auto eval_dens_pt = [&](const Vec3& r, double& rr_out, double& rt_out) {
        DVec chi(N); Vec3 dummy;
        for (int m = 0; m < N; ++m) eval_bf_and_grad(basis[m], r, chi[m], dummy);
        double rr = 0.0, rt = 0.0;
        for (int m = 0; m < N; ++m) {
            for (int n = 0; n < N; ++n) {
                double prod = chi[m] * chi[n];
                rr += P_rhf(m, n) * prod;
                rt += P_tc(m, n) * prod;
            }
        }
        rt *= scale_tc * std::exp(2.0 * eval_u(r));
        rr_out = rr;
        rt_out = rt;
    };

    // 1. 2D (y, z) grid: x=0 slice + x-integrated projection (shows out-of-plane H atoms)
    std::string fname = cfg.molecule_name + "_density.csv";
    std::ofstream out(fname);
    out << "y_Bohr,z_Bohr,rho_RHF,rho_HallTC,delta_rho,rho_RHF_proj,rho_HallTC_proj,delta_rho_proj\n";

    int grid = 120;
    int nx_proj = 48;
    double dx_proj = (xmax - xmin) / (nx_proj - 1);
    std::vector<double> slice_rr(grid * grid), slice_rt(grid * grid);
    std::vector<double> proj_rr(grid * grid), proj_rt(grid * grid);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int iy = 0; iy < grid; ++iy) {
        for (int iz = 0; iz < grid; ++iz) {
            double y = ymin + (ymax - ymin) * iy / (grid - 1);
            double z = zmin + (zmax - zmin) * iz / (grid - 1);
            double rr0 = 0.0, rt0 = 0.0;
            eval_dens_pt(Vec3(0.0, y, z), rr0, rt0);
            slice_rr[iy * grid + iz] = rr0;
            slice_rt[iy * grid + iz] = rt0;

            double pr = 0.0, pt = 0.0;
            for (int ix = 0; ix < nx_proj; ++ix) {
                double x = xmin + dx_proj * ix;
                double wx = (ix == 0 || ix == nx_proj - 1) ? 0.5 * dx_proj : dx_proj;
                double rrx = 0.0, rtx = 0.0;
                eval_dens_pt(Vec3(x, y, z), rrx, rtx);
                pr += wx * rrx;
                pt += wx * rtx;
            }
            proj_rr[iy * grid + iz] = pr;
            proj_rt[iy * grid + iz] = pt;
        }
    }

    for (int iy = 0; iy < grid; ++iy) {
        double y = ymin + (ymax - ymin) * iy / (grid - 1);
        for (int iz = 0; iz < grid; ++iz) {
            double z = zmin + (zmax - zmin) * iz / (grid - 1);
            int idx = iy * grid + iz;
            out << y << "," << z << ","
                << slice_rr[idx] << "," << slice_rt[idx] << "," << (slice_rt[idx] - slice_rr[idx]) << ","
                << proj_rr[idx]  << "," << proj_rt[idx]  << "," << (proj_rt[idx]  - proj_rr[idx])  << "\n";
        }
    }
    std::cout << "Saved 120x120 electron density grid (slice + x-projection) to " << fname << std::endl;

    // 2. 3D Gaussian .cube files for VMD / Avogadro / PyMOL
    int nx = 48, ny = 48, nz = 48;
    double hx = (xmax - xmin) / (nx - 1);
    double hy = (ymax - ymin) / (ny - 1);
    double hz = (zmax - zmin) / (nz - 1);
    std::vector<double> cube_rr(nx * ny * nz), cube_rt(nx * ny * nz);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            double x = xmin + hx * ix;
            double y = ymin + hy * iy;
            for (int iz = 0; iz < nz; ++iz) {
                double z = zmin + hz * iz;
                double rr = 0.0, rt = 0.0;
                eval_dens_pt(Vec3(x, y, z), rr, rt);
                int id3 = (ix * ny + iy) * nz + iz;
                cube_rr[id3] = rr;
                cube_rt[id3] = rt;
            }
        }
    }

    auto write_cube = [&](const std::string& cpath, const std::string& title, const std::vector<double>& data) {
        std::ofstream cf(cpath);
        cf << cfg.molecule_name << " - " << title << "\n";
        cf << "Generated by FactorisedWavefunction solver (units: Bohr)\n";
        cf << std::setw(5) << atoms.size() << std::fixed << std::setprecision(6)
           << std::setw(12) << xmin << std::setw(12) << ymin << std::setw(12) << zmin << "\n";
        cf << std::setw(5) << nx << std::setw(12) << hx << std::setw(12) << 0.0 << std::setw(12) << 0.0 << "\n";
        cf << std::setw(5) << ny << std::setw(12) << 0.0 << std::setw(12) << hy << std::setw(12) << 0.0 << "\n";
        cf << std::setw(5) << nz << std::setw(12) << 0.0 << std::setw(12) << 0.0 << std::setw(12) << hz << "\n";
        for (const auto& at : atoms) {
            cf << std::setw(5) << at.Z << std::setw(12) << static_cast<double>(at.Z)
               << std::setw(12) << at.pos.x() << std::setw(12) << at.pos.y() << std::setw(12) << at.pos.z() << "\n";
        }
        cf << std::scientific << std::setprecision(5);
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int iz = 0; iz < nz; ++iz) {
                    cf << std::setw(13) << data[(ix * ny + iy) * nz + iz];
                    if (iz % 6 == 5) cf << "\n";
                }
                if (nz % 6 != 0) cf << "\n";
            }
        }
        std::cout << "Saved 3D cube file to " << cpath << std::endl;
    };

    write_cube(cfg.molecule_name + "_HallTC.cube", "HallTC Electron Density", cube_rt);
    write_cube(cfg.molecule_name + "_RHF.cube", "Floating RHF Electron Density", cube_rr);
}

} // namespace hall_tc
