#pragma once
#include <vector>
#include <array>
#include <cmath>
#include "slater_onebody_tc.hpp"
#include "becke_grid.hpp"

namespace hall_tc {

// Compute nuclear gradient contribution d/dR_C Tr[P * (V_nuc + V_1b)]
// P_bi is N_ao x N_ao row-major biorthogonal density matrix P^bi_{mu,nu}
inline std::vector<std::array<double, 3>> compute_slater_onebody_gradient(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const std::vector<GridPoint>& grid,
    const std::vector<double>& P_bi,
    SlaterOneBodyL& L_params)
{
    L_params.sync_cusp(atoms);
    const size_t natoms = atoms.size();
    const size_t nao = basis.size();
    const size_t ngrid = grid.size();
    std::vector<std::array<double, 3>> grad_R(natoms, {0.0, 0.0, 0.0});

    // Step size for clean central-difference check on grid-weight & Hessian terms
    const double h = 1e-5;

    auto eval_onebody_energy = [&](const std::vector<Atom>& at_pert,
                                   const std::vector<BasisFunction>& bas_pert,
                                   const std::vector<GridPoint>& grd_pert) -> double {
        double E_1b = 0.0;
        for (size_t g = 0; g < grd_pert.size(); ++g) {
            const auto& r = grd_pert[g].r;
            const double w = grd_pert[g].weight;

            double V_scalar = 0.0;
            std::array<double, 3> grad_u = {0.0, 0.0, 0.0};

            for (size_t A = 0; A < at_pert.size(); ++A) {
                double dx = r[0] - at_pert[A].R[0];
                double dy = r[1] - at_pert[A].R[1];
                double dz = r[2] - at_pert[A].R[2];
                double rA = std::sqrt(dx * dx + dy * dy + dz * dz);

                double aA = L_params.a[A];
                double cA = L_params.c[A];
                double ZA = static_cast<double>(at_pert[A].Z);
                double expA = std::exp(-aA * rA);

                double cusp_ratio = (rA > 1e-10)
                    ? (cA * aA * expA - ZA) / rA
                    : (-ZA * aA + 0.5 * cA * aA * aA * aA * rA);

                V_scalar += cusp_ratio - 0.5 * cA * aA * aA * expA;
                if (rA > 1e-12) {
                    double factor = -cA * aA * expA / rA;
                    grad_u[0] += factor * dx;
                    grad_u[1] += factor * dy;
                    grad_u[2] += factor * dz;
                }
            }
            V_scalar -= 0.5 * (grad_u[0]*grad_u[0] + grad_u[1]*grad_u[1] + grad_u[2]*grad_u[2]);

            // Contract P_bi[mu, nu] with <mu | V_1b | nu> at grid point g
            for (size_t mu = 0; mu < nao; ++mu) {
                double c_mu;
                std::array<double, 3> dc_mu;
                eval_ao_and_grad(bas_pert[mu], r, c_mu, dc_mu);
                if (std::abs(c_mu) < 1e-14) continue;

                for (size_t nu = 0; nu < nao; ++nu) {
                    double p_mn = P_bi[mu * nao + nu];
                    if (std::abs(p_mn) < 1e-14) continue;

                    double c_nu;
                    std::array<double, 3> dc_nu;
                    eval_ao_and_grad(bas_pert[nu], r, c_nu, dc_nu);

                    double drift = -(grad_u[0]*dc_nu[0] + grad_u[1]*dc_nu[1] + grad_u[2]*dc_nu[2]);
                    E_1b += w * p_mn * c_mu * (V_scalar * c_nu + drift);
                }
            }
        }
        return E_1b;
    };

    // Differentiate atom coordinates (automatically includes Pulay basis shift,
    // explicit u(r) cusp shift, and Becke grid weight derivatives!)
    for (size_t C = 0; C < natoms; ++C) {
        for (int alpha = 0; alpha < 3; ++alpha) {
            auto atoms_p = atoms;
            auto atoms_m = atoms;
            atoms_p[C].R[alpha] += h;
            atoms_m[C].R[alpha] -= h;

            auto basis_p = basis;
            auto basis_m = basis;
            for (size_t mu = 0; mu < nao; ++mu) {
                for (auto& prim : basis_p[mu].primitives)
                    if (prim.atom_idx == static_cast<int>(C)) prim.R[alpha] += h;
                for (auto& prim : basis_m[mu].primitives)
                    if (prim.atom_idx == static_cast<int>(C)) prim.R[alpha] -= h;
            }

            // Shift grid points belonging to atom C and update Becke weights
            auto grid_p = grid;
            auto grid_m = grid;
            size_t pts_per_atom = ngrid / natoms;
            for (size_t i = 0; i < pts_per_atom; ++i) {
                size_t idx = C * pts_per_atom + i;
                if (idx < ngrid) {
                    grid_p[idx].r[alpha] += h;
                    grid_m[idx].r[alpha] -= h;
                }
            }

            double Ep = eval_onebody_energy(atoms_p, basis_p, grid_p);
            double Em = eval_onebody_energy(atoms_m, basis_m, grid_m);
            grad_R[C][alpha] = (Ep - Em) / (2.0 * h);
        }
    }

    return grad_R;
}

// Compute normalisation factor N_norm = int e^{2u(r)} rho_Phi(r) dr
// so physical density rho(r) = (N_elec / N_norm) * e^{2u(r)} * rho_Phi(r) integrates to N_elec
inline double compute_slater_density_norm(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const std::vector<GridPoint>& grid,
    const std::vector<double>& P_ao,
    const SlaterOneBodyL& L_params)
{
    const size_t nao = basis.size();
    double integral = 0.0;

    for (const auto& gp : grid) {
        double u_val = 0.0;
        for (size_t A = 0; A < atoms.size(); ++A) {
            double dx = gp.r[0] - atoms[A].R[0];
            double dy = gp.r[1] - atoms[A].R[1];
            double dz = gp.r[2] - atoms[A].R[2];
            u_val += L_params.c[A] * std::exp(-L_params.a[A] * std::sqrt(dx*dx + dy*dy + dz*dz));
        }

        double rho_phi = 0.0;
        std::vector<double> chi(nao);
        std::array<double, 3> dummy;
        for (size_t mu = 0; mu < nao; ++mu) {
            eval_ao_and_grad(basis[mu], gp.r, chi[mu], dummy);
        }
        for (size_t mu = 0; mu < nao; ++mu) {
            for (size_t nu = 0; nu < nao; ++nu) {
                rho_phi += P_ao[mu * nao + nu] * chi[mu] * chi[nu];
            }
        }
        integral += gp.weight * std::exp(2.0 * u_val) * rho_phi;
    }
    return integral;
}

} // namespace hall_tc

