#pragma once
#include "integrals.hpp"
#include <vector>

// Compute analytic nuclear gradient (dE / dR_atom) for closed-shell RHF / Hall-TC
// Includes:
// 1. Nuclear-nuclear repulsion gradient
// 2. Pulay basis-function center derivatives (dS/dR, dT/dR, dV/dR, dERI/dR)
// 3. Hellmann-Feynman nuclear-electron attraction operator derivative
// 4. Energy-weighted density matrix Pulay force (-Tr[W * dS/dR])
std::vector<Eigen::Vector3d> compute_analytic_gradients(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const std::vector<int>& bf_atom_map,
    const Eigen::MatrixXd& P,
    const Eigen::MatrixXd& W_energy_weighted,
    const std::vector<double>& c_gem,
    const std::vector<double>& gammas);
