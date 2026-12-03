#include <vector>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>

struct Atom {
    int Z;
    std::array<double, 3> R; // Bohr
};

struct GridPoint {
    std::array<double, 3> r; // Cartesian coordinates (Bohr)
    double weight;           // Becke * radial * Lebedev quadrature weight
};

struct CartesianPrimitive {
    int atom_idx;
    std::array<double, 3> R; // Center (Bohr)
    std::array<int, 3> l;    // Angular momentum (lx, ly, lz) for s, p, d
    double alpha;            // Gaussian exponent
    double norm_coeff;       // Contraction * normalization coefficient
};

struct BasisFunction {
    std::vector<CartesianPrimitive> primitives;
};

struct SlaterOneBodyL {
    std::vector<double> a; // Optimisable Slater exponent per atom (a0^-1)
    bool enforce_cusp = true;
    std::vector<double> c; // Amplitude per atom (c_A = Z_A / a_A if cusp enforced)

    void sync_cusp(const std::vector<Atom>& atoms) {
        c.resize(atoms.size());
        if (enforce_cusp) {
            for (size_t A = 0; A < atoms.size(); ++A) {
                c[A] = static_cast<double>(atoms[A].Z) / a[A];
            }
        }
    }

    void print_parameters(const std::vector<Atom>& atoms, std::ostream& os = std::cout) const {
        os << "\n=== Optimised One-Body Slater Factor u(r) = sum_A c_A exp(-a_A |r - R_A|) ===\n";
        os << " Atom |  Z |    a_A (Bohr^-1) |        c_A       | Effective Cusp (c_A * a_A)\n";
        os << "------+----+------------------+------------------+---------------------------\n";
        for (size_t A = 0; A < atoms.size(); ++A) {
            os << std::setw(5) << A << " | "
               << std::setw(2) << atoms[A].Z << " | "
               << std::setw(16) << std::fixed << std::setprecision(6) << a[A] << " | "
               << std::setw(16) << std::setprecision(8) << c[A] << " | "
               << std::setw(16) << std::setprecision(6) << (c[A] * a[A]) << "\n";
        }
    }
};

// Evaluate contracted Cartesian Gaussian value chi_mu(r) and gradient grad chi_mu(r)
inline void eval_ao_and_grad(
    const BasisFunction& bf,
    const std::array<double, 3>& r,
    double& val,
    std::array<double, 3>& grad)
{
    val = 0.0;
    grad = {0.0, 0.0, 0.0};

    for (const auto& p : bf.primitives) {
        double dx = r[0] - p.R[0];
        double dy = r[1] - p.R[1];
        double dz = r[2] - p.R[2];
        double r2 = dx * dx + dy * dy + dz * dz;
        double exp_term = p.norm_coeff * std::exp(-p.alpha * r2);

        auto poly = [](double x, int l) -> double {
            if (l == 0) return 1.0;
            if (l == 1) return x;
            if (l == 2) return x * x;
            return std::pow(x, l);
        };
        auto dpoly = [&](double x, int l) -> double {
            double term1 = (l > 0) ? l * poly(x, l - 1) : 0.0;
            double term2 = -2.0 * p.alpha * x * poly(x, l);
            return term1 + term2;
        };

        double px = poly(dx, p.l[0]);
        double py = poly(dy, p.l[1]);
        double pz = poly(dz, p.l[2]);

        val     += exp_term * px * py * pz;
        grad[0] += exp_term * dpoly(dx, p.l[0]) * py * pz;
        grad[1] += exp_term * px * dpoly(dy, p.l[1]) * pz;
        grad[2] += exp_term * px * py * dpoly(dz, p.l[2]);
    }
}

// Build H_core_TC = T + V_eff_nonsingular + V_drift (size N_ao x N_ao, row-major)
// Pass analytical kinetic energy matrix T_ao directly from your Obara-Saika engine.
std::vector<double> build_slater_tc_core_hamiltonian(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const std::vector<GridPoint>& grid,
    const std::vector<double>& T_ao,
    SlaterOneBodyL& L_params)
{
    L_params.sync_cusp(atoms);
    const size_t nao = basis.size();
    const size_t ngrid = grid.size();
    std::vector<double> H_tc = T_ao; // Start from exact analytical kinetic energy T

    // Precompute AO values and gradients on the quadrature grid
    std::vector<double> chi(ngrid * nao, 0.0);
    std::vector<std::array<double, 3>> dchi(ngrid * nao);

    for (size_t g = 0; g < ngrid; ++g) {
        for (size_t mu = 0; mu < nao; ++mu) {
            eval_ao_and_grad(basis[mu], grid[g].r, chi[g * nao + mu], dchi[g * nao + mu]);
        }
    }

    // Accumulate grid integrals for nonsingular V_nuc + V_1b
    for (size_t g = 0; g < ngrid; ++g) {
        const auto& r = grid[g].r;
        const double w = grid[g].weight;

        double V_scalar = 0.0;
        std::array<double, 3> grad_u = {0.0, 0.0, 0.0};

        for (size_t A = 0; A < atoms.size(); ++A) {
            double dx = r[0] - atoms[A].R[0];
            double dy = r[1] - atoms[A].R[1];
            double dz = r[2] - atoms[A].R[2];
            double rA = std::sqrt(dx * dx + dy * dy + dz * dz);

            double aA = L_params.a[A];
            double cA = L_params.c[A];
            double ZA = static_cast<double>(atoms[A].Z);
            double expA = std::exp(-aA * rA);

            // Smooth ratio (cA*aA*exp(-aA*rA) - ZA) / rA -> -ZA*aA when cA*aA == ZA and rA -> 0
            double cusp_ratio = (rA > 1e-10)
                ? (cA * aA * expA - ZA) / rA
                : (-ZA * aA + 0.5 * cA * aA * aA * aA * rA);

            // Scalar part: (cA*aA*exp(-aA*rA) - ZA)/rA - 0.5 * cA * aA^2 * exp(-aA*rA)
            V_scalar += cusp_ratio - 0.5 * cA * aA * aA * expA;

            // Gradient of u(r): -cA * aA * exp(-aA*rA) * r_hat
            if (rA > 1e-12) {
                double factor = -cA * aA * expA / rA;
                grad_u[0] += factor * dx;
                grad_u[1] += factor * dy;
                grad_u[2] += factor * dz;
            }
        }

        // Subtract 0.5 * |grad u|^2
        V_scalar -= 0.5 * (grad_u[0]*grad_u[0] + grad_u[1]*grad_u[1] + grad_u[2]*grad_u[2]);

        // Contract into H_tc[mu, nu] (non-Hermitian due to -grad_u . grad_nu)
        for (size_t mu = 0; mu < nao; ++mu) {
            double c_mu = w * chi[g * nao + mu];
            for (size_t nu = 0; nu < nao; ++nu) {
                double drift = -(grad_u[0] * dchi[g * nao + nu][0] +
                                 grad_u[1] * dchi[g * nao + nu][1] +
                                 grad_u[2] * dchi[g * nao + nu][2]);
                H_tc[mu * nao + nu] += c_mu * (V_scalar * chi[g * nao + nu] + drift);
            }
        }
    }

    return H_tc;
}

