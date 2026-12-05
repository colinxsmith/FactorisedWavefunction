#pragma once
#include <vector>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include "integrals.hpp"

namespace hall_tc {

struct GridPoint {
    Eigen::Vector3d r;
    double weight;
};

struct SlaterOneBodyL {
    std::vector<double> a;       // Slater exponent per atom (Bohr^-1)
    std::vector<double> c;       // Amplitude per atom
    bool enforce_cusp = true;    // c_A = Z_A / a_A cancels -Z_A/r_A singularity

    void sync_cusp(const std::vector<Atom>& atoms) {
        c.resize(atoms.size());
        if (enforce_cusp) {
            for (size_t A = 0; A < atoms.size(); ++A) {
                c[A] = static_cast<double>(atoms[A].Z) / a[A];
            }
        }
    }

    void print_summary(const std::vector<Atom>& atoms, std::ostream& os = std::cout) const {
        os << "\n=== Converged One-Body Slater Factor u(r) = sum_A c_A exp(-a_A |r - R_A|) ===\n";
        os << " Atom | Z |    a_A (Bohr^-1) |        c_A       | Cusp (c_A * a_A)\n";
        os << "------+---+------------------+------------------+------------------\n";
        for (size_t A = 0; A < atoms.size(); ++A) {
            os << std::setw(5) << A << " | "
               << std::setw(1) << atoms[A].Z << " | "
               << std::setw(16) << std::fixed << std::setprecision(6) << a[A] << " | "
               << std::setw(16) << std::setprecision(8) << c[A] << " | "
               << std::setw(16) << std::setprecision(6) << (c[A] * a[A]) << "\n";
        }
    }
};

inline SlaterOneBodyL& global_slater_L() {
    static SlaterOneBodyL instance;
    return instance;
}

// 50-point Lebedev angular quadrature (exact through l = 11)
struct AngPt { double x, y, z, w; };

inline std::vector<AngPt> get_lebedev_50() {
    std::vector<AngPt> pts;
    const double w1 = 0.01269841269841270, w2 = 0.02257495590828924;
    const double w3 = 0.02109375000000000, w4 = 0.02017333553791887;
    const double s[2] = {1.0, -1.0};
    for (double sx : s) {
        pts.push_back({sx, 0.0, 0.0, w1});
        pts.push_back({0.0, sx, 0.0, w1});
        pts.push_back({0.0, 0.0, sx, w1});
    }
    const double c2 = 1.0 / std::sqrt(2.0);
    for (double sx : s)
        for (double sy : s) {
            pts.push_back({sx * c2, sy * c2, 0.0, w2});
            pts.push_back({sx * c2, 0.0, sy * c2, w2});
            pts.push_back({0.0, sx * c2, sy * c2, w2});
        }
    const double c3 = 1.0 / std::sqrt(3.0);
    for (double sx : s)
        for (double sy : s)
            for (double sz : s)
                pts.push_back({sx * c3, sy * c3, sz * c3, w3});
    const double a = 0.3015113445777636, b = 0.9045340337332909;
    for (double sx : s)
        for (double sy : s)
            for (double sz : s) {
                pts.push_back({sx * a, sy * a, sz * b, w4});
                pts.push_back({sx * a, sy * b, sz * a, w4});
                pts.push_back({sx * b, sy * a, sz * a, w4});
            }
    return pts;
}

inline double becke_weight(size_t target, const Eigen::Vector3d& r, const std::vector<Atom>& atoms) {
    const size_t n = atoms.size();
    if (n == 1) return 1.0;
    double dist[32], P[32];
    for (size_t A = 0; A < n; ++A) {
        dist[A] = (r - atoms[A].pos).norm();
        P[A] = 1.0;
    }
    for (size_t A = 0; A < n; ++A) {
        for (size_t B = 0; B < n; ++B) {
            if (A == B) continue;
            double mu = (dist[A] - dist[B]) / (atoms[A].pos - atoms[B].pos).norm();
            for (int k = 0; k < 3; ++k) mu = 1.5 * mu - 0.5 * mu * mu * mu;
            P[A] *= 0.5 * (1.0 - mu);
        }
    }
    double sumP = 0.0;
    for (size_t A = 0; A < n; ++A) sumP += P[A];
    return (sumP > 1e-30) ? (P[target] / sumP) : 0.0;
}

inline const std::vector<GridPoint>& get_cached_becke_grid(const std::vector<Atom>& atoms, int n_rad = 60) {
    static std::vector<Atom> cached_atoms;
    static int cached_nrad = -1;
    static std::vector<GridPoint> cached_grid;

    bool same = (cached_nrad == n_rad && cached_atoms.size() == atoms.size());
    if (same) {
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (cached_atoms[i].Z != atoms[i].Z ||
                (cached_atoms[i].pos - atoms[i].pos).squaredNorm() > 1e-28) {
                same = false;
                break;
            }
        }
    }
    if (same) return cached_grid;

    const auto ang = get_lebedev_50();
    const double four_pi = 4.0 * M_PI;
    cached_grid.clear();
    cached_grid.reserve(atoms.size() * n_rad * ang.size());

    for (size_t A = 0; A < atoms.size(); ++A) {
        double R_scale = (atoms[A].Z == 1) ? 0.65 : 1.15;
        for (int i = 1; i <= n_rad; ++i) {
            double q = static_cast<double>(i) / (n_rad + 1.0);
            double omq = 1.0 - q;
            double r_rad = R_scale * (q * q) / (omq * omq);
            double dr_dq = 2.0 * R_scale * q / (omq * omq * omq);
            double w_rad = (r_rad * r_rad * dr_dq) / (n_rad + 1.0);
            for (const auto& ap : ang) {
                Eigen::Vector3d r = atoms[A].pos + r_rad * Eigen::Vector3d(ap.x, ap.y, ap.z);
                double w = becke_weight(A, r, atoms) * w_rad * four_pi * ap.w;
                if (w > 1e-16) cached_grid.push_back({r, w});
            }
        }
    }
    cached_atoms = atoms;
    cached_nrad = n_rad;
    return cached_grid;
}

inline std::vector<GridPoint> build_becke_grid(const std::vector<Atom>& atoms, int n_rad = 60) {
    return get_cached_becke_grid(atoms, n_rad);
}

inline void eval_bf_and_grad(
    const BasisFunction& bf, const Eigen::Vector3d& r,
    double& val, Eigen::Vector3d& grad)
{
    val = 0.0;
    grad.setZero();
    Eigen::Vector3d d = r - bf.center;
    double r2 = d.squaredNorm();

    auto poly = [](double x, int l) -> double {
        return (l == 0) ? 1.0 : (l == 1) ? x : (l == 2) ? x * x : std::pow(x, l);
    };

    for (const auto& p : bf.prims) {
        double e = p.coeff * std::exp(-p.alpha * r2);
        auto dpoly = [&](double x, int l) -> double {
            return ((l > 0) ? l * poly(x, l - 1) : 0.0) - 2.0 * p.alpha * x * poly(x, l);
        };
        double px = poly(d.x(), bf.ang[0]);
        double py = poly(d.y(), bf.ang[1]);
        double pz = poly(d.z(), bf.ang[2]);
        val      += e * px * py * pz;
        grad.x() += e * dpoly(d.x(), bf.ang[0]) * py * pz;
        grad.y() += e * px * dpoly(d.y(), bf.ang[1]) * pz;
        grad.z() += e * px * py * dpoly(d.z(), bf.ang[2]);
    }
}

// Build nonsingular H_core_TC = T + V_nuc + V_1b for u(r) = sum_A c_A exp(-a_A |r - R_A|)
inline Eigen::MatrixXd build_slater_H_core(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const Eigen::MatrixXd& T,
    int n_rad = 60)
{
    auto& L = global_slater_L();
    if (L.a.size() != atoms.size()) {
        L.a.resize(atoms.size());
        for (size_t A = 0; A < atoms.size(); ++A) {
            L.a[A] = (atoms[A].Z == 1) ? 1.05 : (atoms[A].Z - 0.30);
        }
        L.enforce_cusp = true;
    }
    L.sync_cusp(atoms);

    const int N = static_cast<int>(basis.size());
    const auto& grid = get_cached_becke_grid(atoms, n_rad);
    const Eigen::Index ngrid = static_cast<Eigen::Index>(grid.size());

    Eigen::MatrixXd X(ngrid, N);
    Eigen::MatrixXd dX(ngrid, N), dY(ngrid, N), dZ(ngrid, N);
    Eigen::VectorXd wV(ngrid), wUx(ngrid), wUy(ngrid), wUz(ngrid);

    #pragma omp parallel for schedule(static)
    for (Eigen::Index g = 0; g < ngrid; ++g) {
        const auto& r = grid[g].r;
        const double w = grid[g].weight;

        for (int mu = 0; mu < N; ++mu) {
            double v;
            Eigen::Vector3d dv;
            eval_bf_and_grad(basis[mu], r, v, dv);
            X(g, mu)  = v;
            dX(g, mu) = dv.x();
            dY(g, mu) = dv.y();
            dZ(g, mu) = dv.z();
        }

        double V_scalar = 0.0;
        Eigen::Vector3d grad_u = Eigen::Vector3d::Zero();

        for (size_t A = 0; A < atoms.size(); ++A) {
            Eigen::Vector3d dR = r - atoms[A].pos;
            double rA = dR.norm();
            double aA = L.a[A], cA = L.c[A], ZA = static_cast<double>(atoms[A].Z);
            double expA = std::exp(-aA * rA);

            double cusp_ratio = (rA > 1e-10)
                ? (cA * aA * expA - ZA) / rA
                : (-ZA * aA + 0.5 * cA * aA * aA * aA * rA);

            V_scalar += cusp_ratio - 0.5 * cA * aA * aA * expA;
            if (rA > 1e-12) grad_u += (-cA * aA * expA / rA) * dR;
        }
        V_scalar -= 0.5 * grad_u.squaredNorm();

        wV(g)  = w * V_scalar;
        wUx(g) = -w * grad_u.x();
        wUy(g) = -w * grad_u.y();
        wUz(g) = -w * grad_u.z();
    }

    Eigen::MatrixXd H_tc = T;
    H_tc.noalias() += X.transpose() * (wV.asDiagonal() * X);
    H_tc.noalias() += X.transpose() * (wUx.asDiagonal() * dX + wUy.asDiagonal() * dY + wUz.asDiagonal() * dZ);
    return H_tc;
}
// Adjust nuclear gradient: replace bare V_nuc derivative with exact Slater (V_nuc + V_1b) derivative
inline void adjust_slater_nuclear_gradient(
    const std::vector<Atom>& atoms,
    const std::vector<BasisFunction>& basis,
    const Eigen::MatrixXd& P_tc,
    std::vector<Eigen::Vector3d>& grad_out,
    int n_rad = 60)
{
    auto& L = global_slater_L();
    L.sync_cusp(atoms);
    const size_t natoms = atoms.size();
    const int N = static_cast<int>(basis.size());
    const double h = 1e-5;

    auto eval_V_total_energy = [&](const std::vector<Atom>& at_p,
                                   const std::vector<BasisFunction>& bas_p,
                                   const std::vector<GridPoint>& grd_p) -> double {
        double E_v = 0.0;
        for (const auto& gp : grd_p) {
            const auto& r = gp.r;
            const double w = gp.weight;
            double V_scalar = 0.0;
            Eigen::Vector3d grad_u = Eigen::Vector3d::Zero();

            for (size_t A = 0; A < at_p.size(); ++A) {
                Eigen::Vector3d dR = r - at_p[A].pos;
                double rA = dR.norm();
                double aA = L.a[A], cA = L.c[A], ZA = static_cast<double>(at_p[A].Z);
                double expA = std::exp(-aA * rA);
                double cusp = (rA > 1e-10) ? (cA * aA * expA - ZA) / rA : (-ZA * aA + 0.5 * cA * aA * aA * aA * rA);
                V_scalar += cusp - 0.5 * cA * aA * aA * expA;
                if (rA > 1e-12) grad_u += (-cA * aA * expA / rA) * dR;
            }
            V_scalar -= 0.5 * grad_u.squaredNorm();

            std::vector<double> chi(N);
            std::vector<Eigen::Vector3d> dchi(N);
            for (int mu = 0; mu < N; ++mu) eval_bf_and_grad(bas_p[mu], r, chi[mu], dchi[mu]);

            for (int mu = 0; mu < N; ++mu) {
                if (std::abs(chi[mu]) < 1e-14) continue;
                for (int nu = 0; nu < N; ++nu) {
                    double p_mn = P_tc(mu, nu);
                    if (std::abs(p_mn) < 1e-14) continue;
                    E_v += w * p_mn * chi[mu] * (V_scalar * chi[nu] - grad_u.dot(dchi[nu]));
                }
            }
        }
        return E_v;
    };

    // Also subtract the bare V_nuc derivative that compute_analytic_gradients included
    auto eval_bare_Vnuc_energy = [&](const std::vector<Atom>& at_p,
                                     const std::vector<BasisFunction>& bas_p) -> double {
        double E_bare = 0.0;
        for (int mu = 0; mu < N; ++mu)
            for (int nu = 0; nu < N; ++nu) {
                double p_mn = P_tc(mu, nu);
                if (std::abs(p_mn) < 1e-14) continue;
                for (const auto& pi : bas_p[mu].prims)
                    for (const auto& pj : bas_p[nu].prims)
                        for (const auto& at : at_p)
                            E_bare += p_mn * pi.coeff * pj.coeff * at.Z *
                                      prim_nuclear(pi.alpha, bas_p[mu].center, bas_p[mu].ang,
                                                   pj.alpha, bas_p[nu].center, bas_p[nu].ang, at.pos);
            }
        return E_bare;
    };

    const auto grid0 = build_becke_grid(atoms, n_rad);
    const size_t pts_per_atom = grid0.size() / natoms;

    for (size_t C = 0; C < natoms; ++C) {
        for (int alpha = 0; alpha < 3; ++alpha) {
            auto at_p = atoms, at_m = atoms;
            at_p[C].pos[alpha] += h;
            at_m[C].pos[alpha] -= h;

            auto bas_p = basis, bas_m = basis;
            for (int mu = 0; mu < N; ++mu) {
                if ((basis[mu].center - atoms[C].pos).norm() < 1e-10) {
                    bas_p[mu].center[alpha] += h;
                    bas_m[mu].center[alpha] -= h;
                }
            }

            auto grd_p = grid0, grd_m = grid0;
            for (size_t i = 0; i < pts_per_atom; ++i) {
                size_t idx = C * pts_per_atom + i;
                if (idx < grid0.size()) {
                    grd_p[idx].r[alpha] += h;
                    grd_m[idx].r[alpha] -= h;
                }
            }

            double dE_slater = (eval_V_total_energy(at_p, bas_p, grd_p) - eval_V_total_energy(at_m, bas_m, grd_m)) / (2.0 * h);
            double dE_bare   = (eval_bare_Vnuc_energy(at_p, bas_p) - eval_bare_Vnuc_energy(at_m, bas_m)) / (2.0 * h);
            grad_out[C][alpha] += (dE_slater - dE_bare);
        }
    }
}

// 2D Nelder-Mead / coordinate search to optimise (a_O, a_H) for H2O at current geometry
template <typename EnergyFunc>
inline void optimise_slater_exponents_h2o(
    const std::vector<Atom>& atoms,
    EnergyFunc&& eval_E_from_L)
{
    auto& L = global_slater_L();
    if (L.a.size() != 3) {
        L.a = {7.70, 1.05, 1.05};
        L.enforce_cusp = true;
    }

    auto obj = [&](double aO, double aH) -> double {
        if (aO < 6.8 || aO > 9.0 || aH < 0.95 || aH > 1.50) return 1e9;
        L.a = {aO, aH, aH};
        L.sync_cusp(atoms);
        return eval_E_from_L();
    };

    double aO = L.a[0], aH = L.a[1];
    double E_best = obj(aO, aH);
    double step_O = 0.50, step_H = 0.15;

    for (int cyc = 0; cyc < 12; ++cyc) {
        bool improved = false;
        for (double sO : {-step_O, step_O}) {
            double E_try = obj(aO + sO, aH);
            if (E_try < E_best - 1e-7) { aO += sO; E_best = E_try; improved = true; }
        }
        for (double sH : {-step_H, step_H}) {
            double E_try = obj(aO, aH + sH);
            if (E_try < E_best - 1e-7) { aH += sH; E_best = E_try; improved = true; }
        }
        if (!improved) {
            step_O *= 0.5;
            step_H *= 0.5;
        }
    }
    L.a = {aO, aH, aH};
    L.sync_cusp(atoms);
}

} // namespace hall_tc

