#pragma once
#include <vector>
#include <array>
#include <cmath>
#include "slater_onebody_tc.hpp"

namespace hall_tc {

// Compact 50-point Lebedev-Laikov angular quadrature (exact up to l = 11)
struct AngularPoint {
    double x, y, z, w;
};

inline std::vector<AngularPoint> get_lebedev_50() {
    std::vector<AngularPoint> pts;
    const double w1 = 0.01269841269841270; // 6 octahedral
    const double w2 = 0.02257495590828924; // 12 edge
    const double w3 = 0.02109375000000000; // 8 vertex
    const double w4 = 0.02017333553791887; // 24 general (a, a, b)

    // 6 octahedral (±1, 0, 0)
    const double s[2] = {1.0, -1.0};
    for (double sx : s) {
        pts.push_back({sx, 0.0, 0.0, w1});
        pts.push_back({0.0, sx, 0.0, w1});
        pts.push_back({0.0, 0.0, sx, w1});
    }

    // 12 edge (±1/sqrt(2), ±1/sqrt(2), 0)
    const double c2 = 1.0 / std::sqrt(2.0);
    for (double sx : s) {
        for (double sy : s) {
            pts.push_back({sx * c2, sy * c2, 0.0, w2});
            pts.push_back({sx * c2, 0.0, sy * c2, w2});
            pts.push_back({0.0, sx * c2, sy * c2, w2});
        }
    }

    // 8 vertex (±1/sqrt(3), ±1/sqrt(3), ±1/sqrt(3))
    const double c3 = 1.0 / std::sqrt(3.0);
    for (double sx : s)
        for (double sy : s)
            for (double sz : s)
                pts.push_back({sx * c3, sy * c3, sz * c3, w3});

    // 24 general (±a, ±a, ±b) permutations
    const double a = 0.3015113445777636;
    const double b = 0.9045340337332909;
    for (double sx : s) {
        for (double sy : s) {
            for (double sz : s) {
                pts.push_back({sx * a, sy * a, sz * b, w4});
                pts.push_back({sx * a, sy * b, sz * a, w4});
                pts.push_back({sx * b, sy * a, sz * a, w4});
            }
        }
    }
    return pts; // Sum of weights = 1.0 (multiply by 4*pi below)
}

// Becke smoothing polynomial f_3(mu)
inline double becke_step(double mu) {
    for (int k = 0; k < 3; ++k) {
        mu = 1.5 * mu - 0.5 * mu * mu * mu;
    }
    return 0.5 * (1.0 - mu);
}

inline double becke_weight(size_t target_atom, const std::array<double, 3>& r, const std::vector<Atom>& atoms) {
    const size_t natoms = atoms.size();
    if (natoms == 1) return 1.0;

    std::vector<double> dist(natoms);
    for (size_t A = 0; A < natoms; ++A) {
        double dx = r[0] - atoms[A].R[0];
        double dy = r[1] - atoms[A].R[1];
        double dz = r[2] - atoms[A].R[2];
        dist[A] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    std::vector<double> P(natoms, 1.0);
    for (size_t A = 0; A < natoms; ++A) {
        for (size_t B = 0; B < natoms; ++B) {
            if (A == B) continue;
            double dx = atoms[A].R[0] - atoms[B].R[0];
            double dy = atoms[A].R[1] - atoms[B].R[1];
            double dz = atoms[A].R[2] - atoms[B].R[2];
            double RAB = std::sqrt(dx * dx + dy * dy + dz * dz);
            double mu = (dist[A] - dist[B]) / RAB;
            P[A] *= becke_step(mu);
        }
    }

    double sumP = 0.0;
    for (double p : P) sumP += p;
    return (sumP > 1e-30) ? (P[target_atom] / sumP) : 0.0;
}

// Build molecular Becke-Euler-Maclaurin grid (default: 60 radial x 50 Lebedev per atom)
inline std::vector<GridPoint> generate_molecular_grid(
    const std::vector<Atom>& atoms,
    int n_radial = 60)
{
    const auto ang_pts = get_lebedev_50();
    const double four_pi = 4.0 * M_PI;
    std::vector<GridPoint> grid;
    grid.reserve(atoms.size() * n_radial * ang_pts.size());

    for (size_t A = 0; A < atoms.size(); ++A) {
        // Bragg-Slater scaling radius (Bohr)
        double R_scale = (atoms[A].Z == 1) ? 0.65 : 1.15;

        for (int i = 1; i <= n_radial; ++i) {
            double q = static_cast<double>(i) / (n_radial + 1.0);
            double one_minus_q = 1.0 - q;
            // Murray-Handy-Laming Euler-Maclaurin radial mapping
            double r_rad = R_scale * (q * q) / (one_minus_q * one_minus_q);
            double dr_dq = 2.0 * R_scale * q / (one_minus_q * one_minus_q * one_minus_q);
            double w_rad = (r_rad * r_rad * dr_dq) / (n_radial + 1.0);

            for (const auto& ap : ang_pts) {
                std::array<double, 3> r = {
                    atoms[A].R[0] + r_rad * ap.x,
                    atoms[A].R[1] + r_rad * ap.y,
                    atoms[A].R[2] + r_rad * ap.z
                };
                double w_becke = becke_weight(A, r, atoms);
                double w_tot = w_becke * w_rad * four_pi * ap.w;
                if (w_tot > 1e-16) {
                    grid.push_back({r, w_tot});
                }
            }
        }
    }
    return grid;
}

} // namespace hall_tc

