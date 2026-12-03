#pragma once
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include "integrals.hpp"

namespace hall_tc {

enum class LType { None, Geminal, Slater1B, Hybrid };

struct FloatingShell { std::string type; Eigen::Vector3d center; std::vector<Primitive> prims; };
struct SimulationConfig {
    std::string molecule_name = "H2O_321G";
    std::string basis_set     = "3-21G";
    bool optimize_geom        = true;
    double grad_tol           = 1e-4;
    int max_geom_steps        = 20;
    double geom_step_alpha    = 0.25;
    LType l_type              = LType::Slater1B;
    int macro_cycles          = 4;
    bool optimize_L           = true;
    bool slater_cusp          = true;
    std::vector<double> geminal_gammas = {0.35, 1.50, 5.50};
    std::vector<double> geminal_coeffs = {-0.25, -0.12, -0.04};
    std::vector<double> slater_a;
    bool optimize_basis = false; int basis_opt_cycles = 6;
    std::vector<FloatingShell> floating_shells;
    std::vector<Atom> atoms;
};

inline std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

inline SimulationConfig load_config(const std::string& filename) {
    SimulationConfig cfg;
    std::ifstream in(filename);
    if (!in) {
        cfg.atoms = {{8, {0.0, 0.0, 0.0}}, {1, {0.0, 1.43, 1.11}}, {1, {0.0, -1.43, 1.11}}};
        cfg.slater_a = {7.70, 1.15, 1.15};
        return cfg;
    }
    std::string line; bool in_atoms = false, in_shells = false;
    while (std::getline(in, line)) {
        size_t c = line.find('#'); if (c != std::string::npos) line = line.substr(0, c);
        line = trim(line); if (line.empty()) continue;
        if (line == "begin_atoms")  { in_atoms = true;  in_shells = false; continue; }
        if (line == "end_atoms")    { in_atoms = false; continue; }
        if (line == "begin_shells") { in_shells = true; in_atoms = false;  continue; }
        if (line == "end_shells")   { in_shells = false; continue; }
        if (in_shells) {
            std::istringstream iss(line); std::string st; double x, y, z, a, d;
            if (iss >> st >> x >> y >> z) {
                FloatingShell sh{st, Eigen::Vector3d(x, y, z), {}};
                while (iss >> a >> d) sh.prims.push_back({a, d});
                if (!sh.prims.empty()) cfg.floating_shells.push_back(std::move(sh));
            }
            continue;
        }
        if (in_atoms) {
            std::istringstream iss(line); int Z; double x, y, z, a = -1.0;
            if (iss >> Z >> x >> y >> z) {
                cfg.atoms.push_back({Z, Eigen::Vector3d(x, y, z)});
                cfg.slater_a.push_back((iss >> a && a > 0.0) ? a : ((Z == 1) ? 1.15 : std::max(1.5, Z - 0.30)));
            }
            continue;
        }
        size_t eq = line.find('='); if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
        if (k == "molecule_name") cfg.molecule_name = v;
        else if (k == "basis_set") cfg.basis_set = v;
        else if (k == "optimize_geom") cfg.optimize_geom = (v == "true" || v == "1");
        else if (k == "grad_tol") cfg.grad_tol = std::stod(v);
        else if (k == "max_geom_steps") cfg.max_geom_steps = std::stoi(v);
        else if (k == "geom_step_alpha") cfg.geom_step_alpha = std::stod(v);
        else if (k == "macro_cycles") cfg.macro_cycles = std::stoi(v);
        else if (k == "optimize_L") cfg.optimize_L = (v == "true" || v == "1");
        else if (k == "slater_cusp") cfg.slater_cusp = (v == "true" || v == "1");
        else if (k == "optimize_basis") cfg.optimize_basis = (v == "true" || v == "1");
        else if (k == "basis_opt_cycles") cfg.basis_opt_cycles = std::stoi(v);
        else if (k == "L_type") {
            if (v == "none" || v == "rhf") cfg.l_type = LType::None;
            else if (v == "geminal") cfg.l_type = LType::Geminal;
            else if (v == "slater_1b") cfg.l_type = LType::Slater1B;
            else if (v == "hybrid") cfg.l_type = LType::Hybrid;
        } else if (k == "geminal_gammas") {
            cfg.geminal_gammas.clear(); std::istringstream iss(v); double x; while (iss >> x) cfg.geminal_gammas.push_back(x);
        } else if (k == "geminal_coeffs") {
            cfg.geminal_coeffs.clear(); std::istringstream iss(v); double x; while (iss >> x) cfg.geminal_coeffs.push_back(x);
        }
    }
    return cfg;
}
} // namespace hall_tc
