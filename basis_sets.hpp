#pragma once
#include <vector>
#include <string>
#include <stdexcept>
#include "integrals.hpp"

namespace hall_tc {

inline std::vector<BasisFunction> build_basis(
    const std::vector<Atom>& atoms, const std::string& basis_name, std::vector<int>& atom_map)
{
    std::vector<BasisFunction> basis;
    atom_map.clear();
    auto add_shell = [&](int idx, const Eigen::Vector3d& pos,
                         const std::vector<std::array<int,3>>& angs,
                         const std::vector<Primitive>& prims) {
        for (const auto& ang : angs) {
            BasisFunction bf{pos, ang, prims}; bf.normalize();
            basis.push_back(bf); atom_map.push_back(idx);
        }
    };
    const std::vector<std::array<int,3>> S = {{0,0,0}}, P = {{1,0,0}, {0,1,0}, {0,0,1}};
    for (int idx = 0; idx < static_cast<int>(atoms.size()); ++idx) {
        int Z = atoms[idx].Z; const auto& R = atoms[idx].pos;
        if (basis_name == "STO-3G") {
            if (Z == 1) add_shell(idx, R, S, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}});
            else if (Z == 2) add_shell(idx, R, S, {{6.36242139, 0.15432897}, {1.15892300, 0.53532814}, {0.31364979, 0.44463454}});
            else if (Z >= 3 && Z <= 9) {
                static const double z1[] = {0,1.24,1.69,2.69,3.68,4.68,5.67,6.67,7.66,8.65};
                static const double z2[] = {0,0,0,0.75,1.10,1.45,1.72,1.95,2.25,2.55};
                double s1 = z1[Z]*z1[Z], s2 = z2[Z]*z2[Z];
                add_shell(idx, R, S, {{2.22766*s1,0.154329},{0.405771*s1,0.535328},{0.109818*s1,0.444635}});
                add_shell(idx, R, S, {{0.994203*s2,-0.0999672},{0.231031*s2,0.399513},{0.0751386*s2,0.700115}});
                add_shell(idx, R, P, {{0.994203*s2,0.155916},{0.231031*s2,0.607684},{0.0751386*s2,0.391957}});
            }
        } else {
            if (Z == 1) {
                add_shell(idx, R, S, {{5.4471780, 0.1562850}, {0.8245470, 0.9046910}});
                add_shell(idx, R, S, {{0.1831920, 1.0}});
            } else if (Z == 6) {
                add_shell(idx, R, S, {{172.25600, 0.0617669}, {25.910900, 0.3587940}, {5.5333500, 0.7007130}});
                add_shell(idx, R, S, {{3.6649800, -0.3958970}, {0.7705450, 1.2158400}});
                add_shell(idx, R, S, {{0.1958570, 1.0}});
                add_shell(idx, R, P, {{3.6649800, 0.2364600}, {0.7705450, 0.8606190}});
                add_shell(idx, R, P, {{0.1958570, 1.0}});
            } else if (Z == 7) {
                add_shell(idx, R, S, {{242.76600, 0.0598657}, {36.485100, 0.3529550}, {7.8144900, 0.7065130}});
                add_shell(idx, R, S, {{5.4252200, -0.4133010}, {1.1491500, 1.2244200}});
                add_shell(idx, R, S, {{0.2832050, 1.0}});
                add_shell(idx, R, P, {{5.4252200, 0.2379720}, {1.1491500, 0.8589530}});
                add_shell(idx, R, P, {{0.2832050, 1.0}});
            } else if (Z == 8) {
                add_shell(idx, R, S, {{322.03700, 0.0592394}, {48.430800, 0.3515000}, {10.420600, 0.7076580}});
                add_shell(idx, R, S, {{7.4029400, -0.4044530}, {1.5762000, 1.2215600}});
                add_shell(idx, R, S, {{0.3736840, 1.0}});
                add_shell(idx, R, P, {{7.4029400, 0.2445860}, {1.5762000, 0.8539550}});
                add_shell(idx, R, P, {{0.3736840, 1.0}});
            } else if (Z == 9) {
                add_shell(idx, R, S, {{417.35100, 0.0587303}, {62.745800, 0.3497860}, {13.524000, 0.7088820}});
                add_shell(idx, R, S, {{9.9395400, -0.4020320}, {2.1260400, 1.2192200}});
                add_shell(idx, R, S, {{0.4941930, 1.0}});
                add_shell(idx, R, P, {{9.9395400, 0.2535200}, {2.1260400, 0.8482160}});
                add_shell(idx, R, P, {{0.4941930, 1.0}});
            }
        }
    }
    return basis;
}
} // namespace hall_tc
