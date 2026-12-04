#pragma once
#include "integrals.hpp"
#include <vector>
struct FullGeminalPairTensors {
    int N;
    std::vector<double> S_gem;
    std::vector<double> R2_gem;
    std::vector<double> H0_gem;
    std::vector<double> ERI_gem;
};

FullGeminalPairTensors build_full_pair_tensors(
    const std::vector<BasisFunction>& basis,
    const std::vector<Atom>& atoms,
    double gamma);


struct GeminalTerm {
    double gamma;
    double coeff;
};

struct GeminalTensors {
    int N;
    std::vector<double> S_gem;
    std::vector<double> R2_gem;
    std::vector<double> D1_gem;
};

double prim_geminal_overlap(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma);

double prim_geminal_r2(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma);

double prim_geminal_drift(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma);

GeminalTensors build_geminal_tensors(const std::vector<BasisFunction>& basis, double gamma);

// Geminal-weighted 1-electron core integral:
// < a(1) b(2) | (h1(1) + h1(2)) * exp(-gamma r12^2) | c(1) d(2) >
double prim_geminal_hcore(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma, const std::vector<Atom>& atoms);

// Geminal-weighted electron repulsion:
// < a(1) b(2) | exp(-gamma r12^2) / r12 | c(1) d(2) >
double prim_geminal_eri(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma);
Eigen::Vector3d prim_geminal_gradf(
    double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
    double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
    double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld,
    double gamma);

