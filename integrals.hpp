#pragma once
#include <vector>
#include <array>
#include <Eigen/Dense>

struct Atom {
    int Z;
    Eigen::Vector3d pos;
};

struct Primitive {
    double alpha;
    double coeff;
};

struct BasisFunction {
    Eigen::Vector3d center;
    std::array<int, 3> ang;
    std::vector<Primitive> prims;
    void normalize();
};

double boys(int m, double T);
double E_coeff(int i, int j, int t, double Qx, double a, double b);

double prim_overlap(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb);

double prim_kinetic(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb);

double prim_nuclear(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                    double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
                    const Eigen::Vector3d& C);

double prim_eri(double a, const Eigen::Vector3d& A, const std::array<int, 3>& la,
                double b, const Eigen::Vector3d& B, const std::array<int, 3>& lb,
                double c, const Eigen::Vector3d& C, const std::array<int, 3>& lc,
                double d, const Eigen::Vector3d& D, const std::array<int, 3>& ld);

