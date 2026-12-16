#pragma once

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <vector>

namespace direction_soft
{
struct Result
{
    bool valid = false;
    double minimum_ratio = 0.0;
    int weak_modes = 0;
    std::vector<double> weights;
};

inline Result compute(const Eigen::MatrixXd &jacobian, double threshold = 0.05,
                      double minimum_weight = 0.5)
{
    Result result;
    if (jacobian.rows() < 6 || jacobian.cols() < 6 || !(threshold > 0.0) ||
        minimum_weight <= 0.0 || minimum_weight > 1.0) return result;
    const Eigen::MatrixXd pose = jacobian.leftCols(6);
    const Eigen::Matrix<double, 6, 6> hessian = pose.transpose() * pose;
    const Eigen::Matrix3d translation = hessian.topLeftCorner<3,3>();
    const Eigen::Matrix3d coupling = hessian.topRightCorner<3,3>();
    Eigen::Matrix3d rotation = hessian.bottomRightCorner<3,3>();
    rotation.diagonal().array() += std::max(1e-12, rotation.trace() * 1e-10);
    Eigen::LDLT<Eigen::Matrix3d> factor(rotation);
    if (factor.info() != Eigen::Success) return result;
    Eigen::Matrix3d schur = translation - coupling * factor.solve(coupling.transpose());
    schur = 0.5 * (schur + schur.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(schur);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return result;
    const double largest = std::max(1e-15, solver.eigenvalues().maxCoeff());
    result.minimum_ratio = std::max(0.0, solver.eigenvalues().minCoeff() / largest);
    Eigen::Vector3d weakness;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double ratio = std::max(0.0, solver.eigenvalues()(axis) / largest);
        weakness(axis) = std::max(0.0, std::min(1.0, (threshold - ratio) / threshold));
        if (weakness(axis) > 0.0) ++result.weak_modes;
    }
    result.weights.resize(jacobian.rows(), 1.0);
    for (Eigen::Index row = 0; row < jacobian.rows(); ++row)
    {
        Eigen::Vector3d direction = jacobian.block<1,3>(row,0).transpose();
        const double norm = direction.norm();
        if (!(norm > 1e-12)) continue;
        direction /= norm;
        double weak_projection = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const double projection = direction.dot(solver.eigenvectors().col(axis));
            weak_projection += weakness(axis) * projection * projection;
        }
        result.weights[row] = std::max(minimum_weight, 1.0 - (1.0 - minimum_weight) * weak_projection);
    }
    result.valid = true;
    return result;
}
}
