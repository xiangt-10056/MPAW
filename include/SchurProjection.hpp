#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace schur_projection
{
struct Report
{
    bool valid = false;
    int weak_modes = 0;
    double minimum_ratio = 0.0;
    double minimum_weight = 1.0;
    double rotation_change = 0.0;
};

inline Report apply(Eigen::MatrixXd &jacobian, Eigen::VectorXd &residual,
                    double threshold, double minimum_weight)
{
    Report report;
    if (jacobian.rows() < 6 || jacobian.cols() < 6 || residual.size() != jacobian.rows() ||
        !jacobian.allFinite() || !residual.allFinite() || !std::isfinite(threshold) ||
        threshold <= 0.0 || threshold >= 1.0 || !std::isfinite(minimum_weight) ||
        minimum_weight <= 0.0 || minimum_weight > 1.0) return report;
    const Eigen::MatrixXd rotation = jacobian.middleCols(3, 3);
    const Eigen::Matrix3d rotation_information = rotation.transpose() * rotation;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rotation_solver(rotation_information);
    if (rotation_solver.info() != Eigen::Success) return report;
    Eigen::Vector3d inverse = Eigen::Vector3d::Zero();
    const double rotation_scale = rotation_solver.eigenvalues().maxCoeff();
    for (int axis = 0; axis < 3; ++axis)
        if (rotation_solver.eigenvalues()(axis) > rotation_scale * 1e-12)
            inverse(axis) = 1.0 / rotation_solver.eigenvalues()(axis);
    const Eigen::Matrix3d inverse_rotation = rotation_solver.eigenvectors() * inverse.asDiagonal() *
        rotation_solver.eigenvectors().transpose();
    const Eigen::MatrixXd independent = jacobian.leftCols(3) - rotation * inverse_rotation *
        (rotation.transpose() * jacobian.leftCols(3));
    const Eigen::Matrix3d schur = independent.transpose() * independent;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(schur);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return report;
    report.valid = true;
    const double largest = solver.eigenvalues().maxCoeff();
    if (largest <= 0.0) return report;
    report.minimum_ratio = std::max(0.0, solver.eigenvalues()(0)) / largest;
    Eigen::MatrixXd filtered = jacobian;
    Eigen::VectorXd filtered_residual = residual;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double value = solver.eigenvalues()(axis);
        if (value / largest >= threshold || value <= largest * 1e-12) continue;
        const Eigen::VectorXd direction = independent * solver.eigenvectors().col(axis) / std::sqrt(value);
        if (std::abs(direction.squaredNorm() - 1.0) > 1e-6 ||
            (direction.transpose() * rotation).norm() > 1e-8 * std::max(1.0, rotation.norm())) return Report();
        const double weight = std::max(minimum_weight, value / (largest * threshold));
        const double attenuation = 1.0 - std::sqrt(weight);
        filtered.noalias() -= attenuation * direction * (direction.transpose() * jacobian);
        filtered_residual.noalias() -= attenuation * direction * direction.dot(residual);
        ++report.weak_modes;
        report.minimum_weight = std::min(report.minimum_weight, weight);
    }
    report.rotation_change = (filtered.middleCols(3, 3) - rotation).norm() / std::max(1.0, rotation.norm());
    if (!filtered.allFinite() || !filtered_residual.allFinite() || report.rotation_change > 1e-8) return Report();
    jacobian.swap(filtered);
    residual.swap(filtered_residual);
    return report;
}
}
