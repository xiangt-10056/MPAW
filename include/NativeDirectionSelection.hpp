#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace native_direction
{
struct Information
{
    bool valid = false;
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    Eigen::Vector3d rotation = Eigen::Vector3d::Zero();
    Eigen::Vector3d weak_direction = Eigen::Vector3d::UnitX();
    Eigen::Matrix3d translation_schur = Eigen::Matrix3d::Zero();
    int translation_rank = 0;
};

inline Eigen::Matrix3d pseudoInverse(const Eigen::Matrix3d &matrix)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(matrix);
    Eigen::Vector3d inverse = Eigen::Vector3d::Zero();
    const double scale = solver.eigenvalues().cwiseAbs().maxCoeff();
    for (int axis = 0; axis < 3; ++axis)
        if (solver.eigenvalues()(axis) > scale * 1e-12)
            inverse(axis) = 1.0 / solver.eigenvalues()(axis);
    return solver.eigenvectors() * inverse.asDiagonal() * solver.eigenvectors().transpose();
}

inline Information characterize(const Eigen::MatrixXd &jacobian)
{
    Information report;
    if (jacobian.cols() < 6 || jacobian.rows() == 0 || !jacobian.allFinite()) return report;
    const Eigen::Matrix<double, 6, 6> information = jacobian.leftCols(6).transpose() * jacobian.leftCols(6);
    const Eigen::Matrix3d translation = information.topLeftCorner<3, 3>();
    const Eigen::Matrix3d rotation = information.bottomRightCorner<3, 3>();
    const Eigen::Matrix3d coupling = information.topRightCorner<3, 3>();
    Eigen::Matrix3d schur = translation - coupling * pseudoInverse(rotation) * coupling.transpose();
    schur = (0.5 * (schur + schur.transpose())).eval();
    Eigen::Matrix3d rotation_schur = rotation - coupling.transpose() * pseudoInverse(translation) * coupling;
    rotation_schur = (0.5 * (rotation_schur + rotation_schur.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(schur), rotation_solver(rotation_schur);
    if (solver.info() != Eigen::Success || rotation_solver.info() != Eigen::Success) return report;
    if (solver.eigenvalues().minCoeff() < -1e-9 * std::max(1.0, translation.norm())) return report;
    report.translation = solver.eigenvalues().cwiseMax(0.0);
    report.rotation = rotation_solver.eigenvalues().cwiseMax(0.0);
    report.translation_schur = schur;
    report.weak_direction = solver.eigenvectors().col(0);
    const double tolerance = translation.norm() * 1e-9;
    report.translation_rank = (report.translation.array() > tolerance).count();
    report.valid = report.translation.allFinite() && report.rotation.allFinite();
    return report;
}

inline Eigen::MatrixXd subset(const Eigen::MatrixXd &matrix, const std::vector<int> &indices)
{
    Eigen::MatrixXd selected(indices.size(), matrix.cols());
    for (std::size_t row = 0; row < indices.size(); ++row) selected.row(row) = matrix.row(indices[row]);
    return selected;
}

inline std::vector<int> select(const Eigen::MatrixXd &jacobian, int budget)
{
    std::vector<int> selected;
    if (jacobian.cols() < 6 || !jacobian.allFinite() || budget <= 0) return selected;
    const int target = std::min(budget, static_cast<int>(jacobian.rows()));
    selected.reserve(target);
    if (target == jacobian.rows())
    {
        for (int row = 0; row < target; ++row) selected.push_back(row);
        return selected;
    }
    if (target == 0) return selected;
    Eigen::MatrixXd scaled = jacobian.leftCols(6);
    const double rotation_scale = scaled.rightCols(3).norm();
    const double translation_scale = scaled.leftCols(3).norm();
    if (rotation_scale > 0.0 && translation_scale > 0.0)
        scaled.rightCols(3) *= translation_scale / rotation_scale;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(scaled.transpose() * scaled);
    if (solver.info() != Eigen::Success) return selected;
    const double largest = solver.eigenvalues().maxCoeff();
    if (!(largest > 0.0))
    {
        for (int row = 0; row < target; ++row) selected.push_back(row * jacobian.rows() / target);
        return selected;
    }
    const Eigen::Matrix<double, 6, 1> inverse_scales =
        solver.eigenvalues().cwiseMax(largest * 1e-9).array().sqrt().inverse().matrix();
    const Eigen::MatrixXd features = scaled * solver.eigenvectors() * inverse_scales.asDiagonal();
    Eigen::Matrix<double, 6, 6> inverse = Eigen::Matrix<double, 6, 6>::Identity() *
        (1000.0 * jacobian.rows() / target);
    Eigen::VectorXd gains = (features * inverse).cwiseProduct(features).rowwise().sum();
    std::vector<unsigned char> used(jacobian.rows(), 0);
    for (int step = 0; step < target; ++step)
    {
        if (step > 0 && step % 32 == 0)
            gains = (features * inverse).cwiseProduct(features).rowwise().sum();
        int best = -1;
        double maximum = -std::numeric_limits<double>::infinity();
        for (int row = 0; row < jacobian.rows(); ++row)
            if (!used[row] && gains(row) > maximum) { maximum = gains(row); best = row; }
        if (best < 0) return std::vector<int>();
        selected.push_back(best);
        used[best] = 1;
        const Eigen::Matrix<double, 6, 1> projection = inverse * features.row(best).transpose();
        const double denominator = 1.0 + features.row(best).dot(projection);
        if (!(denominator > 0.0) || !std::isfinite(denominator)) return std::vector<int>();
        const Eigen::VectorXd products = features * projection;
        gains.array() -= products.array().square() / denominator;
        inverse.noalias() -= projection * projection.transpose() / denominator;
        inverse = (0.5 * (inverse + inverse.transpose())).eval();
    }
    return selected;
}
}
