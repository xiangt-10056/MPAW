#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace dcreg
{
struct Options
{
    double detection_threshold = 20.0;
    double target_condition = 30.0;
    double relative_tolerance = 1e-10;
    int max_iterations = 80;
};

struct Spectrum
{
    Eigen::Vector3d values = Eigen::Vector3d::Zero();
    Eigen::Matrix3d vectors = Eigen::Matrix3d::Identity();
    Eigen::Vector3d axis_participation = Eigen::Vector3d::Zero();
    double minimum_ratio = 0.0;
    int weak_modes = 0;
};

struct Report
{
    bool valid = false;
    bool active = false;
    bool fallback = false;
    int iterations = 0;
    double relative_residual = 0.0;
    Spectrum translation;
    Spectrum rotation;
};

inline bool validOptions(const Options &options)
{
    return std::isfinite(options.detection_threshold) && options.detection_threshold > 1.0 &&
        std::isfinite(options.target_condition) && options.target_condition > 1.0 &&
        std::isfinite(options.relative_tolerance) && options.relative_tolerance > 0.0 &&
        options.relative_tolerance < 1.0 && options.max_iterations > 0;
}

inline Eigen::Matrix3d symmetric(const Eigen::Matrix3d &matrix)
{
    return (0.5 * (matrix + matrix.transpose())).eval();
}

inline bool psdInverse(const Eigen::Matrix3d &matrix, Eigen::Matrix3d &inverse)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(symmetric(matrix));
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return false;
    const double scale = solver.eigenvalues().cwiseAbs().maxCoeff();
    const double tolerance = scale * 1e-12;
    if (solver.eigenvalues().minCoeff() < -tolerance) return false;
    Eigen::Vector3d reciprocals = Eigen::Vector3d::Zero();
    for (int axis = 0; axis < 3; ++axis)
        if (solver.eigenvalues()(axis) > tolerance)
            reciprocals(axis) = 1.0 / solver.eigenvalues()(axis);
    inverse = solver.eigenvectors() * reciprocals.asDiagonal() * solver.eigenvectors().transpose();
    return inverse.allFinite();
}

inline bool characterize(const Eigen::Matrix3d &schur, double parent_scale,
                         const Options &options, Spectrum &spectrum)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(symmetric(schur));
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return false;
    if (solver.eigenvalues().minCoeff() < -parent_scale * 1e-10) return false;
    spectrum.values = solver.eigenvalues().cwiseMax(0.0);
    spectrum.vectors = solver.eigenvectors();
    const double largest = spectrum.values(2);
    if (largest <= parent_scale * 1e-12)
    {
        spectrum.values.setZero();
        spectrum.weak_modes = 3;
        spectrum.axis_participation.setOnes();
        return true;
    }
    spectrum.minimum_ratio = spectrum.values(0) / largest;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (spectrum.values(axis) / largest < 1.0 / options.detection_threshold)
        {
            ++spectrum.weak_modes;
            spectrum.axis_participation += spectrum.vectors.col(axis).array().square().matrix();
        }
    }
    return true;
}

inline Report analyze(const Eigen::MatrixXd &pose_hessian, const Options &options)
{
    Report report;
    if (!validOptions(options) || pose_hessian.rows() != 6 || pose_hessian.cols() != 6 ||
        !pose_hessian.allFinite()) return report;
    if ((pose_hessian - pose_hessian.transpose()).norm() > 1e-10 * pose_hessian.norm()) return report;
    const Eigen::Matrix3d translation = pose_hessian.topLeftCorner<3, 3>();
    const Eigen::Matrix3d rotation = pose_hessian.bottomRightCorner<3, 3>();
    const Eigen::Matrix3d coupling = pose_hessian.topRightCorner<3, 3>();
    Eigen::Matrix3d inverse_translation, inverse_rotation;
    if (!psdInverse(translation, inverse_translation) || !psdInverse(rotation, inverse_rotation)) return report;
    const Eigen::Matrix3d schur_translation = symmetric(translation - coupling * inverse_rotation * coupling.transpose());
    const Eigen::Matrix3d schur_rotation = symmetric(rotation - coupling.transpose() * inverse_translation * coupling);
    report.valid = characterize(schur_translation, translation.norm(), options, report.translation) &&
        characterize(schur_rotation, rotation.norm(), options, report.rotation);
    report.active = report.valid && (report.translation.weak_modes > 0 || report.rotation.weak_modes > 0);
    return report;
}

inline Eigen::Matrix3d clampedInverse(const Spectrum &spectrum, double condition)
{
    const Eigen::Vector3d values = spectrum.values.cwiseMax(spectrum.values(2) / condition);
    return spectrum.vectors * values.cwiseInverse().asDiagonal() * spectrum.vectors.transpose();
}

inline bool solvePcg(const Eigen::MatrixXd &system, const Eigen::MatrixXd &preconditioner,
                     const Eigen::VectorXd &rhs, const Options &options,
                     Eigen::VectorXd &solution, int &iterations)
{
    solution = Eigen::VectorXd::Zero(rhs.size());
    iterations = 0;
    if (rhs.norm() == 0.0) return true;
    Eigen::VectorXd residual = rhs;
    Eigen::VectorXd scaled = preconditioner * residual;
    Eigen::VectorXd direction = scaled;
    double inner = residual.dot(scaled);
    for (int iteration = 0; iteration < options.max_iterations; ++iteration)
    {
        const Eigen::VectorXd product = system * direction;
        const double denominator = direction.dot(product);
        if (!(inner > 0.0) || !std::isfinite(inner) || !(denominator > 0.0) || !std::isfinite(denominator)) return false;
        const double step = inner / denominator;
        solution += step * direction;
        residual -= step * product;
        iterations = iteration + 1;
        if (residual.norm() <= options.relative_tolerance * rhs.norm())
        {
            if ((system * solution - rhs).norm() <= options.relative_tolerance * rhs.norm()) return true;
            residual = rhs - system * solution;
            scaled = preconditioner * residual;
            direction = scaled;
            inner = residual.dot(scaled);
            continue;
        }
        scaled = preconditioner * residual;
        const double next_inner = residual.dot(scaled);
        direction = scaled + (next_inner / inner) * direction;
        inner = next_inner;
    }
    return false;
}

inline Eigen::MatrixXd checkedInverse(const Eigen::MatrixXd &system,
                                     const Eigen::MatrixXd &pose_hessian,
                                     const Options &options, Report &report)
{
    report = analyze(pose_hessian, options);
    if (!report.valid || !system.allFinite() || (system.diagonal().array() <= 0.0).any())
        return system.inverse().eval();
    const Eigen::VectorXd scaling = system.diagonal().array().sqrt().inverse().matrix();
    Eigen::MatrixXd normalized = scaling.asDiagonal() * system * scaling.asDiagonal();
    normalized = (0.5 * (normalized + normalized.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(normalized);
    if (solver.info() != Eigen::Success || solver.eigenvalues().minCoeff() <= 0.0)
    {
        report.fallback = true;
        return system.inverse().eval();
    }
    const double largest = solver.eigenvalues().maxCoeff();
    report.active = report.active || largest / solver.eigenvalues().minCoeff() > options.detection_threshold;
    if (!report.active) return system.inverse().eval();
    const Eigen::VectorXd clamped = solver.eigenvalues().cwiseMax(largest / options.target_condition);
    const Eigen::MatrixXd transform = solver.eigenvectors() * clamped.array().sqrt().inverse().matrix().asDiagonal();
    Eigen::MatrixXd conditioned = transform.transpose() * normalized * transform;
    conditioned = (0.5 * (conditioned + conditioned.transpose())).eval();
    Eigen::LLT<Eigen::MatrixXd> factorized(conditioned);
    const Eigen::MatrixXd mapped = scaling.asDiagonal() * transform;
    Eigen::MatrixXd inverse = Eigen::MatrixXd::Zero(system.rows(), system.cols());
    bool success = factorized.info() == Eigen::Success;
    if (success)
    {
        inverse = mapped * factorized.solve(mapped.transpose());
        report.iterations = 1;
    }
    if (success)
    {
        inverse = (0.5 * (inverse + inverse.transpose())).eval();
        report.relative_residual = (system * inverse - Eigen::MatrixXd::Identity(system.rows(), system.cols())).norm() /
            std::sqrt(static_cast<double>(system.rows()));
        Eigen::LLT<Eigen::MatrixXd> factor(inverse);
        success = inverse.allFinite() && report.relative_residual <= options.relative_tolerance * 10.0 &&
            factor.info() == Eigen::Success;
    }
    if (!success)
    {
        report.fallback = true;
        inverse = system.inverse();
        report.relative_residual = (system * inverse - Eigen::MatrixXd::Identity(system.rows(), system.cols())).norm() /
            std::sqrt(static_cast<double>(system.rows()));
    }
    return inverse;
}
}
