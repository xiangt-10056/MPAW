#include "ObservabilityAnalyzer.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iomanip>

namespace
{
void canonicalize(Eigen::Vector3d &direction)
{
    Eigen::Index largest;
    direction.cwiseAbs().maxCoeff(&largest);
    if (direction[largest] < 0.0) direction = -direction;
}
}

void ObservabilityAnalyzer::reset(int iteration)
{
    result = ObservabilityResult();
    result.iteration = iteration;
}

void ObservabilityAnalyzer::computePreObservability(const Eigen::Matrix3d &normal_sum, int count)
{
    result.count = count;
    result.status = "insufficient_points";
    if (count < 3) return;
    if (!normal_sum.allFinite()) { result.status = "nonfinite_normals"; return; }
    Eigen::Matrix3d geometry = normal_sum / count;
    if (geometry.trace() <= 1e-12) { result.status = "zero_geometry"; return; }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(geometry);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    { result.status = "pre_eigen_failure"; return; }
    if (solver.eigenvalues()[0] < -1e-10 * std::max(1.0, geometry.norm()))
    { result.status = "negative_geometry"; return; }
    result.gamma = solver.eigenvalues().cwiseMax(0.0);
    result.pre_normalized = result.gamma / (result.gamma.sum() + 1e-12);
    result.pre_ratio = result.gamma[0] / (result.gamma[2] + 1e-12);
    result.pre_direction = solver.eigenvectors().col(0);
    canonicalize(result.pre_direction);
    result.pre_valid = true;
    result.status = "post_not_computed";
    result.geometry = geometry;
    result.pre_basis = solver.eigenvectors();
}

void ObservabilityAnalyzer::computePostObservability(const Eigen::MatrixXd &jacobian)
{
    if (!result.pre_valid) return;
    if (jacobian.rows() != result.count || jacobian.cols() < 6 || !jacobian.allFinite())
    { result.status = "invalid_jacobian"; return; }
    const Eigen::MatrixXd translation = jacobian.leftCols(3);
    const Eigen::MatrixXd rotation = jacobian.middleCols(3, 3);
    const Eigen::Matrix3d rotation_information = rotation.transpose() * rotation;
    const Eigen::Matrix3d coupling = rotation.transpose() * translation;
    const Eigen::Matrix3d translation_information = translation.transpose() * translation;
    result.schur_epsilon = 1e-9 * std::max(1.0, rotation_information.norm());
    const Eigen::Matrix3d regularized = rotation_information +
        result.schur_epsilon * Eigen::Matrix3d::Identity();
    Eigen::LDLT<Eigen::Matrix3d> decomposition(regularized);
    if (decomposition.info() != Eigen::Success || !decomposition.isPositive())
    { result.status = "schur_factor_failure"; return; }
    const Eigen::Matrix3d solution = decomposition.solve(coupling);
    result.solve_relative_residual = (regularized * solution - coupling).norm() /
        std::max(1.0, coupling.norm());
    if (decomposition.info() != Eigen::Success || !solution.allFinite() ||
        !std::isfinite(result.solve_relative_residual) || result.solve_relative_residual > 1e-7)
    { result.status = "schur_solve_failure"; return; }
    Eigen::Matrix3d schur = translation_information - coupling.transpose() * solution;
    schur = (0.5 * (schur + schur.transpose())).eval();
    if (!schur.allFinite()) { result.status = "nonfinite_schur"; return; }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(schur);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    { result.status = "post_eigen_failure"; return; }
    result.raw_post_min = solver.eigenvalues()[0];
    if (result.raw_post_min < -1e-10 * std::max(1.0, translation_information.norm()))
    { result.status = "negative_schur"; return; }
    const Eigen::Vector3d eigenvalues = solver.eigenvalues().cwiseMax(0.0);
    if (eigenvalues.sum() <= 1e-12) { result.status = "zero_schur"; return; }
    result.lambda = eigenvalues;
    result.post_normalized = result.lambda / (result.lambda.sum() + 1e-12);
    result.post_ratio = result.lambda[0] / (result.lambda[2] + 1e-12);
    result.post_direction = solver.eigenvectors().col(0);
    canonicalize(result.post_direction);
    result.post_valid = true;
    result.status = result.raw_post_min < 0.0 ? "ok_roundoff_clamped" : "ok";
    result.post_basis = solver.eigenvectors();
    computeCouplingDiagnostics(rotation_information, coupling, translation_information, solution, schur);
}

void ObservabilityAnalyzer::computeCouplingDiagnostics(const Eigen::Matrix3d &rotation_information,
    const Eigen::Matrix3d &rotation_translation, const Eigen::Matrix3d &translation_information,
    const Eigen::Matrix3d &solution, const Eigen::Matrix3d &schur)
{
    result.rotation_information = rotation_information;
    result.rotation_translation = rotation_translation;
    result.translation_information = translation_information;
    result.schur_information = schur;
    const Eigen::Matrix3d raw_coupling = rotation_translation.transpose() * solution;
    result.coupling_matrix = 0.5 * (raw_coupling + raw_coupling.transpose());
    result.trace_translation = translation_information.trace();
    result.trace_coupling = result.coupling_matrix.trace();
    result.trace_schur = schur.trace();
    result.norm_rotation = rotation_information.norm();
    result.norm_rotation_translation = rotation_translation.norm();
    result.norm_translation = translation_information.norm();
    result.norm_coupling = result.coupling_matrix.norm();
    result.normalized_coupling = result.norm_rotation_translation /
        std::sqrt(result.norm_rotation * result.norm_translation + 1e-12);
    result.raw_geometry_relative_error = (translation_information - result.count * result.geometry).norm() /
        std::max(1.0, result.norm_translation);
    result.schur_identity_relative_error = (schur - translation_information + result.coupling_matrix).norm() /
        std::max(1.0, result.norm_translation);
    result.coupling_symmetry_relative_error = (raw_coupling - raw_coupling.transpose()).norm() /
        std::max(1.0, result.norm_coupling);
    result.gap12_pre = (result.gamma[1] - result.gamma[0]) / (result.gamma[2] + 1e-12);
    result.gap23_pre = (result.gamma[2] - result.gamma[1]) / (result.gamma[2] + 1e-12);
    result.gap12_post = (result.lambda[1] - result.lambda[0]) / (result.lambda[2] + 1e-12);
    result.gap23_post = (result.lambda[2] - result.lambda[1]) / (result.lambda[2] + 1e-12);
    result.coupling_on_pre = result.pre_direction.dot(result.coupling_matrix * result.pre_direction);
    result.raw_on_pre = result.pre_direction.dot(translation_information * result.pre_direction);
    result.coupling_ratio_pre = result.coupling_on_pre / (result.raw_on_pre + 1e-12);
    result.coupling_on_post = result.post_direction.dot(result.coupling_matrix * result.post_direction);
    result.raw_on_post = result.post_direction.dot(translation_information * result.post_direction);
    result.coupling_ratio_post = result.coupling_on_post / (result.raw_on_post + 1e-12);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> raw_solver(translation_information);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> coupling_solver(result.coupling_matrix);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rotation_solver(rotation_information);
    if (raw_solver.info() != Eigen::Success || coupling_solver.info() != Eigen::Success ||
        rotation_solver.info() != Eigen::Success || !raw_solver.eigenvalues().allFinite() ||
        !coupling_solver.eigenvalues().allFinite() || !rotation_solver.eigenvalues().allFinite())
    { result.coupling_status = "eigen_failure"; return; }
    if (raw_solver.eigenvalues()[0] < -1e-10 * std::max(1.0, result.norm_translation) ||
        coupling_solver.eigenvalues()[0] < -1e-10 * std::max(1.0, result.norm_coupling) ||
        rotation_solver.eigenvalues()[0] < -1e-10 * std::max(1.0, result.norm_rotation))
    { result.coupling_status = "negative_information"; return; }
    result.mu_translation = raw_solver.eigenvalues().cwiseMax(0.0);
    result.raw_direction = raw_solver.eigenvectors().col(0);
    canonicalize(result.raw_direction);
    result.theta_pre_raw = std::acos(std::max(0.0, std::min(1.0,
        std::abs(result.pre_direction.dot(result.raw_direction))))) * 180.0 / std::acos(-1.0);
    result.coupling_eigenvalues = coupling_solver.eigenvalues().cwiseMax(0.0);
    result.coupling_direction = coupling_solver.eigenvectors().col(2);
    canonicalize(result.coupling_direction);
    result.rotation_eigenvalues = rotation_solver.eigenvalues().cwiseMax(0.0);
    result.rotation_direction_body = rotation_solver.eigenvectors().col(0);
    canonicalize(result.rotation_direction_body);
    result.rotation_ratio = result.rotation_eigenvalues[0] / (result.rotation_eigenvalues[2] + 1e-12);
    if (!result.rotation_world_body.allFinite())
    { result.coupling_status = "missing_rotation_frame"; return; }
    result.rotation_direction_world = result.rotation_world_body * result.rotation_direction_body;
    canonicalize(result.rotation_direction_world);
    result.coupling_valid = true;
    result.coupling_status = "ok";
}

void ObservabilityAnalyzer::computeDirectionConsistency()
{
    if (!result.pre_valid || !result.post_valid) return;
    result.alignment = std::max(0.0, std::min(1.0,
        std::abs(result.pre_direction.dot(result.post_direction))));
    result.theta = std::acos(result.alignment) * 180.0 / std::acos(-1.0);
}

void ObservabilityAnalyzer::setPriorCovariance(const Eigen::MatrixXd &covariance)
{
    prior_covariance = covariance;
}

void ObservabilityAnalyzer::computePosteriorCovariance(const Eigen::MatrixXd &covariance, double measurement_noise)
{
    result.measurement_noise_variance = measurement_noise;
    result.covariance_status = "invalid_covariance";
    if (prior_covariance.rows() != 23 || prior_covariance.cols() != 23 ||
        covariance.rows() != 23 || covariance.cols() != 23 ||
        !prior_covariance.allFinite() || !covariance.allFinite())
    { return; }
    result.full_prior_covariance = prior_covariance;
    result.full_post_covariance = covariance;
    result.prior_full_cov_symmetry_error = (prior_covariance - prior_covariance.transpose()).norm() /
        std::max(1e-30, prior_covariance.norm());
    result.post_full_cov_symmetry_error = (covariance - covariance.transpose()).norm() /
        std::max(1e-30, covariance.norm());
    result.prior_cov_min_diagonal = prior_covariance.diagonal().minCoeff();
    result.post_cov_min_diagonal = covariance.diagonal().minCoeff();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> full_prior_solver(
        (0.5 * (prior_covariance + prior_covariance.transpose())).eval(), Eigen::EigenvaluesOnly);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> full_post_solver(
        (0.5 * (covariance + covariance.transpose())).eval(), Eigen::EigenvaluesOnly);
    if (full_prior_solver.info() != Eigen::Success || full_post_solver.info() != Eigen::Success ||
        !full_prior_solver.eigenvalues().allFinite() || !full_post_solver.eigenvalues().allFinite())
    { result.covariance_status = "full_covariance_eigen_failure"; return; }
    result.prior_full_cov_min_eigenvalue = full_prior_solver.eigenvalues()[0];
    result.post_full_cov_min_eigenvalue = full_post_solver.eigenvalues()[0];
    if (result.prior_cov_min_diagonal <= 0.0 || result.post_cov_min_diagonal <= 0.0)
    { result.covariance_status = "nonpositive_covariance_diagonal"; return; }
    if (result.prior_full_cov_symmetry_error > 1e-8 || result.post_full_cov_symmetry_error > 1e-8)
    { result.covariance_status = "asymmetric_full_covariance"; return; }
    if (result.prior_full_cov_min_eigenvalue < -1e-10 * std::max(1e-12, prior_covariance.norm()) ||
        result.post_full_cov_min_eigenvalue < -1e-10 * std::max(1e-12, covariance.norm()))
    { result.covariance_status = "negative_full_covariance"; return; }
    const Eigen::Matrix3d prior_raw = prior_covariance.block<3, 3>(0, 0);
    const Eigen::Matrix3d post_raw = covariance.block<3, 3>(0, 0);
    result.prior_cov_symmetry_error = (prior_raw - prior_raw.transpose()).norm() /
        std::max(1e-30, prior_raw.norm());
    result.posterior_cov_symmetry_error = (post_raw - post_raw.transpose()).norm() /
        std::max(1e-30, post_raw.norm());
    result.ptt_prior = 0.5 * (prior_raw + prior_raw.transpose());
    result.ptt_post = 0.5 * (post_raw + post_raw.transpose());
    const Eigen::Matrix3d prior_rr = prior_covariance.block<3, 3>(3, 3);
    const Eigen::Matrix3d post_rr = covariance.block<3, 3>(3, 3);
    result.prr_prior = (0.5 * (prior_rr + prior_rr.transpose())).eval();
    result.prr_post = (0.5 * (post_rr + post_rr.transpose())).eval();
    result.prt_prior = prior_covariance.block<3, 3>(3, 0);
    result.prt_post = covariance.block<3, 3>(3, 0);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> prior_solver(result.ptt_prior);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> post_solver(result.ptt_post);
    if (prior_solver.info() != Eigen::Success || post_solver.info() != Eigen::Success ||
        !prior_solver.eigenvalues().allFinite() || !post_solver.eigenvalues().allFinite())
    { result.covariance_status = "covariance_eigen_failure"; return; }
    result.prior_cov_min_eigenvalue = prior_solver.eigenvalues()[0];
    result.posterior_cov_min_eigenvalue = post_solver.eigenvalues()[0];
    const double prior_scale = std::max(1e-12, result.ptt_prior.norm());
    const double post_scale = std::max(1e-12, result.ptt_post.norm());
    if (result.prior_cov_min_eigenvalue < -1e-10 * prior_scale ||
        result.posterior_cov_min_eigenvalue < -1e-10 * post_scale)
    { result.covariance_status = "negative_covariance"; return; }
    result.sigma_prior = prior_solver.eigenvalues().cwiseMax(0.0);
    result.sigma_post = post_solver.eigenvalues().cwiseMax(0.0);
    result.prior_basis = prior_solver.eigenvectors();
    result.posterior_basis = post_solver.eigenvectors();
    result.prior_weak_direction = result.prior_basis.col(2);
    result.posterior_weak_direction = result.posterior_basis.col(2);
    canonicalize(result.prior_weak_direction);
    canonicalize(result.posterior_weak_direction);
    result.prior_cov_ratio = result.sigma_prior[2] / (result.sigma_prior[0] + 1e-12);
    result.posterior_cov_ratio = result.sigma_post[2] / (result.sigma_post[0] + 1e-12);
    result.posterior_anisotropy = result.posterior_cov_ratio;
    result.pose_cov_correlation_prior = result.prt_prior.norm() /
        std::sqrt(result.prr_prior.norm() * result.ptt_prior.norm() + 1e-12);
    result.pose_cov_correlation_post = result.prt_post.norm() /
        std::sqrt(result.prr_post.norm() * result.ptt_post.norm() + 1e-12);
    computeCovarianceDirectionMetrics();
    result.covariance_valid = true;
    result.covariance_status = result.prior_full_cov_min_eigenvalue < 0.0 ||
        result.post_full_cov_min_eigenvalue < 0.0 || result.prior_cov_min_eigenvalue < 0.0 ||
        result.posterior_cov_min_eigenvalue < 0.0 ? "ok_roundoff_clamped" : "ok";
}

void ObservabilityAnalyzer::computeCovarianceDirectionMetrics()
{
    const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
    auto variance = [](const Eigen::Matrix3d &matrix, const Eigen::Vector3d &direction)
    { return direction.dot(matrix * direction); };
    auto reduction = [](double prior, double post)
    { return 1.0 - post / (prior + 1e-12); };
    result.prior_var_pre = variance(result.ptt_prior, result.pre_direction);
    result.post_var_pre = variance(result.ptt_post, result.pre_direction);
    result.reduction_pre = reduction(result.prior_var_pre, result.post_var_pre);
    result.prior_var_schur = variance(result.ptt_prior, result.post_direction);
    result.post_var_schur = variance(result.ptt_post, result.post_direction);
    result.reduction_schur = reduction(result.prior_var_schur, result.post_var_schur);
    result.prior_var_post = variance(result.ptt_prior, result.posterior_weak_direction);
    result.post_var_post = variance(result.ptt_post, result.posterior_weak_direction);
    result.reduction_post = reduction(result.prior_var_post, result.post_var_post);
    result.prior_var_z = variance(result.ptt_prior, z);
    result.post_var_z = variance(result.ptt_post, z);
    result.reduction_z = reduction(result.prior_var_z, result.post_var_z);
    result.theta_prior_pre = std::acos(std::max(0.0, std::min(1.0,
        std::abs(result.prior_weak_direction.dot(result.pre_direction))))) * 180.0 / std::acos(-1.0);
    result.theta_posterior_pre = std::acos(std::max(0.0, std::min(1.0,
        std::abs(result.posterior_weak_direction.dot(result.pre_direction))))) * 180.0 / std::acos(-1.0);
    result.theta_posterior_schur = std::acos(std::max(0.0, std::min(1.0,
        std::abs(result.posterior_weak_direction.dot(result.post_direction))))) * 180.0 / std::acos(-1.0);
    result.theta_posterior_z = std::acos(std::max(0.0, std::min(1.0,
        std::abs(result.posterior_weak_direction.dot(z))))) * 180.0 / std::acos(-1.0);
}

bool ObservabilityAnalyzer::openCsv(const std::string &path)
{
    csv.open(path);
    if (!csv) return false;
    csv << std::setprecision(17);
    csv << "timestamp,num_effective_points,gamma_1,gamma_2,gamma_3,o_pre_1,o_pre_2,o_pre_3,pre_ratio,"
           "v_pre_x,v_pre_y,v_pre_z,lambda_1,lambda_2,lambda_3,o_post_1,o_post_2,o_post_3,post_ratio,"
           "v_post_x,v_post_y,v_post_z,pre_post_alignment,theta_deg,px,py,pz,roll,pitch,yaw,"
           "pre_valid,post_valid,status,iteration,raw_post_min,schur_epsilon,solve_relative_residual,"
           "linearization_px,linearization_py,linearization_pz,"
           "coupling_valid,coupling_status,mu_t_1,mu_t_2,mu_t_3,v_raw_min_x,v_raw_min_y,v_raw_min_z,theta_pre_raw,"
           "trace_Htt,trace_C,trace_Hschur,norm_Hrr,norm_Hrt,norm_Htt,norm_C,normalized_coupling,"
           "c_1,c_2,c_3,v_c_max_x,v_c_max_y,v_c_max_z,coupling_on_pre,raw_information_on_pre,coupling_ratio_pre,"
           "coupling_on_post,raw_information_on_post,coupling_ratio_post,rot_lambda_1,rot_lambda_2,rot_lambda_3,"
           "v_rot_min_body_x,v_rot_min_body_y,v_rot_min_body_z,v_rot_min_world_x,v_rot_min_world_y,v_rot_min_world_z,"
           "rot_ratio,gap12_pre,gap23_pre,gap12_post,gap23_post,raw_geometry_relative_error,"
           "schur_identity_relative_error,coupling_symmetry_relative_error";
    for (const std::string &prefix : {"G", "Hrr", "Hrt", "Htt", "C", "Hschur", "R_WI", "V_pre", "V_post"})
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                csv << ',' << prefix << '_' << row + 1 << column + 1;
    csv << ","
           "covariance_valid,covariance_status,sigma_prior_1,sigma_prior_2,sigma_prior_3,sigma_post_1,sigma_post_2,sigma_post_3,"
           "v_prior_weak_x,v_prior_weak_y,v_prior_weak_z,v_posterior_weak_x,v_posterior_weak_y,v_posterior_weak_z,"
           "prior_cov_ratio,posterior_cov_ratio,posterior_anisotropy,prior_cov_symmetry_error,post_cov_symmetry_error,"
           "prior_cov_min_eigenvalue,post_cov_min_eigenvalue,pose_cov_correlation_prior,pose_cov_correlation_post,"
           "prior_var_pre,post_var_pre,reduction_pre,prior_var_schur,post_var_schur,reduction_schur,"
           "prior_var_post,post_var_post,reduction_post,prior_var_z,post_var_z,reduction_z,"
           "theta_prior_pre,theta_posterior_pre,theta_posterior_schur,theta_posterior_z,"
           "prior_full_cov_symmetry_error,post_full_cov_symmetry_error,prior_full_cov_min_eigenvalue,"
           "post_full_cov_min_eigenvalue,prior_cov_min_diagonal,post_cov_min_diagonal,measurement_noise_variance";
    for (const std::string &prefix : {"Ptt_prior", "Ptt_post", "Prr_prior", "Prr_post", "Prt_prior", "Prt_post", "V_prior_cov", "V_posterior_cov"})
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                csv << ',' << prefix << '_' << row + 1 << column + 1;
    for (const std::string &prefix : {"P_prior", "P_post"})
        for (int row = 0; row < 23; ++row)
            for (int column = 0; column < 23; ++column)
                csv << ',' << prefix << '_' << row << '_' << column;
    csv << '\n';
    return static_cast<bool>(csv);
}

bool ObservabilityAnalyzer::writeCsv(double timestamp, const Eigen::Vector3d &position,
                                    const Eigen::Vector3d &euler)
{
    if (!csv) return false;
    auto vector = [this](const Eigen::Vector3d &values)
    { csv << ',' << values[0] << ',' << values[1] << ',' << values[2]; };
    csv << timestamp << ',' << result.count;
    vector(result.gamma); vector(result.pre_normalized); csv << ',' << result.pre_ratio;
    vector(result.pre_direction); vector(result.lambda); vector(result.post_normalized);
    csv << ',' << result.post_ratio; vector(result.post_direction);
    csv << ',' << result.alignment << ',' << result.theta;
    vector(position); vector(euler);
    csv << ',' << result.pre_valid << ',' << result.post_valid << ',' << result.status << ','
        << result.iteration << ',' << result.raw_post_min << ',' << result.schur_epsilon << ','
        << result.solve_relative_residual;
    vector(result.linearization_position);
    csv << ',' << result.coupling_valid << ',' << result.coupling_status;
    vector(result.mu_translation); vector(result.raw_direction); csv << ',' << result.theta_pre_raw;
    csv << ',' << result.trace_translation << ',' << result.trace_coupling << ',' << result.trace_schur
        << ',' << result.norm_rotation << ',' << result.norm_rotation_translation << ',' << result.norm_translation
        << ',' << result.norm_coupling << ',' << result.normalized_coupling;
    vector(result.coupling_eigenvalues); vector(result.coupling_direction);
    csv << ',' << result.coupling_on_pre << ',' << result.raw_on_pre << ',' << result.coupling_ratio_pre
        << ',' << result.coupling_on_post << ',' << result.raw_on_post << ',' << result.coupling_ratio_post;
    vector(result.rotation_eigenvalues); vector(result.rotation_direction_body); vector(result.rotation_direction_world);
    csv << ',' << result.rotation_ratio << ',' << result.gap12_pre << ',' << result.gap23_pre
        << ',' << result.gap12_post << ',' << result.gap23_post << ',' << result.raw_geometry_relative_error
        << ',' << result.schur_identity_relative_error << ',' << result.coupling_symmetry_relative_error;
    for (const Eigen::Matrix3d *matrix : {&result.geometry, &result.rotation_information,
        &result.rotation_translation, &result.translation_information, &result.coupling_matrix,
        &result.schur_information, &result.rotation_world_body, &result.pre_basis, &result.post_basis})
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                csv << ',' << (*matrix)(row, column);
    csv << ',' << result.covariance_valid << ',' << result.covariance_status;
    vector(result.sigma_prior); vector(result.sigma_post); vector(result.prior_weak_direction); vector(result.posterior_weak_direction);
    csv << ',' << result.prior_cov_ratio << ',' << result.posterior_cov_ratio << ',' << result.posterior_anisotropy
        << ',' << result.prior_cov_symmetry_error << ',' << result.posterior_cov_symmetry_error
        << ',' << result.prior_cov_min_eigenvalue << ',' << result.posterior_cov_min_eigenvalue
        << ',' << result.pose_cov_correlation_prior << ',' << result.pose_cov_correlation_post
        << ',' << result.prior_var_pre << ',' << result.post_var_pre << ',' << result.reduction_pre
        << ',' << result.prior_var_schur << ',' << result.post_var_schur << ',' << result.reduction_schur
        << ',' << result.prior_var_post << ',' << result.post_var_post << ',' << result.reduction_post
        << ',' << result.prior_var_z << ',' << result.post_var_z << ',' << result.reduction_z
        << ',' << result.theta_prior_pre << ',' << result.theta_posterior_pre
        << ',' << result.theta_posterior_schur << ',' << result.theta_posterior_z
        << ',' << result.prior_full_cov_symmetry_error << ',' << result.post_full_cov_symmetry_error
        << ',' << result.prior_full_cov_min_eigenvalue << ',' << result.post_full_cov_min_eigenvalue
        << ',' << result.prior_cov_min_diagonal << ',' << result.post_cov_min_diagonal
        << ',' << result.measurement_noise_variance;
    for (const Eigen::Matrix3d *matrix : {&result.ptt_prior, &result.ptt_post, &result.prr_prior,
        &result.prr_post, &result.prt_prior, &result.prt_post, &result.prior_basis, &result.posterior_basis})
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                csv << ',' << (*matrix)(row, column);
    for (const Eigen::MatrixXd *matrix : {&result.full_prior_covariance, &result.full_post_covariance})
        for (int row = 0; row < 23; ++row)
            for (int column = 0; column < 23; ++column)
                csv << ',' << (*matrix)(row, column);
    csv << '\n';
    return static_cast<bool>(csv);
}
