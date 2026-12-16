#pragma once

#include <Eigen/Core>
#include <fstream>
#include <limits>
#include <string>

struct ObservabilityResult
{
    bool pre_valid = false;
    bool post_valid = false;
    int count = 0;
    int iteration = 0;
    std::string status = "no_measurement";
    Eigen::Vector3d gamma = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d lambda = gamma;
    Eigen::Vector3d pre_normalized = gamma;
    Eigen::Vector3d post_normalized = gamma;
    Eigen::Vector3d pre_direction = gamma;
    Eigen::Vector3d post_direction = gamma;
    Eigen::Vector3d linearization_position = gamma;
    double pre_ratio = std::numeric_limits<double>::quiet_NaN();
    double post_ratio = pre_ratio;
    double alignment = pre_ratio;
    double theta = pre_ratio;
    double raw_post_min = pre_ratio;
    double schur_epsilon = pre_ratio;
    double solve_relative_residual = pre_ratio;
    bool coupling_valid = false;
    std::string coupling_status = "not_computed";
    Eigen::Vector3d mu_translation = gamma;
    Eigen::Vector3d raw_direction = gamma;
    Eigen::Vector3d coupling_eigenvalues = gamma;
    Eigen::Vector3d coupling_direction = gamma;
    Eigen::Vector3d rotation_eigenvalues = gamma;
    Eigen::Vector3d rotation_direction_body = gamma;
    Eigen::Vector3d rotation_direction_world = gamma;
    Eigen::Matrix3d pre_basis = Eigen::Matrix3d::Constant(std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix3d post_basis = pre_basis;
    Eigen::Matrix3d rotation_world_body = pre_basis;
    Eigen::Matrix3d geometry = pre_basis;
    Eigen::Matrix3d rotation_information = pre_basis;
    Eigen::Matrix3d rotation_translation = pre_basis;
    Eigen::Matrix3d translation_information = pre_basis;
    Eigen::Matrix3d coupling_matrix = pre_basis;
    Eigen::Matrix3d schur_information = pre_basis;
    double theta_pre_raw = pre_ratio;
    double trace_translation = pre_ratio;
    double trace_coupling = pre_ratio;
    double trace_schur = pre_ratio;
    double norm_rotation = pre_ratio;
    double norm_rotation_translation = pre_ratio;
    double norm_translation = pre_ratio;
    double norm_coupling = pre_ratio;
    double normalized_coupling = pre_ratio;
    double coupling_on_pre = pre_ratio;
    double raw_on_pre = pre_ratio;
    double coupling_ratio_pre = pre_ratio;
    double coupling_on_post = pre_ratio;
    double raw_on_post = pre_ratio;
    double coupling_ratio_post = pre_ratio;
    double rotation_ratio = pre_ratio;
    double gap12_pre = pre_ratio;
    double gap23_pre = pre_ratio;
    double gap12_post = pre_ratio;
    double gap23_post = pre_ratio;
    double raw_geometry_relative_error = pre_ratio;
    double schur_identity_relative_error = pre_ratio;
    double coupling_symmetry_relative_error = pre_ratio;
    bool covariance_valid = false;
    std::string covariance_status = "not_computed";
    Eigen::Vector3d sigma_prior = gamma;
    Eigen::Vector3d sigma_post = gamma;
    Eigen::Vector3d prior_weak_direction = gamma;
    Eigen::Vector3d posterior_weak_direction = gamma;
    Eigen::Matrix3d prior_basis = pre_basis;
    Eigen::Matrix3d posterior_basis = pre_basis;
    Eigen::Matrix3d ptt_prior = pre_basis;
    Eigen::Matrix3d ptt_post = pre_basis;
    Eigen::Matrix3d prr_prior = pre_basis;
    Eigen::Matrix3d prr_post = pre_basis;
    Eigen::Matrix3d prt_prior = pre_basis;
    Eigen::Matrix3d prt_post = pre_basis;
    double prior_cov_ratio = pre_ratio;
    double posterior_cov_ratio = pre_ratio;
    double prior_cov_symmetry_error = pre_ratio;
    double posterior_cov_symmetry_error = pre_ratio;
    double prior_cov_min_eigenvalue = pre_ratio;
    double posterior_cov_min_eigenvalue = pre_ratio;
    double pose_cov_correlation_prior = pre_ratio;
    double pose_cov_correlation_post = pre_ratio;
    double prior_var_pre = pre_ratio;
    double post_var_pre = pre_ratio;
    double reduction_pre = pre_ratio;
    double prior_var_schur = pre_ratio;
    double post_var_schur = pre_ratio;
    double reduction_schur = pre_ratio;
    double prior_var_post = pre_ratio;
    double post_var_post = pre_ratio;
    double reduction_post = pre_ratio;
    double prior_var_z = pre_ratio;
    double post_var_z = pre_ratio;
    double reduction_z = pre_ratio;
    double posterior_anisotropy = pre_ratio;
    double theta_prior_pre = pre_ratio;
    double theta_posterior_pre = pre_ratio;
    double theta_posterior_schur = pre_ratio;
    double theta_posterior_z = pre_ratio;
    double prior_full_cov_symmetry_error = pre_ratio;
    double post_full_cov_symmetry_error = pre_ratio;
    double prior_full_cov_min_eigenvalue = pre_ratio;
    double post_full_cov_min_eigenvalue = pre_ratio;
    double prior_cov_min_diagonal = pre_ratio;
    double post_cov_min_diagonal = pre_ratio;
    double measurement_noise_variance = pre_ratio;
    Eigen::MatrixXd full_prior_covariance = Eigen::MatrixXd::Constant(23, 23, std::numeric_limits<double>::quiet_NaN());
    Eigen::MatrixXd full_post_covariance = full_prior_covariance;
};

class ObservabilityAnalyzer
{
public:
    ObservabilityResult result;
    void reset(int iteration = 0);
    void computePreObservability(const Eigen::Matrix3d &normal_sum, int count);
    void computePostObservability(const Eigen::MatrixXd &jacobian);
    void computeDirectionConsistency();
    void setPriorCovariance(const Eigen::MatrixXd &covariance);
    void computePosteriorCovariance(const Eigen::MatrixXd &covariance, double measurement_noise);
    bool openCsv(const std::string &path);
    bool writeCsv(double timestamp, const Eigen::Vector3d &position, const Eigen::Vector3d &euler);
private:
    Eigen::MatrixXd prior_covariance;
    void computeCouplingDiagnostics(const Eigen::Matrix3d &rotation_information,
                                    const Eigen::Matrix3d &rotation_translation,
                                    const Eigen::Matrix3d &translation_information,
                                    const Eigen::Matrix3d &solution,
                                    const Eigen::Matrix3d &schur);
    void computeCovarianceDirectionMetrics();
    std::ofstream csv;
};
