// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include "ScanTiming.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <math.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <thread>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <csignal>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include "ObservabilityAnalyzer.hpp"
#include "DirectionSoftCompensation.hpp"
#include "SchurProjection.hpp"
#include "NativeDirectionSelection.hpp"
#include "AdaptiveSchurBudget.hpp"
#include "RandomMeasurementSelection.hpp"
#include "QualityMeasurementSelection.hpp"
#include "PlaneRegionSelection.hpp"
#include "NativeRobustQualitySelection.hpp"
#include "ScanTrustEvidence.hpp"
#include "MpawEvidence.hpp"
#include "AngularOcclusion.hpp"

observation_trust::Config observation_trust_config;
observation_trust::Frame observation_trust_frame;
std::ofstream observation_trust_audit;
std::size_t observation_trust_measurement_rejected = 0;
std::size_t observation_trust_map_rejected = 0;
bool observation_trust_full_audit = true;
bool observation_trust_matched_scan = false;
bool observation_trust_residual_gated_scan = false;
std::size_t observation_trust_scan_queries_skipped = 0;
double observation_trust_scan_ms = 0.0;
double observation_trust_freeze_ms = 0.0;
double observation_trust_serialization_ms = 0.0;
std::size_t observation_trust_states[3] = {0, 0, 0};
std::size_t observation_trust_events[3] = {0, 0, 0};

std::string native_direction_mode = "off";
int native_direction_budget = 400;
double native_noise_multiplier = 1.0;
std::ofstream native_direction_audit;
std::ofstream native_direction_samples;
std::ofstream native_geometry_samples;
std::ofstream native_schur_audit;
std::vector<unsigned char> native_direction_mask;
std::string native_map_mode = "off";
int native_map_budget = 400;
std::ofstream native_map_audit;
std::vector<unsigned char> native_map_mask;
double native_schur_minimum_gain = 0.20;
double native_schur_minimum_gain_floor = 0.10;
double native_schur_maximum_gain_ceiling = 0.40;
bool native_schur_force_fallback = false;
double native_schur_minimum_retention = 0.0;
native_direction::DenseGuard native_dense_guard;
std::ofstream native_schur_budget_audit;
bool native_schur_use_full_scan = false;

bool schur_projection_enable = false;
double schur_projection_threshold = 0.05;
double schur_projection_minimum_weight = 0.25;
std::ofstream schur_projection_audit;

bool observability_enable = false;
bool direction_soft_enable = false;
double direction_soft_threshold = 0.05;
double direction_soft_minimum_weight = 0.5;
bool dcreg_enable = false;
double dcreg_target_condition = 30.0;
double dcreg_detection_threshold = 20.0;
int dcreg_max_iterations = 80;
std::ofstream dcreg_audit;
std::ofstream direction_soft_audit;
bool observability_log_enable = false;
std::string observability_log_path;
ObservabilityAnalyzer observability_analyzer;
#include "IMU_Processing.hpp"
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include "preprocess.h"
#include "measurement_selection.h"
#include <ikd-Tree/ikd_Tree.h>
#include <glog/logging.h>
#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool baseline_diagnostics = false;
bool rootcause_diagnostics = false;
int baseline_measurement_calls = 0;
bool measurement_selection_enable = false;
string measurement_selection_mode = "spatial";
int measurement_selection_budget = 400;
bool measurement_selection_frozen = false;
vector<unsigned char> measurement_selection_mask;
int measurement_first_candidates = 0, measurement_last_candidates = 0, measurement_frozen_count = 0;
double measurement_search_plane_time = 0.0, measurement_selection_time = 0.0;
int geometry_audit_first_measurement_call = 0;
int baseline_trace_start = 1450, baseline_trace_end = 1490;
int baseline_frame_index = -1;
bool geometry_diagnostics_enabled = false;
bool geometry_audit_enabled = false;
string geometry_audit_output_dir;
vector<int> geometry_audit_frames;
vector<unsigned char> geometry_audit_rejection;
vector<float> geometry_audit_max_neighbor_distance_sq;
vector<vector<float>> geometry_audit_neighbor_sqdist;
vector<vector<PointType>> geometry_audit_neighbor_points;
vector<vector<float>> geometry_audit_support_sqdist;
vector<vector<PointType>> geometry_audit_support_points;
vector<Eigen::Vector4f> geometry_audit_plane_coefficients;
vector<float> geometry_audit_plane_max_residual;
vector<float> geometry_audit_residual_metric;
int geometry_audit_counts[6] = {0, 0, 0, 0, 0, 0};
int geometry_audit_last_counts[6] = {0, 0, 0, 0, 0, 0};
int geometry_audit_last_search_counts[6] = {0, 0, 0, 0, 0, 0};
int geometry_audit_last_search_iteration = 0;
bool geometry_audit_samples_enabled = false;
bool geometry_audit_support_enabled = false;
bool plane_pca_recovery_enable = false;
int plane_pca_qr_fail_count = 0;
int plane_pca_plane_pass_count = 0;
int plane_pca_quality_pass_count = 0;
int plane_pca_recovered_count = 0;

bool geometry_audit_frame_selected()
{
    return std::find(geometry_audit_frames.begin(), geometry_audit_frames.end(), baseline_frame_index) !=
           geometry_audit_frames.end();
}

struct GeometryDiagnostic
{
    bool valid = false;
    bool direction_ambiguous = false;
    int iteration = -1;
    int matches = 0;
    double residual_median = 0.0;
    double residual_p95 = 0.0;
    double eigenvalues[3] = {0.0, 0.0, 0.0};
    Eigen::Vector3d weakest_world = Eigen::Vector3d::Zero();
    double rho = 0.0;
    double duration_ms = 0.0;
};

GeometryDiagnostic geometry_diagnostic;

double geometry_quantile(const std::vector<double> &sorted, double fraction)
{
    double position = fraction * (sorted.size() - 1);
    size_t lower = static_cast<size_t>(position);
    size_t upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

bool baseline_trace_active()
{
    return baseline_diagnostics && baseline_frame_index >= baseline_trace_start &&
           baseline_frame_index <= baseline_trace_end;
}

std::uint64_t baseline_hash_word(std::uint64_t hash, std::uint64_t word)
{
    for (int byte = 0; byte < 8; ++byte)
    {
        hash ^= (word >> (8 * byte)) & 0xff;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

template <typename Number>
std::uint64_t baseline_hash_number(std::uint64_t hash, Number number)
{
    std::uint64_t word = 0;
    static_assert(sizeof(number) <= sizeof(word), "numeric field too large");
    std::memcpy(&word, &number, sizeof(number));
    return baseline_hash_word(hash, word);
}

std::uint64_t baseline_hash_point(std::uint64_t hash, const PointType &point, bool risk)
{
    hash = baseline_hash_number(hash, point.x);
    hash = baseline_hash_number(hash, point.y);
    hash = baseline_hash_number(hash, point.z);
    hash = baseline_hash_number(hash, point.intensity);
    hash = baseline_hash_number(hash, point.curvature);
    if (risk)
    {
        hash = baseline_hash_number(hash, point.normal_x);
        hash = baseline_hash_number(hash, point.normal_y);
        hash = baseline_hash_number(hash, point.normal_z);
    }
    return hash;
}

std::array<std::uint32_t, 5> baseline_point_key(const PointType &point)
{
    std::array<std::uint32_t, 5> key;
    const float values[] = {point.x, point.y, point.z, point.intensity, point.curvature};
    for (int index = 0; index < 5; ++index)
        std::memcpy(&key[index], &values[index], sizeof(float));
    return key;
}

template <typename Cloud>
void baseline_log_cloud(const char *stage, const Cloud &cloud)
{
    if (!baseline_trace_active()) return;
    std::uint64_t geometry = UINT64_C(14695981039346656037);
    std::uint64_t risk = geometry;
    std::uint64_t unordered = geometry;
    std::vector<std::array<std::uint32_t, 5>> sorted;
    sorted.reserve(cloud.size());
    for (const auto &point : cloud)
    {
        geometry = baseline_hash_point(geometry, point, false);
        risk = baseline_hash_number(risk, point.normal_x);
        risk = baseline_hash_number(risk, point.normal_y);
        risk = baseline_hash_number(risk, point.normal_z);
        sorted.push_back(baseline_point_key(point));
    }
    std::sort(sorted.begin(), sorted.end());
    for (const auto &key : sorted)
        for (std::uint32_t value : key)
            unordered = baseline_hash_number(unordered, value);
    ROS_INFO("[BaselineTrace] frame=%d stage=%s points=%zu geometry=%016llx geometry_set=%016llx risk=%016llx",
             baseline_frame_index, stage, cloud.size(),
             static_cast<unsigned long long>(geometry),
             static_cast<unsigned long long>(unordered), static_cast<unsigned long long>(risk));
}
bool   point_selected_surf[100000] = {0};
bool skip_scans_without_imu = false;
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;

// Global cleaned cloud
PointCloudXYZI::Ptr laserCloudCleaned;
ros::Publisher pubCleanedCloud;
ros::Publisher pubAmnmSelectedPoints;
vector<double> fused_scores;
vector<double> reflection_observation_residual_scores;
vector<double> adaptive_weights;
vector<double> adaptive_noise_scores;

// Specular-aware parameters
bool   specular_enable = false, specular_quarantine_enable = false;
bool   specular_pose_opt_enable = false;
bool   specular_measurement_weight_enable = false;
bool   reflection_evidence_observe = false;
bool mpaw_temporal = false;
std::string mpaw_surface_evidence = "scan";
double mpaw_jump_scale = 0.06;
vector<double> mpaw_surface_risk;
int mpaw_weighted_rows = 0;
double mpaw_removed_weight = 0.0;
double mirror_ray_weight = 1.0;
double mirror_ray_min_depth = 0.15;
double mirror_surface_band = 0.0;
double mirror_surface_min_score = 0.0;
double mirror_surface_residual_scale = 0.0;
double robust_control_scale = 0.0;
vector<unsigned char> mirror_ray_matches;
bool mirror_ray_frozen = false;
int mirror_ray_active_rows = 0;
int mirror_surface_active_rows = 0;
int mirror_selected_rows = 0;
ofstream mirror_ray_audit;
bool   reflection_map_admission = false;
bool   reflection_oracle_injection_block = false;
bool   reflection_observation_log_enable = false;
string reflection_observation_log_path;
ofstream reflection_observation_log;
string reflection_injection_index_path;
unordered_map<int, unordered_set<int>> reflection_injection_indices;
deque<vector<int>> lidar_source_index_buffer;
deque<int> lidar_source_frame_buffer;
vector<int> current_lidar_source_indices;
int current_lidar_source_frame = -1;
vector<double> downsample_injection_fractions;
int oracle_blocked_total = 0;
int oracle_blocked_point_to_add = 0;
int oracle_blocked_point_no_downsample = 0;
enum SpecularRuntimeMode
{
    SPECULAR_RUNTIME_NORMAL = 0,
    SPECULAR_RUNTIME_MICRO = 1,
    SPECULAR_RUNTIME_MIRROR_ACTIVE = 2,
    SPECULAR_RUNTIME_MIRROR = SPECULAR_RUNTIME_MIRROR_ACTIVE,
    SPECULAR_RUNTIME_MIRROR_PREARM = 3,
    SPECULAR_RUNTIME_MIRROR_RECOVER = 4
};
int specular_runtime_mode = SPECULAR_RUNTIME_NORMAL;
bool   specular_auto_mode_enable = true;
bool   specular_micro_enable = false;
bool   specular_micro_disable_map_suppression = true;
double specular_residual_scale = 1.0;
double specular_nn_spread_scale = 1.0;
double specular_scan_score_weight = 0.3;
double specular_residual_weight = 0.4;
double specular_nn_spread_weight = 0.3;
double specular_symmetry_weight = 0.35;
double specular_min_measurement_weight = 0.2;
double specular_quarantine_threshold = 0.25;
double specular_symmetry_search_radius = 0.25;
double specular_symmetry_ray_prior = 0.15;
double specular_pose_opt_min_score = 0.45;
double specular_pose_opt_weight = 0.70;
int    specular_symmetry_min_support = 2;
double specular_micro_scan_thr = 0.50;
double specular_micro_intensity_thr = 0.40;
double specular_micro_range_thr = 0.30;
double specular_micro_residual_start_k = 3.0;
double specular_micro_residual_full_k = 7.0;
double specular_micro_sparse_max_ratio = 0.002;
int    specular_micro_sparse_min_points = 1;
int    specular_micro_sparse_max_points = 3;
double specular_micro_drop_max = 0.015;
double specular_micro_min_weight = 0.985;
double specular_micro_leverage_soft_k = 0.7;
double specular_micro_structure_soft_k = 0.7;
double specular_mirror_mode_reflection_ratio_thr = 0.005;
int    specular_mirror_mode_min_confirmed_planes = 1;
bool   specular_mirror_mode_plane_fallback_enable = false;
int    specular_mirror_mode_plane_sticky_frames = 0;
int    specular_mirror_mode_sticky_count = 0;
bool   specular_mirror_ramp_enable = true;
int    specular_mirror_map_ramp_frames = 100;
int    specular_mirror_weight_ramp_frames = 300;
int    specular_mirror_projection_ramp_frames = 800;
double specular_mirror_cleanup_thr = 0.90;
double specular_mirror_map_gain_state = 0.0;
double specular_mirror_weight_gain_state = 0.0;
double specular_mirror_projection_gain_state = 0.0;
double specular_mirror_map_gain = 0.0;
double specular_mirror_weight_gain = 0.0;
double specular_mirror_projection_gain = 0.0;
double specular_prearm_ratio_thr = 0.002;
bool   specular_early_risk_enable = true;
double specular_early_scan_thr = 0.50;
double specular_early_intensity_thr = 0.40;
double specular_early_range_thr = 0.30;
double specular_early_score_thr = 0.55;
double specular_early_ratio_thr = 0.01;
int    specular_early_min_points = 2;
double specular_early_cluster_voxel = 0.75;
int    specular_early_cluster_min_points = 3;
double specular_early_cluster_ratio_thr = 0.002;
double specular_early_ema_beta = 0.85;
double specular_early_rise_thr = 0.0015;
double specular_early_sustain_ratio_thr = 0.22;
double specular_early_sustain_cluster_ratio_thr = 0.012;
int    specular_early_prearm_frames = 3;
int    specular_confirm_cluster_frames = 5;
int    specular_confirm_cluster_min_points = 6;
double specular_confirm_cluster_ratio_thr = 0.005;
double specular_prearm_weight_gain = 0.10;
double specular_early_risk_ratio_ema = 0.0;
int    specular_early_prearm_streak = 0;
int    specular_early_confirm_streak = 0;
int    specular_prearm_timeout_frames = 15;
int    specular_prearm_cooldown_frames = 60;
int    specular_prearm_age = 0;
int    specular_prearm_cooldown_count = 0;
int    specular_recover_frames = 100;
int    specular_recover_count = 0;
double specular_quarantine_scan_thr = 0.55;
double specular_quarantine_intensity_thr = 0.40;
double specular_quarantine_range_thr = 0.35;
int    specular_quarantine_delay_frames = 15;
double specular_quarantine_release_ramp = 0.80;
double specular_quarantine_min_map_gain = 0.50;
int    specular_quarantine_max_points = 100000;
int    specular_quarantine_last_held = 0;
int    specular_quarantine_last_released = 0;
int    specular_quarantine_last_discarded = 0;
int    specular_quarantine_last_pending = 0;

// Adaptive Measurement Noise Model (AMNM) parameters
bool adaptive_noise_enable = false;
bool adaptive_noise_auto_gain = true;
bool adaptive_noise_use_specular = false;
bool adaptive_noise_use_history = false;
bool adaptive_noise_use_incidence = false;
bool adaptive_noise_use_range = false;
bool adaptive_noise_use_plane = true;
bool adaptive_noise_use_residual = true;
bool adaptive_noise_apply_to_mirror = false;
bool adaptive_noise_plane_gate_only = true;
bool adaptive_noise_temporal_gate_enable = true;
bool adaptive_noise_use_leverage_guard = true;
bool adaptive_noise_log_leverage = true;
bool adaptive_noise_use_structure_guard = true;
bool adaptive_noise_disable_in_mirror_scene = true;
bool adaptive_noise_soft_mirror_ownership = true;
bool adaptive_noise_discovery_mode = false;
std::string adaptive_noise_ownership_mode = "risk_score";

double adaptive_noise_base_var = LASER_POINT_COV;
double adaptive_noise_min_var = 1e-4;
double adaptive_noise_max_var = 5e-2;
double adaptive_noise_min_weight = 0.80;
double adaptive_noise_strength_max = 0.02;
double adaptive_noise_max_extra_loss = 0.0001;
double adaptive_noise_min_mean_weight = 0.0;
double adaptive_noise_low_weight_thr = 0.50;
double adaptive_noise_max_low_ratio = 0.03;
double adaptive_noise_mirror_block_score = 0.30;
double adaptive_noise_mirror_weight_eps = 1e-3;
double adaptive_noise_owner_scan_thr = 0.35;
double adaptive_noise_owner_scan_strong_thr = 0.80;
double adaptive_noise_owner_aux_thr = 0.60;
double adaptive_noise_owner_fused_thr = 0.85;
double adaptive_noise_owner_fused_scan_thr = 0.50;
double adaptive_noise_owner_block_thr = 0.90;
double adaptive_noise_owner_soft_power = 1.0;
double adaptive_noise_owner_scene_mean_thr = 0.25;
double adaptive_noise_reflection_used_ratio_thr = 0.005;
double adaptive_noise_residual_start_k = 2.5;
double adaptive_noise_residual_full_k = 6.0;
double adaptive_noise_plane_start_k = 2.5;
double adaptive_noise_plane_full_k = 6.0;
double adaptive_noise_plane_gate = 0.30;
double adaptive_noise_risk_gate = 0.25;
double adaptive_noise_sparse_percentile = 0.85;
double adaptive_noise_sparse_keep_ratio = 0.05;
double adaptive_noise_sparse_max_ratio = 0.003;
double adaptive_noise_sparse_min_metric = 0.05;
int adaptive_noise_sparse_min_points = 1;
int adaptive_noise_sparse_max_points = 20;
double adaptive_noise_min_active_ratio = 0.0005;
double adaptive_noise_max_active_ratio = 0.02;
double adaptive_noise_drop_max = 0.01;
double adaptive_noise_frame_gate_min_risk = 0.10;
double adaptive_noise_leverage_start_k = 1.5;
double adaptive_noise_leverage_full_k = 4.0;
double adaptive_noise_leverage_block_score = 0.25;
double adaptive_noise_mirror_scene_ratio_thr = 0.15;
double adaptive_noise_mirror_scene_ema_beta = 0.95;
double adaptive_noise_linearity_guard_thr = 0.45;
double adaptive_noise_planarity_keep_thr = 0.25;
double adaptive_noise_scattering_bad_thr = 0.35;
double adaptive_noise_selected_residual_gain = 3.0;
int adaptive_noise_temporal_window = 10;
int adaptive_noise_temporal_min_hits = 3;
int adaptive_noise_temporal_ramp_hits = 6;

double adaptive_residual_ref = 0.05;
double adaptive_plane_sigma_ref = 0.03;
double adaptive_range_ref = 15.0;
double adaptive_incidence_min_cos = 0.20;

double adaptive_k_residual = 0.25;
double adaptive_k_plane = 0.35;
double adaptive_k_range = 0.10;
double adaptive_k_incidence = 0.10;
double adaptive_k_specular = 0.10;
double adaptive_k_history = 0.10;

double adaptive_history_beta = 0.95;
double adaptive_noise_voxel_size = 0.50;
double adaptive_history_init_var = LASER_POINT_COV;
double adaptive_map_quarantine_var = 2e-2;
int adaptive_history_min_count = 5;

// Specular clustering and plane parameters
double specular_cluster_tolerance = 0.5;
int    specular_min_cluster_size = 10;
int    specular_max_cluster_size = 10000;
int    specular_min_plane_points = 20;
double specular_plane_distance_threshold = 0.02;
double specular_plane_score_threshold = 0.25;
double min_plane_width = 0.5;
double min_plane_height = 0.5;
double min_plane_area = 1.0;
int plane_stable_threshold = 5;

// Specular plane structure
struct SpecularPlane {
    Eigen::Vector4f coefficients;   // ax + by + cz + d = 0
    Eigen::Vector4f centroid;
    Eigen::Vector4f bbox_min;
    Eigen::Vector4f bbox_max;
    float avg_score;
    int point_count;

    // 平面局部坐标系
    Eigen::Vector3f u_dir;
    Eigen::Vector3f v_dir;
    float u_min, u_max;
    float v_min, v_max;

    // 稳定计数
    int stable_count = 1;
    int newest_age = 0;
};

struct NoiseVoxelKey
{
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const NoiseVoxelKey &other) const
    {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct NoiseVoxelKeyHasher
{
    size_t operator()(const NoiseVoxelKey &k) const
    {
        size_t h1 = std::hash<int>()(k.x);
        size_t h2 = std::hash<int>()(k.y);
        size_t h3 = std::hash<int>()(k.z);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

struct NoiseStat
{
    double var = LASER_POINT_COV;
    int count = 0;
    double last_update_time = 0.0;
};

struct AdaptiveObs
{
    NoiseVoxelKey key;
    double residual_abs = 0.0;
    double Ri = LASER_POINT_COV;
    double weight = 1.0;
    bool valid = false;
};

struct SpecularQuarantinePoint
{
    PointType point;
    int age = 0;
};

std::unordered_map<NoiseVoxelKey, NoiseStat, NoiseVoxelKeyHasher> adaptive_noise_map;
std::vector<AdaptiveObs> last_adaptive_obs;
std::deque<int> amnm_frame_gate_history;
double amnm_mirror_ratio_ema = 0.0;
std::deque<SpecularQuarantinePoint> specular_quarantine_buffer;

// Specular history and clustering
PointCloudXYZI::Ptr specular_frame;  // Current frame specular points
deque<PointCloudXYZI::Ptr> specular_history;  // History queue
PointCloudXYZI::Ptr specular_history_cloud(new PointCloudXYZI());  // Fused history cloud
vector<SpecularPlane> specular_planes;  // Detected specular planes
vector<SpecularPlane> tracked_specular_planes;  // Temporally tracked candidates
vector<SpecularPlane> confirmed_specular_planes;  // Confirmed stable planes
int specular_confirm_min_stable = 3;
float specular_surface_eps = 0.05f;
int specular_rebuild_interval = 20;
int specular_rebuild_counter = 0;
int specular_min_map_keep_points = 100;
float specular_min_plane_width = 0.3f;
float specular_min_plane_height = 0.3f;
float specular_match_angle_deg = 10.0f;
float specular_match_dist = 0.3f;
int specular_history_length = 10;  // Max history frames

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr featsFromCleanedMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
#include "TransportObserver.hpp"
state_ikfom state_point;
vect3 pos_lid;

void dcreg_log_iteration(int iteration, const dcreg::Report &report)
{
    if (!dcreg_audit) return;
    dcreg_audit << std::setprecision(17) << baseline_frame_index << ',' << Measures.lidar_end_time << ','
        << iteration << ',' << report.valid << ',' << report.active << ',' << report.fallback << ','
        << report.iterations << ',' << report.relative_residual << ',' << report.translation.minimum_ratio << ','
        << report.rotation.minimum_ratio << ',' << report.translation.weak_modes << ',' << report.rotation.weak_modes;
    for (int axis = 0; axis < 3; ++axis) dcreg_audit << ',' << report.translation.axis_participation(axis);
    for (int axis = 0; axis < 3; ++axis) dcreg_audit << ',' << report.rotation.axis_participation(axis);
    dcreg_audit << '\n';
}

#include "Phase2E6Diagnostics.hpp"

void phase6_log_state(const char *stage)
{
    if (!phase6::enabled) return;
    const auto &snapshot = kf.get_x();
    std::vector<double> values;
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.pos[axis]);
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.vel[axis]);
    for(int axis=0; axis<4; ++axis) values.push_back(snapshot.rot.coeffs()[axis]);
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.bg[axis]);
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.ba[axis]);
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.grav[axis]);
    for(int axis=0; axis<4; ++axis) values.push_back(snapshot.offset_R_L_I.coeffs()[axis]);
    for(int axis=0; axis<3; ++axis) values.push_back(snapshot.offset_T_L_I[axis]);
    phase6::state(baseline_frame_index, Measures.lidar_beg_time, Measures.lidar_end_time,
                  stage, Measures.lidar->size(), Measures.imu.size(), values, Eigen::MatrixXd(kf.get_P()));
}

void baseline_log_state(const char *stage)
{
    if (rootcause_diagnostics)
    {
        const auto &snapshot = kf.get_x();
        ROS_INFO("[RootCauseState] frame=%d stage=%s begin=%.17g end=%.17g imu=%zu pos=%.17g,%.17g,%.17g vel=%.17g,%.17g,%.17g quat=%.17g,%.17g,%.17g,%.17g bg=%.17g,%.17g,%.17g ba=%.17g,%.17g,%.17g grav=%.17g,%.17g,%.17g effective=%d residual_mean=%.17g",
                 baseline_frame_index, stage, Measures.lidar_beg_time, Measures.lidar_end_time, Measures.imu.size(),
                 snapshot.pos[0], snapshot.pos[1], snapshot.pos[2], snapshot.vel[0], snapshot.vel[1], snapshot.vel[2],
                 snapshot.rot.coeffs()[0], snapshot.rot.coeffs()[1], snapshot.rot.coeffs()[2], snapshot.rot.coeffs()[3],
                 snapshot.bg[0], snapshot.bg[1], snapshot.bg[2], snapshot.ba[0], snapshot.ba[1], snapshot.ba[2],
                 snapshot.grav[0], snapshot.grav[1], snapshot.grav[2], effct_feat_num, res_mean_last);
    }
    if (!baseline_trace_active()) return;
    std::uint64_t state_hash = UINT64_C(14695981039346656037);
    const auto &state = kf.get_x();
    for (int index = 0; index < 3; ++index)
    {
        state_hash = baseline_hash_number(state_hash, state.pos[index]);
        state_hash = baseline_hash_number(state_hash, state.vel[index]);
        state_hash = baseline_hash_number(state_hash, state.bg[index]);
        state_hash = baseline_hash_number(state_hash, state.ba[index]);
        state_hash = baseline_hash_number(state_hash, state.offset_T_L_I[index]);
        state_hash = baseline_hash_number(state_hash, state.grav[index]);
    }
    for (int index = 0; index < 4; ++index)
    {
        state_hash = baseline_hash_number(state_hash, state.rot.coeffs()[index]);
        state_hash = baseline_hash_number(state_hash, state.offset_R_L_I.coeffs()[index]);
    }
    std::uint64_t covariance_hash = UINT64_C(14695981039346656037);
    const auto &covariance = kf.get_P();
    for (int row = 0; row < covariance.rows(); ++row)
        for (int column = 0; column < covariance.cols(); ++column)
            covariance_hash = baseline_hash_number(covariance_hash, covariance(row, column));
    ROS_INFO("[BaselineTrace] frame=%d stage=%s stamp=%.17g state=%016llx covariance=%016llx pos=%.17g,%.17g,%.17g",
             baseline_frame_index, stage, Measures.lidar_beg_time,
             static_cast<unsigned long long>(state_hash),
             static_cast<unsigned long long>(covariance_hash),
             state.pos[0], state.pos[1], state.pos[2]);
}

void baseline_log_packet()
{
    if (!baseline_trace_active()) return;
    std::uint64_t imu_hash = UINT64_C(14695981039346656037);
    for (const auto &sample : Measures.imu)
    {
        imu_hash = baseline_hash_number(imu_hash, sample->header.stamp.sec);
        imu_hash = baseline_hash_number(imu_hash, sample->header.stamp.nsec);
        const double fields[] = {
            sample->angular_velocity.x, sample->angular_velocity.y, sample->angular_velocity.z,
            sample->linear_acceleration.x, sample->linear_acceleration.y, sample->linear_acceleration.z,
            sample->orientation.x, sample->orientation.y, sample->orientation.z, sample->orientation.w
        };
        for (double value : fields) imu_hash = baseline_hash_number(imu_hash, value);
    }
    ROS_INFO("[BaselineTrace] frame=%d stage=packet stamp=%.17g scan_end=%.17g imu=%zu imu_hash=%016llx",
             baseline_frame_index, Measures.lidar_beg_time, lidar_end_time, Measures.imu.size(),
             static_cast<unsigned long long>(imu_hash));
    baseline_log_cloud("input", Measures.lidar->points);
}

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

inline double clamp_double(double v, double lo, double hi)
{
    if (lo > hi) std::swap(lo, hi);
    return std::max(lo, std::min(hi, v));
}

struct RobustStat
{
    double median = 0.0;
    double mad = 1e-6;
};

struct AmnmRiskItem
{
    int idx = 0;
    double metric = 0.0;
};

struct MicroRiskItem
{
    int idx = 0;
    double score = 0.0;
};

struct SpecularEarlyEvidence
{
    int risk_count = 0;
    int cluster_max_count = 0;
    double risk_ratio = 0.0;
    double cluster_ratio = 0.0;
    double mean_score = 0.0;
    double max_score = 0.0;
    double ema = 0.0;
    double rise = 0.0;
    bool prearm_gate = false;
    bool confirm_gate = false;
};

struct LocalGeomFeature
{
    double linearity = 0.0;
    double planarity = 0.0;
    double scattering = 0.0;
};

double median_of_vector(std::vector<double> v)
{
    if (v.empty()) return 0.0;

    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    double med = v[n];

    if (v.size() % 2 == 0)
    {
        std::nth_element(v.begin(), v.begin() + n - 1, v.end());
        med = 0.5 * (med + v[n - 1]);
    }

    return med;
}

double percentile_of_vector(std::vector<double> v, double q)
{
    if (v.empty()) return 0.0;

    q = clamp_double(q, 0.0, 1.0);
    size_t idx = static_cast<size_t>(
        std::round(q * static_cast<double>(v.size() - 1))
    );

    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[idx];
}

RobustStat compute_robust_stat(const std::vector<double> &values)
{
    RobustStat st;
    if (values.empty()) return st;

    st.median = median_of_vector(values);

    std::vector<double> abs_dev;
    abs_dev.reserve(values.size());
    for (double v : values)
    {
        abs_dev.push_back(std::fabs(v - st.median));
    }

    st.mad = std::max(median_of_vector(abs_dev), 1e-6);
    return st;
}

double robust_upper_score(double x, const RobustStat &st, double start_k, double full_k)
{
    double start = st.median + start_k * st.mad;
    double full = st.median + full_k * st.mad;

    if (full <= start + 1e-9) return 0.0;
    return clamp_double((x - start) / (full - start), 0.0, 1.0);
}

double robust_upper_metric(double x, const RobustStat &st, double start_k, double full_k)
{
    double start = st.median + start_k * st.mad;
    double denom = std::max((full_k - start_k) * st.mad, 1e-6);
    return std::max(0.0, (x - start) / denom);
}

double mean_of_vector(const std::vector<double> &v)
{
    if (v.empty()) return 1.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double compute_amnm_target_mean(double mean_mirror_w)
{
    double target_mean = mean_mirror_w - adaptive_noise_max_extra_loss;

    if (adaptive_noise_min_mean_weight > 0.0 &&
        adaptive_noise_min_mean_weight < mean_mirror_w)
    {
        target_mean = std::max(target_mean, adaptive_noise_min_mean_weight);
    }

    target_mean = std::min(target_mean, mean_mirror_w);
    target_mean = std::max(0.0, target_mean);
    return target_mean;
}

bool check_amnm_constraints(
    const std::vector<double> &mirror_w,
    const std::vector<double> &candidate_w,
    double gamma)
{
    if (mirror_w.empty() || mirror_w.size() != candidate_w.size())
        return false;

    double sum_mirror = 0.0;
    double sum_final = 0.0;
    int low_count = 0;
    for (size_t i = 0; i < mirror_w.size(); i++)
    {
        double w = mirror_w[i] - gamma * (mirror_w[i] - candidate_w[i]);
        w = clamp_double(w, specular_min_measurement_weight, 1.0);

        sum_mirror += mirror_w[i];
        sum_final += w;
        if (w < adaptive_noise_low_weight_thr) low_count++;
    }

    double mean_mirror = sum_mirror / static_cast<double>(mirror_w.size());
    double mean_final = sum_final / static_cast<double>(mirror_w.size());
    double low_ratio = static_cast<double>(low_count) / static_cast<double>(mirror_w.size());
    double target_mean = compute_amnm_target_mean(mean_mirror);

    if (mean_final < target_mean) return false;
    if (low_ratio > adaptive_noise_max_low_ratio) return false;
    return true;
}

double select_amnm_gamma(
    const std::vector<double> &mirror_w,
    const std::vector<double> &candidate_w)
{
    if (!adaptive_noise_enable) return 0.0;
    if (!adaptive_noise_auto_gain) return adaptive_noise_strength_max;

    double lo = 0.0;
    double hi = adaptive_noise_strength_max;
    for (int iter = 0; iter < 16; iter++)
    {
        double mid = 0.5 * (lo + hi);
        if (check_amnm_constraints(mirror_w, candidate_w, mid))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

double smoothstep01(double x)
{
    double t = clamp_double(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

bool specular_runtime_wants_quarantine();

double update_gain_state(double state, bool target, int frames)
{
    double step = 1.0 / static_cast<double>(std::max(1, frames));
    state += target ? step : -step;
    return clamp_double(state, 0.0, 1.0);
}

double update_gain_state_to_target(double state, double target, int frames)
{
    double step = 1.0 / static_cast<double>(std::max(1, frames));
    target = clamp_double(target, 0.0, 1.0);
    if (state < target)
        state = std::min(target, state + step);
    else if (state > target)
        state = std::max(target, state - step);
    return clamp_double(state, 0.0, 1.0);
}

double compute_mirror_map_gain()
{
    if (!specular_enable) return 0.0;
    if (!specular_auto_mode_enable) return 1.0;
    if (!specular_mirror_ramp_enable)
    {
        return specular_runtime_wants_quarantine() ? 1.0 : 0.0;
    }
    return specular_mirror_map_gain;
}

double compute_mirror_weight_gain()
{
    if (!specular_enable) return 0.0;
    if (!specular_auto_mode_enable) return 1.0;
    if (!specular_mirror_ramp_enable)
    {
        return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE ? 1.0 : 0.0;
    }
    return specular_mirror_weight_gain;
}

double compute_mirror_projection_gain()
{
    if (!specular_enable) return 0.0;
    if (!specular_auto_mode_enable) return 1.0;
    if (!specular_mirror_ramp_enable)
    {
        return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE ? 1.0 : 0.0;
    }
    return specular_mirror_projection_gain;
}

void reset_mirror_gains()
{
    specular_mirror_map_gain_state = 0.0;
    specular_mirror_weight_gain_state = 0.0;
    specular_mirror_projection_gain_state = 0.0;
    specular_mirror_map_gain = 0.0;
    specular_mirror_weight_gain = 0.0;
    specular_mirror_projection_gain = 0.0;
}

void set_mirror_gains_full()
{
    specular_mirror_map_gain_state = 1.0;
    specular_mirror_weight_gain_state = 1.0;
    specular_mirror_projection_gain_state = 1.0;
    specular_mirror_map_gain = 1.0;
    specular_mirror_weight_gain = 1.0;
    specular_mirror_projection_gain = 1.0;
}

void update_mirror_gains()
{
    if (!specular_enable)
    {
        reset_mirror_gains();
        return;
    }
    if (!specular_auto_mode_enable)
    {
        set_mirror_gains_full();
        return;
    }
    if (!specular_mirror_ramp_enable)
    {
        if (specular_runtime_wants_quarantine())
        {
            specular_mirror_map_gain = 1.0;
        }
        else
        {
            specular_mirror_map_gain = 0.0;
        }
        if (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE)
        {
            specular_mirror_weight_gain = 1.0;
            specular_mirror_projection_gain = 1.0;
        }
        else
        {
            specular_mirror_weight_gain = 0.0;
            specular_mirror_projection_gain = 0.0;
        }
        return;
    }

    bool map_target = specular_runtime_wants_quarantine();
    bool active_target = specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE;
    double weight_target = active_target ? 1.0 :
                           (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_PREARM ?
                            specular_prearm_weight_gain :
                            0.0);

    specular_mirror_map_gain_state = update_gain_state(
        specular_mirror_map_gain_state,
        map_target,
        specular_mirror_map_ramp_frames
    );
    specular_mirror_weight_gain_state = update_gain_state_to_target(
        specular_mirror_weight_gain_state,
        weight_target,
        specular_mirror_weight_ramp_frames
    );
    specular_mirror_projection_gain_state = update_gain_state(
        specular_mirror_projection_gain_state,
        active_target,
        specular_mirror_projection_ramp_frames
    );

    // Same Hermite smoothstep shape used by shader APIs: flat slope at both ends.
    specular_mirror_map_gain = smoothstep01(specular_mirror_map_gain_state);
    specular_mirror_weight_gain = smoothstep01(specular_mirror_weight_gain_state);
    specular_mirror_projection_gain = smoothstep01(specular_mirror_projection_gain_state);
    if (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_PREARM)
    {
        specular_mirror_weight_gain = std::max(
            specular_mirror_weight_gain,
            specular_prearm_weight_gain
        );
    }
}

bool specular_map_suppression_active_now()
{
    if (!specular_enable) return false;
    if (!specular_auto_mode_enable)
        return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE;
    if (specular_runtime_mode == SPECULAR_RUNTIME_MICRO &&
        !specular_micro_disable_map_suppression)
        return true;
    return false;
}

bool specular_confirmed_map_active_now()
{
    if (!specular_enable) return false;
    if (!specular_auto_mode_enable)
        return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE;
    return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE &&
           compute_mirror_map_gain() >= specular_mirror_cleanup_thr;
}

bool specular_runtime_wants_quarantine()
{
    return specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_PREARM ||
           specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE ||
           specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_RECOVER;
}

const char* specular_runtime_mode_name(int mode)
{
    switch (mode)
    {
        case SPECULAR_RUNTIME_NORMAL: return "NORMAL";
        case SPECULAR_RUNTIME_MICRO: return "MICRO";
        case SPECULAR_RUNTIME_MIRROR_PREARM: return "MIRROR_PREARM";
        case SPECULAR_RUNTIME_MIRROR_ACTIVE: return "MIRROR_ACTIVE";
        case SPECULAR_RUNTIME_MIRROR_RECOVER: return "MIRROR_RECOVER";
        default: return "UNKNOWN";
    }
}

bool is_strong_specular_quarantine_candidate(const PointType &pt_body)
{
    double scan_score = clamp_double(pt_body.normal_x, 0.0, 1.0);
    double intensity_score = clamp_double(pt_body.normal_y, 0.0, 1.0);
    double range_score = clamp_double(pt_body.normal_z, 0.0, 1.0);
    return scan_score > specular_quarantine_scan_thr &&
           (intensity_score > specular_quarantine_intensity_thr ||
            range_score > specular_quarantine_range_thr);
}

void push_to_specular_quarantine(const PointType &pt_world)
{
    if (specular_quarantine_max_points <= 0) return;
    while (static_cast<int>(specular_quarantine_buffer.size()) >= specular_quarantine_max_points)
    {
        specular_quarantine_buffer.pop_front();
        specular_quarantine_last_discarded++;
    }

    SpecularQuarantinePoint item;
    item.point = pt_world;
    item.age = 0;
    specular_quarantine_buffer.push_back(item);
    specular_quarantine_last_held++;
}

void update_specular_quarantine_buffer(
    PointVector &PointToAdd,
    PointVector &PointNoNeedDownsample)
{
    specular_quarantine_last_released = 0;
    specular_quarantine_last_discarded = 0;

    if (specular_quarantine_buffer.empty())
    {
        specular_quarantine_last_pending = 0;
        return;
    }

    bool discard_for_mirror =
        specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE &&
        compute_mirror_map_gain() > specular_quarantine_release_ramp;
    std::deque<SpecularQuarantinePoint> kept;
    while (!specular_quarantine_buffer.empty())
    {
        SpecularQuarantinePoint item = specular_quarantine_buffer.front();
        specular_quarantine_buffer.pop_front();
        item.age++;

        if (discard_for_mirror)
        {
            specular_quarantine_last_discarded++;
            continue;
        }

        if (item.age > specular_quarantine_delay_frames)
        {
            PointToAdd.push_back(item.point);
            specular_quarantine_last_released++;
            continue;
        }

        kept.push_back(item);
    }

    specular_quarantine_buffer.swap(kept);
    specular_quarantine_last_pending = static_cast<int>(specular_quarantine_buffer.size());
}

double compute_mirror_ownership_score(
    const PointType &pt_body,
    double fused_score,
    bool reflection_used_flag,
    bool near_confirmed_mirror_plane)
{
    double scan_score = clamp_double(pt_body.normal_x, 0.0, 1.0);
    double intensity_score = clamp_double(pt_body.normal_y, 0.0, 1.0);
    double range_jump_score = clamp_double(pt_body.normal_z, 0.0, 1.0);
    double ownership = 0.0;
    if (reflection_used_flag)
    {
        ownership = 1.0;
    }
    if (near_confirmed_mirror_plane)
    {
        ownership = std::max(ownership, adaptive_noise_owner_block_thr);
    }

    bool strong_direct_mirror =
        scan_score > adaptive_noise_owner_scan_strong_thr &&
        intensity_score > adaptive_noise_owner_aux_thr &&
        range_jump_score > adaptive_noise_owner_aux_thr;
    if (strong_direct_mirror)
    {
        ownership = std::max(
            ownership,
            (scan_score + intensity_score + range_jump_score) / 3.0
        );
    }

    if (fused_score > adaptive_noise_owner_fused_thr &&
        scan_score > adaptive_noise_owner_fused_scan_thr)
    {
        ownership = std::max(ownership, fused_score);
    }

    return clamp_double(ownership, 0.0, 1.0);
}

double update_amnm_temporal_gate(bool current_frame_gate)
{
    if (!adaptive_noise_temporal_gate_enable)
        return current_frame_gate ? 1.0 : 0.0;

    amnm_frame_gate_history.push_back(current_frame_gate ? 1 : 0);
    while (static_cast<int>(amnm_frame_gate_history.size()) > adaptive_noise_temporal_window)
    {
        amnm_frame_gate_history.pop_front();
    }

    int hit_count = 0;
    for (int v : amnm_frame_gate_history)
    {
        hit_count += v;
    }

    if (hit_count < adaptive_noise_temporal_min_hits)
        return 0.0;

    double ramp = static_cast<double>(hit_count) /
                  static_cast<double>(std::max(1, adaptive_noise_temporal_ramp_hits));
    return clamp_double(ramp, 0.0, 1.0);
}

NoiseVoxelKey make_noise_key(const Eigen::Vector3d &p, double voxel_size)
{
    double safe_voxel_size = std::max(1e-3, voxel_size);
    return NoiseVoxelKey{
        static_cast<int>(std::floor(p.x() / safe_voxel_size)),
        static_cast<int>(std::floor(p.y() / safe_voxel_size)),
        static_cast<int>(std::floor(p.z() / safe_voxel_size))
    };
}

SpecularEarlyEvidence compute_specular_early_evidence(
    const std::vector<int> &indices,
    int total_points)
{
    SpecularEarlyEvidence ev;
    if (!specular_enable || !specular_early_risk_enable || indices.empty())
    {
        specular_early_risk_ratio_ema *= specular_early_ema_beta;
        specular_early_prearm_streak = 0;
        specular_early_confirm_streak = 0;
        ev.ema = specular_early_risk_ratio_ema;
        return ev;
    }

    std::unordered_map<NoiseVoxelKey, int, NoiseVoxelKeyHasher> voxel_counts;
    voxel_counts.reserve(indices.size());
    double score_sum = 0.0;
    double prev_ema = specular_early_risk_ratio_ema;

    for (int orig_idx : indices)
    {
        const PointType &pt_body = feats_down_body->points[orig_idx];
        double scan_score = clamp_double(pt_body.normal_x, 0.0, 1.0);
        double intensity_score = clamp_double(pt_body.normal_y, 0.0, 1.0);
        double range_score = clamp_double(pt_body.normal_z, 0.0, 1.0);
        double aux_score = std::max(intensity_score, range_score);
        bool direct_risk =
            scan_score > specular_early_scan_thr &&
            (intensity_score > specular_early_intensity_thr ||
             range_score > specular_early_range_thr);
        double score = 0.50 * scan_score + 0.25 * intensity_score + 0.25 * range_score;
        if (!direct_risk && !(score > specular_early_score_thr && aux_score > 0.25))
            continue;

        ev.risk_count++;
        score_sum += score;
        ev.max_score = std::max(ev.max_score, score);

        const PointType &pt_world = feats_down_world->points[orig_idx];
        Eigen::Vector3d p(pt_world.x, pt_world.y, pt_world.z);
        NoiseVoxelKey key = make_noise_key(p, specular_early_cluster_voxel);
        int count = ++voxel_counts[key];
        ev.cluster_max_count = std::max(ev.cluster_max_count, count);
    }

    int denom = std::max(1, total_points);
    ev.risk_ratio = static_cast<double>(ev.risk_count) / static_cast<double>(denom);
    ev.cluster_ratio = static_cast<double>(ev.cluster_max_count) / static_cast<double>(denom);
    ev.mean_score = ev.risk_count > 0 ?
                    score_sum / static_cast<double>(ev.risk_count) :
                    0.0;
    specular_early_risk_ratio_ema =
        specular_early_ema_beta * specular_early_risk_ratio_ema +
        (1.0 - specular_early_ema_beta) * ev.risk_ratio;
    ev.ema = specular_early_risk_ratio_ema;
    ev.rise = ev.ema - prev_ema;

    bool count_gate = ev.risk_count >= specular_early_min_points &&
                      ev.risk_ratio >= specular_early_ratio_thr;
    bool cluster_gate = ev.cluster_max_count >= specular_early_cluster_min_points &&
                        ev.cluster_ratio >= specular_early_cluster_ratio_thr;
    bool rising_gate =
        ev.risk_ratio >= 0.75 * specular_early_sustain_ratio_thr &&
        ev.cluster_ratio >= specular_early_sustain_cluster_ratio_thr &&
        ev.rise > specular_early_rise_thr;
    bool sustained_gate =
        ev.risk_ratio >= specular_early_sustain_ratio_thr &&
        ev.cluster_ratio >= specular_early_sustain_cluster_ratio_thr;
    bool prearm_hit = count_gate && (rising_gate || sustained_gate);

    if (prearm_hit)
        specular_early_prearm_streak++;
    else
        specular_early_prearm_streak = 0;

    ev.prearm_gate =
        specular_early_prearm_streak >= std::max(1, specular_early_prearm_frames);

    bool confirm_hit =
        ev.cluster_max_count >= specular_confirm_cluster_min_points &&
        ev.cluster_ratio >= specular_confirm_cluster_ratio_thr;
    if (confirm_hit)
        specular_early_confirm_streak++;
    else
        specular_early_confirm_streak = 0;

    ev.confirm_gate =
        specular_early_confirm_streak >= std::max(1, specular_confirm_cluster_frames);
    return ev;
}

double compute_plane_thickness_var(
    const PointVector &points_near,
    const Eigen::Vector3d &normal,
    Eigen::Vector3d *centroid_out = nullptr)
{
    if (points_near.size() < 3)
    {
        return adaptive_plane_sigma_ref * adaptive_plane_sigma_ref;
    }

    Eigen::Vector3d centroid(0.0, 0.0, 0.0);
    for (const auto &pt : points_near)
    {
        centroid += Eigen::Vector3d(pt.x, pt.y, pt.z);
    }
    centroid /= static_cast<double>(points_near.size());
    if (centroid_out) *centroid_out = centroid;

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto &pt : points_near)
    {
        Eigen::Vector3d d(pt.x - centroid.x(), pt.y - centroid.y(), pt.z - centroid.z());
        cov += d * d.transpose();
    }
    cov /= static_cast<double>(points_near.size());

    Eigen::Vector3d n = normal;
    if (n.norm() < 1e-6)
    {
        return adaptive_plane_sigma_ref * adaptive_plane_sigma_ref;
    }
    n.normalize();

    double var = (n.transpose() * cov * n)(0, 0);
    return std::max(0.0, var);
}

LocalGeomFeature compute_local_geom_feature(const PointVector &points_near)
{
    LocalGeomFeature feat;
    if (points_near.size() < 5)
    {
        return feat;
    }

    Eigen::Vector3d centroid(0.0, 0.0, 0.0);
    for (const auto &pt : points_near)
    {
        centroid += Eigen::Vector3d(pt.x, pt.y, pt.z);
    }
    centroid /= static_cast<double>(points_near.size());

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto &pt : points_near)
    {
        Eigen::Vector3d d(pt.x - centroid.x(), pt.y - centroid.y(), pt.z - centroid.z());
        cov += d * d.transpose();
    }
    cov /= static_cast<double>(points_near.size());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    if (solver.info() != Eigen::Success)
    {
        return feat;
    }

    Eigen::Vector3d ev = solver.eigenvalues();
    double l1 = std::max(ev(0), 1e-9);
    double l2 = std::max(ev(1), 1e-9);
    double l3 = std::max(ev(2), 1e-9);

    feat.linearity = clamp_double((l3 - l2) / l3, 0.0, 1.0);
    feat.planarity = clamp_double((l2 - l1) / l3, 0.0, 1.0);
    feat.scattering = clamp_double(l1 / l3, 0.0, 1.0);
    return feat;
}

double compute_incidence_score(
    const Eigen::Vector3d &point_world,
    const Eigen::Vector3d &lidar_origin,
    const Eigen::Vector3d &normal_world)
{
    Eigen::Vector3d ray = point_world - lidar_origin;
    if (ray.norm() < 1e-6 || normal_world.norm() < 1e-6) return 0.0;

    ray.normalize();
    Eigen::Vector3d n = normal_world.normalized();
    double cos_inc = std::fabs(ray.dot(n));
    cos_inc = clamp_double(cos_inc, adaptive_incidence_min_cos, 1.0);

    double denom = 1.0 / std::max(1e-6, adaptive_incidence_min_cos) - 1.0;
    if (denom < 1e-6) return 0.0;

    double score = (1.0 / cos_inc - 1.0) / denom;
    return clamp_double(score, 0.0, 1.0);
}

double compute_fused_specular_score(
    double scan_score,
    double residual_score,
    double nn_spread_score,
    double symmetry_score)
{
    double total_weight = specular_scan_score_weight
                        + specular_residual_weight
                        + specular_nn_spread_weight
                        + specular_symmetry_weight;

    if (total_weight < 1e-6) return 0.0;

    double fused_score =
        (specular_scan_score_weight * scan_score +
         specular_residual_weight * residual_score +
         specular_nn_spread_weight * nn_spread_score +
         specular_symmetry_weight * symmetry_score) / total_weight;

    return clamp_double(fused_score, 0.0, 1.0);
}

void update_adaptive_noise_history(double current_time)
{
    if (!adaptive_noise_enable || !adaptive_noise_use_history) return;

    for (const auto &obs : last_adaptive_obs)
    {
        if (!obs.valid) continue;

        double r2 = obs.residual_abs * obs.residual_abs;
        double new_var = clamp_double(r2, adaptive_noise_min_var, adaptive_noise_max_var);
        auto &stat = adaptive_noise_map[obs.key];

        if (stat.count == 0)
        {
            stat.var = new_var;
        }
        else
        {
            stat.var = adaptive_history_beta * stat.var
                     + (1.0 - adaptive_history_beta) * new_var;
        }

        stat.count += 1;
        stat.last_update_time = current_time;
    }
}

void sanitize_adaptive_noise_params()
{
    specular_micro_scan_thr = clamp_double(specular_micro_scan_thr, 0.0, 1.0);
    specular_micro_intensity_thr = clamp_double(specular_micro_intensity_thr, 0.0, 1.0);
    specular_micro_range_thr = clamp_double(specular_micro_range_thr, 0.0, 1.0);
    specular_micro_residual_start_k = std::max(0.0, specular_micro_residual_start_k);
    specular_micro_residual_full_k = std::max(
        specular_micro_residual_start_k + 1e-3,
        specular_micro_residual_full_k
    );
    specular_micro_sparse_max_ratio = clamp_double(specular_micro_sparse_max_ratio, 0.0, 1.0);
    specular_micro_sparse_min_points = std::max(0, specular_micro_sparse_min_points);
    specular_micro_sparse_max_points = std::max(
        specular_micro_sparse_min_points,
        specular_micro_sparse_max_points
    );
    specular_micro_drop_max = clamp_double(specular_micro_drop_max, 0.0, 1.0);
    specular_micro_min_weight = clamp_double(specular_micro_min_weight, 1e-4, 1.0);
    specular_micro_leverage_soft_k = std::max(0.0, specular_micro_leverage_soft_k);
    specular_micro_structure_soft_k = std::max(0.0, specular_micro_structure_soft_k);
    specular_mirror_mode_reflection_ratio_thr = clamp_double(
        specular_mirror_mode_reflection_ratio_thr,
        0.0,
        1.0
    );
    specular_mirror_mode_min_confirmed_planes = std::max(
        0,
        specular_mirror_mode_min_confirmed_planes
    );
    specular_mirror_mode_plane_sticky_frames = std::max(
        0,
        specular_mirror_mode_plane_sticky_frames
    );
    specular_mirror_map_ramp_frames = std::max(1, specular_mirror_map_ramp_frames);
    specular_mirror_weight_ramp_frames = std::max(1, specular_mirror_weight_ramp_frames);
    specular_mirror_projection_ramp_frames = std::max(1, specular_mirror_projection_ramp_frames);
    specular_mirror_cleanup_thr = clamp_double(
        specular_mirror_cleanup_thr,
        0.0,
        1.0
    );
    specular_prearm_ratio_thr = clamp_double(specular_prearm_ratio_thr, 0.0, 1.0);
    specular_early_scan_thr = clamp_double(specular_early_scan_thr, 0.0, 1.0);
    specular_early_intensity_thr = clamp_double(specular_early_intensity_thr, 0.0, 1.0);
    specular_early_range_thr = clamp_double(specular_early_range_thr, 0.0, 1.0);
    specular_early_score_thr = clamp_double(specular_early_score_thr, 0.0, 1.0);
    specular_early_ratio_thr = clamp_double(specular_early_ratio_thr, 0.0, 1.0);
    specular_early_min_points = std::max(0, specular_early_min_points);
    specular_early_cluster_voxel = std::max(1e-3, specular_early_cluster_voxel);
    specular_early_cluster_min_points = std::max(0, specular_early_cluster_min_points);
    specular_early_cluster_ratio_thr = clamp_double(specular_early_cluster_ratio_thr, 0.0, 1.0);
    specular_early_ema_beta = clamp_double(specular_early_ema_beta, 0.0, 0.999);
    specular_early_rise_thr = clamp_double(specular_early_rise_thr, 0.0, 1.0);
    specular_early_sustain_ratio_thr = clamp_double(
        specular_early_sustain_ratio_thr,
        specular_early_ratio_thr,
        1.0
    );
    specular_early_sustain_cluster_ratio_thr = clamp_double(
        specular_early_sustain_cluster_ratio_thr,
        specular_early_cluster_ratio_thr,
        1.0
    );
    specular_early_prearm_frames = std::max(1, specular_early_prearm_frames);
    specular_confirm_cluster_frames = std::max(1, specular_confirm_cluster_frames);
    specular_confirm_cluster_min_points = std::max(0, specular_confirm_cluster_min_points);
    specular_confirm_cluster_ratio_thr = clamp_double(specular_confirm_cluster_ratio_thr, 0.0, 1.0);
    specular_prearm_weight_gain = clamp_double(specular_prearm_weight_gain, 0.0, 1.0);
    specular_prearm_timeout_frames = std::max(1, specular_prearm_timeout_frames);
    specular_prearm_cooldown_frames = std::max(0, specular_prearm_cooldown_frames);
    specular_recover_frames = std::max(0, specular_recover_frames);
    specular_quarantine_scan_thr = clamp_double(specular_quarantine_scan_thr, 0.0, 1.0);
    specular_quarantine_intensity_thr = clamp_double(specular_quarantine_intensity_thr, 0.0, 1.0);
    specular_quarantine_range_thr = clamp_double(specular_quarantine_range_thr, 0.0, 1.0);
    specular_quarantine_delay_frames = std::max(0, specular_quarantine_delay_frames);
    specular_quarantine_release_ramp = clamp_double(specular_quarantine_release_ramp, 0.0, 1.0);
    specular_quarantine_min_map_gain = clamp_double(
        specular_quarantine_min_map_gain,
        0.0,
        1.0
    );
    specular_quarantine_max_points = std::max(0, specular_quarantine_max_points);
    adaptive_noise_base_var = std::max(1e-9, adaptive_noise_base_var);
    adaptive_noise_min_var = std::max(1e-9, adaptive_noise_min_var);
    adaptive_noise_max_var = std::max(adaptive_noise_min_var, adaptive_noise_max_var);
    adaptive_noise_min_weight = clamp_double(adaptive_noise_min_weight, 1e-4, 1.0);
    adaptive_noise_strength_max = clamp_double(adaptive_noise_strength_max, 0.0, 1.0);
    adaptive_noise_max_extra_loss = clamp_double(adaptive_noise_max_extra_loss, 0.0, 1.0);
    adaptive_noise_min_mean_weight = clamp_double(adaptive_noise_min_mean_weight, 0.0, 1.0);
    adaptive_noise_low_weight_thr = clamp_double(adaptive_noise_low_weight_thr, 0.0, 1.0);
    adaptive_noise_max_low_ratio = clamp_double(adaptive_noise_max_low_ratio, 0.0, 1.0);
    adaptive_noise_mirror_block_score = clamp_double(adaptive_noise_mirror_block_score, 0.0, 1.0);
    adaptive_noise_mirror_weight_eps = clamp_double(adaptive_noise_mirror_weight_eps, 0.0, 1.0);
    adaptive_noise_owner_scan_thr = clamp_double(adaptive_noise_owner_scan_thr, 0.0, 1.0);
    adaptive_noise_owner_scan_strong_thr = clamp_double(adaptive_noise_owner_scan_strong_thr, 0.0, 1.0);
    adaptive_noise_owner_aux_thr = clamp_double(adaptive_noise_owner_aux_thr, 0.0, 1.0);
    adaptive_noise_owner_fused_thr = clamp_double(adaptive_noise_owner_fused_thr, 0.0, 1.0);
    adaptive_noise_owner_fused_scan_thr = clamp_double(adaptive_noise_owner_fused_scan_thr, 0.0, 1.0);
    adaptive_noise_owner_block_thr = clamp_double(adaptive_noise_owner_block_thr, 0.0, 1.0);
    adaptive_noise_owner_soft_power = std::max(0.0, adaptive_noise_owner_soft_power);
    adaptive_noise_owner_scene_mean_thr = clamp_double(adaptive_noise_owner_scene_mean_thr, 0.0, 1.0);
    adaptive_noise_reflection_used_ratio_thr = clamp_double(adaptive_noise_reflection_used_ratio_thr, 0.0, 1.0);
    if (adaptive_noise_ownership_mode != "confirmed_only" &&
        adaptive_noise_ownership_mode != "risk_score")
    {
        adaptive_noise_ownership_mode = "risk_score";
    }
    adaptive_noise_residual_start_k = std::max(0.0, adaptive_noise_residual_start_k);
    adaptive_noise_residual_full_k = std::max(
        adaptive_noise_residual_start_k + 1e-3,
        adaptive_noise_residual_full_k
    );
    adaptive_noise_plane_start_k = std::max(0.0, adaptive_noise_plane_start_k);
    adaptive_noise_plane_full_k = std::max(
        adaptive_noise_plane_start_k + 1e-3,
        adaptive_noise_plane_full_k
    );
    adaptive_noise_plane_gate = clamp_double(adaptive_noise_plane_gate, 0.0, 1.0);
    adaptive_noise_risk_gate = clamp_double(adaptive_noise_risk_gate, 0.0, 1.0);
    adaptive_noise_sparse_percentile = clamp_double(adaptive_noise_sparse_percentile, 0.0, 1.0);
    adaptive_noise_sparse_keep_ratio = clamp_double(adaptive_noise_sparse_keep_ratio, 0.0, 1.0);
    adaptive_noise_sparse_max_ratio = clamp_double(adaptive_noise_sparse_max_ratio, 0.0, 1.0);
    adaptive_noise_sparse_min_metric = std::max(0.0, adaptive_noise_sparse_min_metric);
    adaptive_noise_sparse_min_points = std::max(0, adaptive_noise_sparse_min_points);
    adaptive_noise_sparse_max_points = std::max(adaptive_noise_sparse_min_points, adaptive_noise_sparse_max_points);
    adaptive_noise_min_active_ratio = clamp_double(adaptive_noise_min_active_ratio, 0.0, 1.0);
    adaptive_noise_max_active_ratio = clamp_double(
        adaptive_noise_max_active_ratio,
        adaptive_noise_min_active_ratio,
        1.0
    );
    adaptive_noise_drop_max = clamp_double(adaptive_noise_drop_max, 0.0, 1.0);
    adaptive_noise_frame_gate_min_risk = clamp_double(adaptive_noise_frame_gate_min_risk, 0.0, 1.0);
    adaptive_noise_leverage_start_k = std::max(0.0, adaptive_noise_leverage_start_k);
    adaptive_noise_leverage_full_k = std::max(
        adaptive_noise_leverage_start_k + 1e-3,
        adaptive_noise_leverage_full_k
    );
    adaptive_noise_leverage_block_score = clamp_double(adaptive_noise_leverage_block_score, 0.0, 1.0);
    adaptive_noise_mirror_scene_ratio_thr = clamp_double(adaptive_noise_mirror_scene_ratio_thr, 0.0, 1.0);
    adaptive_noise_mirror_scene_ema_beta = clamp_double(adaptive_noise_mirror_scene_ema_beta, 0.0, 0.999);
    adaptive_noise_linearity_guard_thr = clamp_double(adaptive_noise_linearity_guard_thr, 0.0, 1.0);
    adaptive_noise_planarity_keep_thr = clamp_double(adaptive_noise_planarity_keep_thr, 0.0, 1.0);
    adaptive_noise_scattering_bad_thr = clamp_double(adaptive_noise_scattering_bad_thr, 0.0, 1.0);
    adaptive_noise_selected_residual_gain = std::max(0.0, adaptive_noise_selected_residual_gain);
    adaptive_noise_temporal_window = std::max(1, adaptive_noise_temporal_window);
    adaptive_noise_temporal_min_hits = std::max(
        1,
        std::min(adaptive_noise_temporal_min_hits, adaptive_noise_temporal_window)
    );
    adaptive_noise_temporal_ramp_hits = std::max(1, adaptive_noise_temporal_ramp_hits);

    adaptive_residual_ref = std::max(1e-6, adaptive_residual_ref);
    adaptive_plane_sigma_ref = std::max(1e-6, adaptive_plane_sigma_ref);
    adaptive_range_ref = std::max(1e-6, adaptive_range_ref);
    adaptive_incidence_min_cos = clamp_double(adaptive_incidence_min_cos, 1e-3, 1.0);

    adaptive_history_beta = clamp_double(adaptive_history_beta, 0.0, 0.999);
    adaptive_noise_voxel_size = std::max(1e-3, adaptive_noise_voxel_size);
    adaptive_history_init_var = clamp_double(
        adaptive_history_init_var,
        adaptive_noise_min_var,
        adaptive_noise_max_var
    );
    adaptive_map_quarantine_var = clamp_double(
        adaptive_map_quarantine_var,
        adaptive_noise_min_var,
        adaptive_noise_max_var
    );
    adaptive_history_min_count = std::max(1, adaptive_history_min_count);
}

static inline void build_plane_basis(
    const Eigen::Vector3f &normal,
    Eigen::Vector3f &u_dir,
    Eigen::Vector3f &v_dir)
{
    Eigen::Vector3f ref = (fabs(normal.z()) < 0.9f) ? Eigen::Vector3f(0,0,1) : Eigen::Vector3f(1,0,0);
    u_dir = normal.cross(ref).normalized();
    v_dir = normal.cross(u_dir).normalized();
}

static inline bool finite_plane_ray_hit(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin,
    const SpecularPlane &plane,
    Eigen::Vector3f *hit_out = nullptr,
    float *ray_ratio_out = nullptr)
{
    Eigen::Vector3f o(lidar_origin.x(), lidar_origin.y(), lidar_origin.z());
    Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);
    Eigen::Vector3f ray = p - o;
    float ray_len = ray.norm();
    if (ray_len < 1e-6f) return false;

    Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
    float d = plane.coefficients.w();

    float denom = n.dot(ray);
    if (fabs(denom) < 1e-6f) return false;

    float t = -(n.dot(o) + d) / denom;
    if (t <= 0.0f || t >= 1.0f) return false;

    Eigen::Vector3f hit_pt = o + t * ray;

    Eigen::Vector3f c = plane.centroid.head<3>();
    Eigen::Vector3f rel = hit_pt - c;
    float u = rel.dot(plane.u_dir);
    float v = rel.dot(plane.v_dir);

    if (u < plane.u_min || u > plane.u_max ||
        v < plane.v_min || v > plane.v_max)
    {
        return false;
    }

    if (hit_out) *hit_out = hit_pt;
    if (ray_ratio_out) *ray_ratio_out = t;
    return true;
}

bool is_point_occluded_by_mirror(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin,
    const vector<SpecularPlane> &planes)
{
    for (const auto &plane : planes)
    {
        if (finite_plane_ray_hit(pt_world, lidar_origin, plane))
            return true;
    }
    return false;
}

bool is_point_on_mirror_surface(
    const PointType &pt_world,
    const vector<SpecularPlane> &planes)
{
    Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);

    for (const auto &plane : planes)
    {
        Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        float d = plane.coefficients.w();
        float dist = fabs(n.dot(p) + d) / (n.norm() + 1e-6f);

        if (dist > specular_surface_eps) continue;

        Eigen::Vector3f c = plane.centroid.head<3>();
        Eigen::Vector3f rel = p - c;
        float u = rel.dot(plane.u_dir);
        float v = rel.dot(plane.v_dir);

        if (u >= plane.u_min && u <= plane.u_max &&
            v >= plane.v_min && v <= plane.v_max)
        {
            return true;
        }
    }
    return false;
}

struct MirrorProjection {
    bool valid = false;
    PointType point;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double score = 0.0;
};

MirrorProjection project_point_through_mirror(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin)
{
    MirrorProjection best;
    if (confirmed_specular_planes.empty()) return best;

    for (const auto &plane : confirmed_specular_planes)
    {
        float ray_ratio = 0.0f;
        if (!finite_plane_ray_hit(pt_world, lidar_origin, plane, nullptr, &ray_ratio))
            continue;

        Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        float n_norm = n.norm();
        if (n_norm < 1e-6f) continue;
        n /= n_norm;
        float d = plane.coefficients.w() / n_norm;

        Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);
        float signed_dist = n.dot(p) + d;
        Eigen::Vector3f mirrored = p - 2.0f * signed_dist * n;

        PointType mirrored_pt;
        mirrored_pt.x = mirrored.x();
        mirrored_pt.y = mirrored.y();
        mirrored_pt.z = mirrored.z();

        PointVector support_points;
        vector<float> support_sqdist(NUM_MATCH_POINTS);
        ikdtree.Nearest_Search(mirrored_pt, NUM_MATCH_POINTS, support_points, support_sqdist);

        int support_count = 0;
        double radius_sq = specular_symmetry_search_radius * specular_symmetry_search_radius;
        size_t support_size = min(support_points.size(), support_sqdist.size());
        for (size_t i = 0; i < support_size; i++)
        {
            if (support_sqdist[i] <= radius_sq) support_count++;
        }

        double support_score = 0.0;
        if (support_count >= specular_symmetry_min_support && support_size > 0)
        {
            double nearest_dist = sqrt(max(0.0f, support_sqdist[0]));
            double distance_score = max(0.0, 1.0 - nearest_dist / max(1e-6, specular_symmetry_search_radius));
            double count_score = min(1.0, support_count / static_cast<double>(NUM_MATCH_POINTS));
            support_score = 0.65 * distance_score + 0.35 * count_score;
        }

        double ray_score = max(0.0, min(1.0, 1.0 - static_cast<double>(ray_ratio)));
        double symmetry_score = max(specular_symmetry_ray_prior * ray_score, support_score);
        symmetry_score = max(0.0, min(1.0, symmetry_score));

        if (symmetry_score > best.score)
        {
            best.valid = true;
            best.point = mirrored_pt;
            best.normal = Eigen::Vector3d(n.x(), n.y(), n.z());
            best.score = symmetry_score;
        }
    }

    return best;
}

double compute_mirror_symmetry_score(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin)
{
    return project_point_through_mirror(pt_world, lidar_origin).score;
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
        lidar_source_index_buffer.clear();
        lidar_source_frame_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    lidar_source_index_buffer.push_back(p_pre->pl_surf_source_indices);
    lidar_source_frame_buffer.push_back(scan_count - 1);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) 
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void pop_lidar_packet()
{
    lidar_buffer.pop_front();
    if (!lidar_source_index_buffer.empty()) lidar_source_index_buffer.pop_front();
    if (!lidar_source_frame_buffer.empty()) lidar_source_frame_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
}

bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        current_lidar_source_indices = lidar_source_index_buffer.empty() ? vector<int>() : lidar_source_index_buffer.front();
        current_lidar_source_frame = lidar_source_frame_buffer.empty() ? -1 : lidar_source_frame_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        const auto endpoint = scan_timing::maximum_time(meas.lidar->points);
        if (endpoint.status == scan_timing::Status::empty)
        {
            ROS_WARN("Empty lidar scan has no timing endpoint; skipping empty scan.");
            pop_lidar_packet();
            return false;
        }
        if (endpoint.status == scan_timing::Status::invalid || !std::isfinite(meas.lidar_beg_time))
        {
            ROS_ERROR("Invalid lidar point time; stopping rather than propagating an inconsistent scan.");
            ros::shutdown();
            return false;
        }
        lidar_end_time = meas.lidar_beg_time + endpoint.relative_seconds;
        if (!std::isfinite(lidar_end_time))
        {
            ROS_ERROR("Nonfinite lidar scan endpoint; stopping synchronization.");
            ros::shutdown();
            return false;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (!scan_timing::imu_covers_end(last_timestamp_imu, lidar_end_time))
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    if (imu_buffer.front()->header.stamp.toSec() > lidar_end_time)
    {
        if (skip_scans_without_imu)
        {
            // A complete scan can fall inside an IMU gap. Keep later IMU
            // samples for the next scan and never fabricate a measurement.
            ROS_WARN("[SkippedNoImu] begin=%.9f end=%.9f next_imu=%.9f",
                     meas.lidar_beg_time, lidar_end_time, imu_buffer.front()->header.stamp.toSec());
            pop_lidar_packet();
            return false;
        }
        ROS_ERROR("No IMU sample at or before lidar endpoint; stopping synchronization.");
        ros::shutdown();
        return false;
    }
    meas.imu.clear();
    while (!imu_buffer.empty() && imu_buffer.front()->header.stamp.toSec() <= lidar_end_time)
    {
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    pop_lidar_packet();
    return true;
}

void audit_observation_trust(int index, const char *event, bool allowed)
{
    if (!observation_trust_config.enable || !observation_trust_full_audit) return;
    const double started = omp_get_wtime();
    const auto &evidence = observation_trust_frame.at(index);
    observation_trust_audit << baseline_frame_index << ',' << std::setprecision(17) << lidar_end_time
        << ',' << index << ',' << event << ',' << observation_trust::stateName(evidence.state)
        << ',' << evidence.scan.valid;
    if (observation_trust_residual_gated_scan)
        observation_trust_audit << ',' << evidence.scan.evaluated;
    observation_trust_audit << ',' << evidence.residual_valid << ',' << evidence.scan.intensity
        << ',' << evidence.scan.range << ',' << evidence.residual << ',' << allowed << '\n';
    observation_trust_serialization_ms += (omp_get_wtime() - started) * 1000.0;
}

bool admit_observation_trust(int index, observation_trust::MapPath path)
{
    if (!observation_trust_config.enable) return true;
    ++observation_trust_events[static_cast<int>(path)];
    const bool allowed = observation_trust_frame.mapAllowed(index);
    if (!allowed) ++observation_trust_map_rejected;
    audit_observation_trust(index, observation_trust::pathName(path), allowed);
    return allowed;
}

void flush_observation_trust()
{
    if (!observation_trust_config.enable) return;
    const double started = omp_get_wtime();
    if (!observation_trust_full_audit)
        observation_trust_audit << baseline_frame_index << ',' << std::setprecision(17) << lidar_end_time
            << ',' << observation_trust_frame.size() << ',' << observation_trust_states[0]
            << ',' << observation_trust_states[1] << ',' << observation_trust_states[2]
            << ',' << observation_trust_measurement_rejected << ',' << observation_trust_map_rejected
            << ',' << observation_trust_events[0] << ',' << observation_trust_events[1]
            << ',' << observation_trust_events[2] << '\n';
    observation_trust_audit.flush();
    if (!observation_trust_audit) throw std::runtime_error("observation trust audit write failed");
    observation_trust_serialization_ms += (omp_get_wtime() - started) * 1000.0;
    ROS_INFO("[ObservationTrust] frame=%d points=%zu frozen=%d measurement_rejected=%zu map_rejected=%zu scan_queries_skipped=%zu scan_ms=%.6f freeze_ms=%.6f audit_ms=%.6f",
             baseline_frame_index, observation_trust_frame.size(), observation_trust_frame.frozen(),
             observation_trust_measurement_rejected, observation_trust_map_rejected,
             observation_trust_scan_queries_skipped,
             observation_trust_scan_ms, observation_trust_freeze_ms, observation_trust_serialization_ms);
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    specular_quarantine_last_held = 0;

    native_map_mask.assign(feats_down_size, 1);
    if (native_map_mode == "spatial")
    {
        std::vector<Eigen::Vector3d> points;
        std::vector<Eigen::Vector3d> normals;
        points.reserve(feats_down_size);
        normals.reserve(feats_down_size);
        for (int index = 0; index < feats_down_size; ++index)
        {
            const PointType &point = feats_down_body->points[index];
            points.emplace_back(point.x, point.y, point.z);
            normals.emplace_back(0.0, 0.0, 1.0);
        }
        const std::vector<int> selected = select_measurements(points, normals, native_map_budget, false);
        native_map_mask.assign(feats_down_size, 0);
        for (int index : selected) native_map_mask[index] = 1;
    }
    if (native_map_audit.is_open())
    {
        int selected = 0;
        for (unsigned char value : native_map_mask) selected += value != 0;
        native_map_audit << baseline_frame_index << ',' << std::setprecision(17) << lidar_end_time << ','
                         << feats_down_size << ',' << selected << '\n';
        native_map_audit.flush();
    }

    if (observation_trust_config.enable && !specular_quarantine_buffer.empty())
        throw std::runtime_error("legacy quarantine must be empty in observation trust mode");

    auto oracle_blocks_candidate = [&](int index)
    {
        if (!reflection_oracle_injection_block || index >= static_cast<int>(downsample_injection_fractions.size()))
            return false;
        return downsample_injection_fractions[index] > 0.0;
    };

    auto log_reflection_candidate = [&](int index, const char *path)
    {
        if (!reflection_evidence_observe || !reflection_observation_log_enable)
            return;
        if (!reflection_observation_log.is_open())
            return;
        const PointType &body = feats_down_body->points[index];
        const PointType &world = feats_down_world->points[index];
        const bool matched = !Nearest_Points[index].empty();
        const double residual = index < static_cast<int>(reflection_observation_residual_scores.size())
            ? reflection_observation_residual_scores[index] : std::numeric_limits<double>::quiet_NaN();
        const double fused = index < static_cast<int>(fused_scores.size())
            ? fused_scores[index] : std::numeric_limits<double>::quiet_NaN();
        const double injection_fraction = index < static_cast<int>(downsample_injection_fractions.size())
            ? downsample_injection_fractions[index] : -1.0;
        const char *injection_class = injection_fraction < 0.0 ? "unknown" :
            (injection_fraction == 1.0 ? "full" :
             (injection_fraction == 0.0 ? "clean" : "mixed"));
        const bool oracle_blocked = reflection_oracle_injection_block && injection_fraction > 0.0;
        reflection_observation_log
            << baseline_frame_index << ',' << std::setprecision(17) << lidar_end_time << ','
            << path << ',' << index << ','
            << body.x << ',' << body.y << ',' << body.z << ','
            << world.x << ',' << world.y << ',' << world.z << ','
            << body.intensity << ',' << body.normal_x << ',' << body.normal_y << ','
            << body.normal_z << ',' << (matched ? 1 : 0) << ','
            << (std::isfinite(residual) ? 1 : 0) << ',' << residual << ',' << fused << ','
            << injection_fraction << ',' << injection_class << ',' << (oracle_blocked ? 1 : 0) << '\n';
        reflection_observation_log.flush();
    };

    laserCloudCleaned->clear();

    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));

        bool specular_map_suppression_active =
            specular_map_suppression_active_now() ||
            specular_confirmed_map_active_now();
        bool strong_quarantine_candidate =
            specular_enable &&
            specular_quarantine_enable &&
            is_strong_specular_quarantine_candidate(feats_down_body->points[i]);
        bool hold_candidate_for_prearm =
            specular_runtime_mode != SPECULAR_RUNTIME_MIRROR_ACTIVE ||
            compute_mirror_map_gain() < specular_quarantine_release_ramp;
        if (strong_quarantine_candidate &&
            specular_runtime_wants_quarantine() &&
            compute_mirror_map_gain() >= specular_quarantine_min_map_gain &&
            hold_candidate_for_prearm)
        {
            push_to_specular_quarantine(feats_down_world->points[i]);
            continue;
        }

        if (specular_enable &&
            specular_quarantine_enable &&
            specular_map_suppression_active)
        {
            // Delete mirror surface points
            if (is_point_on_mirror_surface(feats_down_world->points[i], confirmed_specular_planes))
                continue;

            // Delete mirror occluded points
            Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));
            if (is_point_occluded_by_mirror(feats_down_world->points[i], lidar_origin, confirmed_specular_planes))
                continue;

            // Specular quarantine threshold check
            if (fused_scores[i] > specular_quarantine_threshold)
                continue;
        }

        // Add to cleaned cloud
        laserCloudCleaned->push_back(feats_down_world->points[i]);

        if (native_map_mask[i] == 0)
            continue;

        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                if (!admit_observation_trust(i, observation_trust::MapPath::Direct)) continue;
                if (oracle_blocks_candidate(i))
                {
                    ++oracle_blocked_total;
                    ++oracle_blocked_point_no_downsample;
                    log_reflection_candidate(i, "PointNoNeedDownsample");
                    continue;
                }
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                log_reflection_candidate(i, "PointNoNeedDownsample");
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            
            if (need_add)
            {
                if (!admit_observation_trust(i, observation_trust::MapPath::Downsampled)) continue;
                if (oracle_blocks_candidate(i))
                {
                    ++oracle_blocked_total;
                    ++oracle_blocked_point_to_add;
                    log_reflection_candidate(i, "PointToAdd");
                    continue;
                }
                PointToAdd.push_back(feats_down_world->points[i]);
                log_reflection_candidate(i, "PointToAdd");
            }
        }
        else
        {
            if (!admit_observation_trust(i, observation_trust::MapPath::Downsampled)) continue;
            if (oracle_blocks_candidate(i))
            {
                ++oracle_blocked_total;
                ++oracle_blocked_point_to_add;
                log_reflection_candidate(i, "PointToAdd");
                continue;
            }
            PointToAdd.push_back(feats_down_world->points[i]);
            log_reflection_candidate(i, "PointToAdd");
        }
    }

    update_specular_quarantine_buffer(PointToAdd, PointNoNeedDownsample);
    flush_observation_trust();

    if (baseline_trace_active())
    {
        baseline_log_cloud("candidates_downsample", PointToAdd);
        baseline_log_cloud("candidates_raw", PointNoNeedDownsample);
    }

    double st_time = omp_get_wtime();
    const int downsample_insertions = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    if (baseline_trace_active())
    {
        ROS_INFO("[BaselineTrace] frame=%d stage=map_result stamp=%.17g candidates=%d downsample_insertions=%d tree_size=%d valid=%d oracle_blocked=%d",
                 baseline_frame_index, Measures.lidar_beg_time, add_point_size,
                 downsample_insertions, ikdtree.size(), ikdtree.validnum(), oracle_blocked_total);
    }
    kdtree_incremental_time = omp_get_wtime() - st_time;
    ROS_INFO_THROTTLE(
        1.0,
        "[SpecularQuarantine] held=%d, released=%d, discarded=%d, pending=%d, mode=%s, ramp=%.4f, map_gain=%.4f, weight_gain=%.4f, projection_gain=%.4f",
        specular_quarantine_last_held,
        specular_quarantine_last_released,
        specular_quarantine_last_discarded,
        specular_quarantine_last_pending,
        specular_runtime_mode_name(specular_runtime_mode),
        compute_mirror_map_gain(),
        compute_mirror_map_gain(),
        compute_mirror_weight_gain(),
        compute_mirror_projection_gain()
    );
}

void update_specular_history()
{
    // Empty scans must age the evidence even when there are no new candidates.
    if (specular_frame && (mpaw_temporal || !specular_frame->empty()))
    {
        specular_history.push_back(specular_frame);
    }
    
    // Control history length
    while (specular_history.size() > specular_history_length)
    {
        specular_history.pop_front();
    }
    
    // Clear and rebuild history cloud with temporal decay
    specular_history_cloud->clear();
    int frame_count = specular_history.size();
    for (int i = 0; i < frame_count; i++)
    {
        auto &frame = specular_history[i];
        if (frame && !frame->empty())
        {
            // Temporal decay: newer frames have higher weight
            float decay_factor = static_cast<float>(i + 1) / frame_count;  // 1/frame_count to 1.0
            
            for (auto &pt : frame->points)
            {
                PointType decayed_pt = pt;
                if (mpaw_temporal)
                    decayed_pt.curvature = frame_count - 1 - i;
                else
                    decayed_pt.intensity *= decay_factor;
                specular_history_cloud->push_back(decayed_pt);
            }
        }
    }
}

vector<PointCloudXYZI::Ptr> extract_specular_clusters()
{
    vector<PointCloudXYZI::Ptr> clusters;
    
    if (specular_history_cloud->empty() ||
        (mpaw_temporal && specular_history_cloud->size() < static_cast<size_t>(specular_min_cluster_size)))
    {
        return clusters;
    }
    
    // PCL Euclidean clustering
    pcl::search::KdTree<PointType>::Ptr tree(new pcl::search::KdTree<PointType>);
    tree->setInputCloud(specular_history_cloud);
    
    vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<PointType> ec;
    ec.setClusterTolerance(specular_cluster_tolerance);  // Distance tolerance
    ec.setMinClusterSize(specular_min_cluster_size);     // Minimum cluster size
    ec.setMaxClusterSize(specular_max_cluster_size);  // Maximum cluster size
    ec.setSearchMethod(tree);
    ec.setInputCloud(specular_history_cloud);
    ec.extract(cluster_indices);
    
    // Extract clusters
    for (auto &indices : cluster_indices)
    {
        PointCloudXYZI::Ptr cluster(new PointCloudXYZI());
        for (auto &idx : indices.indices)
        {
            cluster->push_back(specular_history_cloud->points[idx]);
        }
        clusters.push_back(cluster);
    }
    
    return clusters;
}

void update_confirmed_specular_planes(const vector<SpecularPlane> &detected_planes)
{
    vector<SpecularPlane> updated;
    vector<bool> tracked_matched(tracked_specular_planes.size(), false);

    for (const auto &curr : detected_planes)
    {
        bool matched = false;
        Eigen::Vector3f n1(curr.coefficients.x(), curr.coefficients.y(), curr.coefficients.z());
        n1.normalize();

        for (size_t old_idx = 0; old_idx < tracked_specular_planes.size(); old_idx++)
        {
            if (tracked_matched[old_idx]) continue;

            const auto &old = tracked_specular_planes[old_idx];
            Eigen::Vector3f n2(old.coefficients.x(), old.coefficients.y(), old.coefficients.z());
            n2.normalize();

            float cosang = fabs(n1.dot(n2));
            cosang = std::min(1.0f, std::max(-1.0f, cosang));
            float angle_deg = acos(cosang) * 180.0f / M_PI;

            float dist = (curr.centroid.head<3>() - old.centroid.head<3>()).norm();

            if (angle_deg < specular_match_angle_deg && dist < specular_match_dist)
            {
                SpecularPlane merged = curr;
                merged.stable_count = old.stable_count + 1;
                updated.push_back(merged);
                tracked_matched[old_idx] = true;
                matched = true;
                break;
            }
        }

        if (!matched)
        {
            SpecularPlane fresh = curr;
            fresh.stable_count = 1;
            updated.push_back(fresh);
        }
    }

    for (size_t i = 0; i < tracked_specular_planes.size(); i++)
    {
        if (!tracked_matched[i] && tracked_specular_planes[i].stable_count > 1)
        {
            SpecularPlane decayed = tracked_specular_planes[i];
            decayed.stable_count -= 1;
            updated.push_back(decayed);
        }
    }

    tracked_specular_planes.swap(updated);
    confirmed_specular_planes.clear();
    for (const auto &p : tracked_specular_planes)
    {
        if (p.stable_count >= specular_confirm_min_stable)
            confirmed_specular_planes.push_back(p);
    }
}

void purge_mirror_occluded_points_from_map()
{
    PointVector().swap(ikdtree.PCL_Storage);
    ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);

    PointVector kept_points;
    kept_points.reserve(ikdtree.PCL_Storage.size());

    for (const auto &pt : ikdtree.PCL_Storage)
    {
        Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));

        if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
            continue;

        if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
            continue;

        kept_points.push_back(pt);
    }

    if (kept_points.size() < static_cast<size_t>(specular_min_map_keep_points))
    {
        ROS_WARN_THROTTLE(1.0, "Skip mirror map purge: only %zu points would remain.", kept_points.size());
        return;
    }

    ikdtree.Build(kept_points);
}

void extract_specular_planes(const vector<PointCloudXYZI::Ptr> &clusters)
{
    specular_planes.clear();

    for (auto &cluster : clusters)
    {
        if (cluster->size() < specular_min_plane_points) continue;

        pcl::SACSegmentation<PointType> seg;
        pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

        seg.setOptimizeCoefficients(true);
        seg.setModelType(pcl::SACMODEL_PLANE);
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(specular_plane_distance_threshold);
        seg.setInputCloud(cluster);
        seg.segment(*inliers, *coefficients);

        if (inliers->indices.size() < specular_min_plane_points) continue;

        mpaw::Support support;
        if (mpaw_temporal)
        {
            support = mpaw::scanSupport(*cluster, inliers->indices, specular_history_length);
            if (support.scans < specular_confirm_min_stable) continue;
        }

        float total_score = 0.0f;
        for (auto &idx : inliers->indices)
            total_score += cluster->points[idx].intensity;
        float avg_score = total_score / inliers->indices.size();

        if (avg_score < specular_plane_score_threshold) continue;

        Eigen::Vector4f centroid(0, 0, 0, 0);
        Eigen::Vector4f bbox_min(FLT_MAX, FLT_MAX, FLT_MAX, 0);
        Eigen::Vector4f bbox_max(-FLT_MAX, -FLT_MAX, -FLT_MAX, 0);

        for (auto &idx : inliers->indices)
        {
            const PointType &pt = cluster->points[idx];
            centroid += Eigen::Vector4f(pt.x, pt.y, pt.z, 0);
            bbox_min = bbox_min.cwiseMin(Eigen::Vector4f(pt.x, pt.y, pt.z, 0));
            bbox_max = bbox_max.cwiseMax(Eigen::Vector4f(pt.x, pt.y, pt.z, 0));
        }
        centroid /= inliers->indices.size();

        Eigen::Vector3f n(coefficients->values[0], coefficients->values[1], coefficients->values[2]);
        n.normalize();

        Eigen::Vector3f u_dir, v_dir;
        build_plane_basis(n, u_dir, v_dir);

        float u_min = FLT_MAX, u_max = -FLT_MAX;
        float v_min = FLT_MAX, v_max = -FLT_MAX;

        Eigen::Vector3f c = centroid.head<3>();
        for (auto &idx : inliers->indices)
        {
            Eigen::Vector3f p(cluster->points[idx].x, cluster->points[idx].y, cluster->points[idx].z);
            Eigen::Vector3f rel = p - c;
            float u = rel.dot(u_dir);
            float v = rel.dot(v_dir);
            u_min = std::min(u_min, u);
            u_max = std::max(u_max, u);
            v_min = std::min(v_min, v);
            v_max = std::max(v_max, v);
        }

        float width = u_max - u_min;
        float height = v_max - v_min;
        if (width < specular_min_plane_width || height < specular_min_plane_height)
            continue;

        SpecularPlane plane;
        plane.coefficients = Eigen::Vector4f(coefficients->values[0], coefficients->values[1],
                                             coefficients->values[2], coefficients->values[3]);
        plane.centroid = centroid;
        plane.bbox_min = bbox_min;
        plane.bbox_max = bbox_max;
        plane.avg_score = avg_score;
        plane.point_count = inliers->indices.size();
        plane.u_dir = u_dir;
        plane.v_dir = v_dir;
        plane.u_min = u_min;
        plane.u_max = u_max;
        plane.v_min = v_min;
        plane.v_max = v_max;
        if (mpaw_temporal)
        {
            plane.stable_count = support.scans;
            plane.newest_age = support.age;
        }

        specular_planes.push_back(plane);
    }

    // The support count already spans distinct input scans. Repeated fits of
    // the same window must never increase it or extend a plane's lifetime.
    if (mpaw_temporal)
        confirmed_specular_planes = specular_planes;
    else
        update_confirmed_specular_planes(specular_planes);
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFull, const PointCloudXYZI::Ptr & laserCloudCleaned, const ros::Publisher & pubLaserCloudCleaned)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        // Filter occluded points for full cloud
        PointCloudXYZI::Ptr laserCloudWorldFiltered(new PointCloudXYZI());
        Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));

        for (const auto &pt : laserCloudWorld->points)
        {
        bool specular_map_suppression_active =
            specular_map_suppression_active_now() ||
            specular_confirmed_map_active_now();
            if (specular_map_suppression_active)
            {
                if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
                    continue;

                if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
                    continue;
            }

            laserCloudWorldFiltered->push_back(pt);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorldFiltered, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);

        // Filter cleaned cloud
        PointCloudXYZI::Ptr laserCloudCleanedFiltered(new PointCloudXYZI());
        for (const auto &pt : *laserCloudCleaned)
        {
            bool specular_map_suppression_active =
                specular_map_suppression_active_now() ||
                specular_confirmed_map_active_now();
            if (specular_map_suppression_active)
            {
                if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
                    continue;

                if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
                    continue;
            }

            laserCloudCleanedFiltered->push_back(pt);
        }

        // Publish cleaned cloud (already in world frame)
        sensor_msgs::PointCloud2 laserCloudCleanedMsg;
        pcl::toROSMsg(*laserCloudCleanedFiltered, laserCloudCleanedMsg);
        laserCloudCleanedMsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudCleanedMsg.header.frame_id = "camera_init";
        pubLaserCloudCleaned.publish(laserCloudCleanedMsg);

        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(const ros::Publisher & pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_map(const ros::Publisher & pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

void publish_cleaned_map(const ros::Publisher & pubLaserCloudCleanedMap)
{
    sensor_msgs::PointCloud2 laserCloudMapCleaned;
    pcl::toROSMsg(*featsFromCleanedMap, laserCloudMapCleaned);
    laserCloudMapCleaned.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMapCleaned.header.frame_id = "camera_init";
    pubLaserCloudCleanedMap.publish(laserCloudMapCleaned);
}

void publish_specular_frame(const ros::Publisher & pubSpecularFrame)
{
    if (!specular_frame || specular_frame->empty()) return;
    
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(*specular_frame, cloud_msg);
    cloud_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
    cloud_msg.header.frame_id = "camera_init";
    pubSpecularFrame.publish(cloud_msg);
}

void publish_specular_history(const ros::Publisher & pubSpecularHistory)
{
    if (specular_history_cloud->empty()) return;
    
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(*specular_history_cloud, cloud_msg);
    cloud_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
    cloud_msg.header.frame_id = "camera_init";
    pubSpecularHistory.publish(cloud_msg);
}

void publish_specular_planes(const ros::Publisher & pubSpecularPlanes)
{
    // Clear previous markers
    visualization_msgs::Marker delete_marker;
    delete_marker.header.frame_id = "camera_init";
    delete_marker.header.stamp = ros::Time().fromSec(lidar_end_time);
    delete_marker.ns = "specular_planes";
    delete_marker.id = 0;
    delete_marker.action = visualization_msgs::Marker::DELETEALL;
    pubSpecularPlanes.publish(delete_marker);
    
    static int marker_id = 0;
    
    for (auto &plane : specular_planes)
    {
        visualization_msgs::Marker marker;
        marker.header.frame_id = "camera_init";
        marker.header.stamp = ros::Time().fromSec(lidar_end_time);
        marker.ns = "specular_planes";
        marker.id = marker_id++;
        marker.type = visualization_msgs::Marker::CUBE;
        marker.action = visualization_msgs::Marker::ADD;
        
        // Set position and orientation from plane normal
        marker.pose.position.x = plane.centroid.x();
        marker.pose.position.y = plane.centroid.y();
        marker.pose.position.z = plane.centroid.z();
        
        // Create quaternion from plane normal
        Eigen::Vector3f normal(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        normal.normalize();
        Eigen::Vector3f up(0, 0, 1);
        Eigen::Vector3f axis = up.cross(normal);
        float angle = acos(up.dot(normal));
        if (axis.norm() > 1e-6) {
            axis.normalize();
            marker.pose.orientation.x = axis.x() * sin(angle/2);
            marker.pose.orientation.y = axis.y() * sin(angle/2);
            marker.pose.orientation.z = axis.z() * sin(angle/2);
            marker.pose.orientation.w = cos(angle/2);
        } else {
            marker.pose.orientation.w = 1.0;
        }
        
        // Set size based on bounding box
        marker.scale.x = plane.bbox_max.x() - plane.bbox_min.x();
        marker.scale.y = plane.bbox_max.y() - plane.bbox_min.y();
        marker.scale.z = 0.01;  // Thin plane
        
        // Color based on average score
        marker.color.r = plane.avg_score;
        marker.color.g = 0.0;
        marker.color.b = 1.0 - plane.avg_score;
        marker.color.a = 0.7;
        
        marker.lifetime = ros::Duration(1.0);
        
        pubSpecularPlanes.publish(marker);
    }
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    if (observability_enable) observability_analyzer.reset();
    if (baseline_diagnostics) ++baseline_measurement_calls;
    std::vector<phase6::Candidate> phase6_candidates;
    std::vector<Eigen::Vector4f> phase6_planes;
    if (phase6::enabled)
    {
        phase6_candidates.resize(feats_down_size);
        phase6_planes.resize(feats_down_size);
    }
    auto phase6_measurement = [&](bool valid)
    {
        if (!phase6::enabled) return;
        const Eigen::MatrixXd empty_H(0,12);
        const Eigen::VectorXd empty_h(0);
        phase6::iteration(baseline_frame_index, Measures.lidar_end_time, baseline_measurement_calls,
                          valid, ekfom_data.converge, Measures.lidar->size(), feats_down_size, phase6_candidates,
                          valid ? ekfom_data.h_x : empty_H, valid ? ekfom_data.h : empty_h,
                          LASER_POINT_COV, s.rot.toRotationMatrix(), s.pos);
        const bool sample_frame = baseline_frame_index==100 || baseline_frame_index==400 ||
            baseline_frame_index==900 || baseline_frame_index==1500 || baseline_frame_index==2100 ||
            baseline_frame_index==2700 || baseline_frame_index==3350;
        if (valid && sample_frame)
        {
            std::vector<int> accepted;
            for(int index=0; index<feats_down_size; ++index)
                if(phase6_candidates[index].reason==5) accepted.push_back(index);
            const int stride = std::max(1,static_cast<int>(accepted.size())/30);
            Eigen::MatrixXd samples((accepted.size()+stride-1)/stride,34);
            int output_row=0;
            for(int row=0; row<static_cast<int>(accepted.size()); row+=stride)
            {
                const int index=accepted[row];
                const auto &body=feats_down_body->points[index];
                const auto &world=feats_down_world->points[index];
                const auto &plane=phase6_planes[index];
                samples(output_row,0)=index;
                samples.block<1,3>(output_row,1) << body.x,body.y,body.z;
                samples.block<1,3>(output_row,4) << world.x,world.y,world.z;
                samples.block<1,4>(output_row,7)=plane.transpose().cast<double>();
                samples(output_row,11)=ekfom_data.h[row];
                samples.block<1,6>(output_row,12)=ekfom_data.h_x.block<1,6>(row,0);
                for(int neighbor=0; neighbor<5; ++neighbor)
                {
                    const auto &point=Nearest_Points[index][neighbor];
                    samples.block<1,3>(output_row,18+neighbor*3) << point.x,point.y,point.z;
                }
                samples(output_row,33)=0;
                ++output_row;
            }
            phase6::samples(baseline_frame_index,Measures.lidar_end_time,baseline_measurement_calls,samples.leftCols(33));
        }
    };
    const bool audit_first_iteration = geometry_audit_enabled && baseline_measurement_calls == 1;
    vector<unsigned char> geometry_audit_current_rejection;
    if (geometry_audit_enabled) geometry_audit_current_rejection.assign(feats_down_size, 0);
    auto set_geometry_reason = [&](int index, unsigned char reason)
    {
        if (geometry_audit_enabled) geometry_audit_current_rejection[index] = reason;
        if (audit_first_iteration) geometry_audit_rejection[index] = reason;
    };
    if (audit_first_iteration)
    {
        geometry_audit_first_measurement_call = baseline_measurement_calls;
        geometry_audit_rejection.assign(feats_down_size, 0);
        std::fill(geometry_audit_last_counts, geometry_audit_last_counts + 6, 0);
        std::fill(geometry_audit_last_search_counts, geometry_audit_last_search_counts + 6, 0);
        geometry_audit_last_search_iteration = 0;
        geometry_audit_max_neighbor_distance_sq.assign(feats_down_size, 0.0f);
        geometry_audit_neighbor_sqdist.assign(feats_down_size, vector<float>());
        geometry_audit_neighbor_points.assign(feats_down_size, vector<PointType>());
        geometry_audit_support_sqdist.clear();
        geometry_audit_support_points.clear();
        if (geometry_audit_support_enabled && geometry_audit_frame_selected())
        {
            geometry_audit_support_sqdist.assign(feats_down_size, vector<float>());
            geometry_audit_support_points.assign(feats_down_size, vector<PointType>());
        }
        geometry_audit_plane_coefficients.assign(feats_down_size, Eigen::Vector4f::Zero());
        geometry_audit_plane_max_residual.assign(feats_down_size, 0.0f);
        geometry_audit_residual_metric.assign(feats_down_size, 0.0f);
    }
    double match_start = omp_get_wtime();
    int runtime_mode_this_frame = SPECULAR_RUNTIME_NORMAL;
    if (specular_enable)
    {
        runtime_mode_this_frame = specular_auto_mode_enable ?
            specular_runtime_mode :
            SPECULAR_RUNTIME_MIRROR;
    }
    double mirror_map_gain_this_frame = compute_mirror_map_gain();
    double mirror_weight_gain_this_frame = compute_mirror_weight_gain();
    double mirror_projection_gain_this_frame = compute_mirror_projection_gain();
    bool mirror_geometry_active =
        runtime_mode_this_frame == SPECULAR_RUNTIME_MIRROR &&
        mirror_projection_gain_this_frame > 1e-6;
    bool mirror_weight_active =
        (runtime_mode_this_frame == SPECULAR_RUNTIME_MIRROR_PREARM ||
         runtime_mode_this_frame == SPECULAR_RUNTIME_MIRROR) &&
        mirror_weight_gain_this_frame > 1e-6;
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0;
    last_adaptive_obs.clear();
    
    // Effective point indices and specular frame
    vector<int> effective_indices; 

    // Vectors to store dynamic scores
    vector<double> residual_scores(feats_down_size, 0.0);
    vector<double> nn_spread_scores(feats_down_size, 0.0); 
    vector<double> symmetry_scores(feats_down_size, 0.0);
    vector<double> reflection_scores(feats_down_size, 0.0);
    vector<bool> reflection_used(feats_down_size, false);
    vector<Eigen::Vector3d> reflection_normals(feats_down_size, Eigen::Vector3d::Zero());
    vector<bool> is_high_specular(feats_down_size, false); 
    vector<double> plane_sigmas(feats_down_size, 0.0);
    vector<double> linearity_scores(feats_down_size, 0.0);
    vector<double> planarity_scores(feats_down_size, 0.0);
    vector<double> scattering_scores(feats_down_size, 0.0);
    vector<double> incidence_scores(feats_down_size, 0.0);
    vector<NoiseVoxelKey> adaptive_keys(feats_down_size);
    vector<char> adaptive_key_valid(feats_down_size, 0);

    fused_scores.resize(feats_down_size);
    fused_scores.assign(feats_down_size, 0.0); 
    adaptive_weights.resize(feats_down_size);
    adaptive_weights.assign(feats_down_size, 1.0);
    adaptive_noise_scores.resize(feats_down_size);
    adaptive_noise_scores.assign(feats_down_size, 0.0);

    int valid_map_points = ikdtree.validnum();
    if (ikdtree.Root_Node == nullptr ||
        (valid_map_points >= 0 && valid_map_points < NUM_MATCH_POINTS))
    {
        ekfom_data.valid = false;
        phase6_measurement(false);
        ROS_WARN_THROTTLE(1.0, "No valid map points for lidar update.");
        return;
    }

    V3D lidar_pos_curr = s.rot * s.offset_T_L_I + s.pos;
    Eigen::Vector3d current_lidar_origin(lidar_pos_curr(0), lidar_pos_curr(1), lidar_pos_curr(2));

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        phase6::Candidate *phase6_candidate = phase6::enabled ? &phase6_candidates[i] : nullptr;
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        PointType match_point_world = point_world;
        if (specular_pose_opt_enable &&
            specular_enable &&
            !confirmed_specular_planes.empty() &&
            (mirror_geometry_active ||
             specular_auto_mode_enable))
        {
            MirrorProjection projection = project_point_through_mirror(point_world, current_lidar_origin);
            if (projection.valid && projection.score >= specular_pose_opt_min_score)
            {
                if (mirror_geometry_active)
                {
                    match_point_world.x =
                        static_cast<float>((1.0 - mirror_projection_gain_this_frame) * point_world.x +
                                           mirror_projection_gain_this_frame * projection.point.x);
                    match_point_world.y =
                        static_cast<float>((1.0 - mirror_projection_gain_this_frame) * point_world.y +
                                           mirror_projection_gain_this_frame * projection.point.y);
                    match_point_world.z =
                        static_cast<float>((1.0 - mirror_projection_gain_this_frame) * point_world.z +
                                           mirror_projection_gain_this_frame * projection.point.z);
                    match_point_world.intensity = point_world.intensity;
                }
                reflection_used[i] = true;
                reflection_normals[i] = projection.normal;
                reflection_scores[i] = projection.score;
            }
        }

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(match_point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            if (phase6_candidate)
            {
                phase6_candidate->searched=true;
                phase6_candidate->neighbors_complete=points_near.size()>=NUM_MATCH_POINTS;
                phase6_candidate->reason=points_near.size()<NUM_MATCH_POINTS ? 1 : pointSearchSqDis[NUM_MATCH_POINTS-1]>5 ? 2 : 0;
                if(phase6_candidate->neighbors_complete) phase6_candidate->neighbor_distance_sq=pointSearchSqDis[NUM_MATCH_POINTS-1];
            }
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
            if (geometry_audit_enabled)
            {
                set_geometry_reason(i, points_near.size() < NUM_MATCH_POINTS ? 1 :
                                       pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? 2 : 0);
            }
            if (audit_first_iteration)
            {
                geometry_audit_neighbor_points[i].assign(points_near.begin(), points_near.end());
                if (points_near.size() >= NUM_MATCH_POINTS)
                {
                    geometry_audit_max_neighbor_distance_sq[i] = pointSearchSqDis[NUM_MATCH_POINTS - 1];
                    geometry_audit_neighbor_sqdist[i].assign(pointSearchSqDis.begin(), pointSearchSqDis.begin() + NUM_MATCH_POINTS);
                }
                else if (!points_near.empty())
                {
                    geometry_audit_neighbor_sqdist[i].assign(pointSearchSqDis.begin(), pointSearchSqDis.begin() + points_near.size());
                }
                if (geometry_audit_support_enabled && geometry_audit_frame_selected())
                {
                    KD_TREE<PointType>::PointVector support_points;
                    vector<float> support_distances;
                    ikdtree.Nearest_Search(match_point_world, 20, support_points, support_distances);
                    geometry_audit_support_points[i].assign(support_points.begin(), support_points.end());
                    geometry_audit_support_sqdist[i].assign(support_distances.begin(), support_distances.end());
                }
            }
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (geometry_audit_enabled) set_geometry_reason(i, 3);
        if (phase6_candidate) {phase6_candidate->plane_attempt=true;phase6_candidate->reason=3;}
        bool plane_fit_pass = esti_plane(pabcd, points_near, 0.1f);
        if (!plane_fit_pass && plane_pca_recovery_enable && points_near.size() == NUM_MATCH_POINTS)
        {
            ++plane_pca_qr_fail_count;
            Eigen::Matrix<float, NUM_MATCH_POINTS, 3> neighbor_matrix;
            for (int neighbor_index = 0; neighbor_index < NUM_MATCH_POINTS; ++neighbor_index)
            {
                neighbor_matrix(neighbor_index, 0) = points_near[neighbor_index].x;
                neighbor_matrix(neighbor_index, 1) = points_near[neighbor_index].y;
                neighbor_matrix(neighbor_index, 2) = points_near[neighbor_index].z;
            }
            Eigen::Vector3f centroid = neighbor_matrix.colwise().mean();
            Eigen::Matrix3f covariance = (neighbor_matrix.rowwise() - centroid.transpose()).transpose() *
                                         (neighbor_matrix.rowwise() - centroid.transpose()) / NUM_MATCH_POINTS;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
            if (solver.info() == Eigen::Success)
            {
                const Eigen::Vector3f eigenvalues = solver.eigenvalues();
                const Eigen::Vector3f normal = solver.eigenvectors().col(0);
                const float mu1 = eigenvalues(2);
                const float mu2 = eigenvalues(1);
                const float mu3 = eigenvalues(0);
                bool finite_geometry = normal.allFinite() && std::isfinite(mu1) &&
                                       std::isfinite(mu2) && std::isfinite(mu3) && mu2 > 1e-12f;
                bool stable_geometry = finite_geometry && mu2 / std::max(mu1, 1e-12f) >= 0.1f &&
                                       mu3 / std::max(mu2, 1e-12f) <= 0.2f;
                Eigen::Vector4f pca_plane;
                pca_plane.head<3>() = normal;
                pca_plane(3) = -normal.dot(centroid);
                float max_residual = 0.0f;
                for (int neighbor_index = 0; neighbor_index < NUM_MATCH_POINTS; ++neighbor_index)
                    max_residual = std::max(max_residual, std::abs(pca_plane.head<3>().dot(neighbor_matrix.row(neighbor_index)) + pca_plane(3)));
                bool pca_plane_pass = finite_geometry && max_residual <= 0.1f;
                if (pca_plane_pass) ++plane_pca_plane_pass_count;
                if (pca_plane_pass && stable_geometry) ++plane_pca_quality_pass_count;
                if (pca_plane_pass && stable_geometry)
                {
                    const float pca_pd2 = pca_plane(0) * match_point_world.x + pca_plane(1) * match_point_world.y +
                                          pca_plane(2) * match_point_world.z + pca_plane(3);
                    const float pca_s = 1 - 0.9 * std::abs(pca_pd2) / std::sqrt(p_body.norm());
                    if (pca_s > 0.9f)
                    {
                        pabcd = pca_plane;
                        plane_fit_pass = true;
                        ++plane_pca_recovered_count;
                    }
                }
            }
        }
        if (plane_fit_pass)
        {
            if (phase6_candidate)
            {
                phase6_candidate->plane_success=true;
                phase6_candidate->reason=4;
                phase6_planes[i]=pabcd;
            }
            if (geometry_audit_enabled) set_geometry_reason(i, 4);
            if (audit_first_iteration)
            {
                geometry_audit_plane_coefficients[i] = pabcd;
                for (const auto &neighbor : points_near)
                {
                    float plane_residual = fabs(pabcd(0) * neighbor.x + pabcd(1) * neighbor.y +
                                                pabcd(2) * neighbor.z + pabcd(3));
                    geometry_audit_plane_max_residual[i] = max(geometry_audit_plane_max_residual[i], plane_residual);
                }
            }
            float pd2 = pabcd(0) * match_point_world.x + pabcd(1) * match_point_world.y + pabcd(2) * match_point_world.z + pabcd(3);
            if (phase6_candidate) phase6_candidate->raw_residual=pd2;
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());
            if (audit_first_iteration) geometry_audit_residual_metric[i] = s;

            if (s > 0.9)
            {
                if (phase6_candidate) phase6_candidate->reason=5;
                if (geometry_audit_enabled) set_geometry_reason(i, 5);
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    measurement_search_plane_time += omp_get_wtime() - match_start;
    if (baseline_trace_active())
    {
        std::uint64_t neighbors_hash = UINT64_C(14695981039346656037);
        std::uint64_t chunk_hash = UINT64_C(14695981039346656037);
        for (int index = 0; index < feats_down_size; ++index)
        {
            neighbors_hash = baseline_hash_number(neighbors_hash, point_selected_surf[index]);
            neighbors_hash = baseline_hash_number(neighbors_hash, res_last[index]);
            neighbors_hash = baseline_hash_number(neighbors_hash, static_cast<int>(Nearest_Points[index].size()));
            chunk_hash = baseline_hash_point(chunk_hash, feats_down_world->points[index], false);
            chunk_hash = baseline_hash_number(chunk_hash, static_cast<int>(Nearest_Points[index].size()));
            for (const auto &point : Nearest_Points[index])
            {
                neighbors_hash = baseline_hash_point(neighbors_hash, point, false);
                chunk_hash = baseline_hash_point(chunk_hash, point, false);
            }
            if ((index + 1) % 64 == 0 || index + 1 == feats_down_size)
            {
                ROS_INFO("[BaselineTrace] frame=%d stage=neighbor_chunk stamp=%.17g iteration=%d begin=%d end=%d hash=%016llx",
                         baseline_frame_index, Measures.lidar_beg_time, baseline_measurement_calls,
                         (index / 64) * 64, index + 1, static_cast<unsigned long long>(chunk_hash));
                chunk_hash = UINT64_C(14695981039346656037);
            }
        }
        ROS_INFO("[BaselineTrace] frame=%d stage=neighbors stamp=%.17g iteration=%d hash=%016llx",
                 baseline_frame_index, Measures.lidar_beg_time, baseline_measurement_calls,
                 static_cast<unsigned long long>(neighbors_hash));
    }
    if (observation_trust_config.enable && !observation_trust_frame.frozen())
    {
        double trust_started = omp_get_wtime();
        std::vector<double> trust_residuals(feats_down_size, std::numeric_limits<double>::quiet_NaN());
        std::vector<unsigned char> trust_matched(feats_down_size, 0);
        for (int index = 0; index < feats_down_size; ++index)
        {
            if (!point_selected_surf[index]) continue;
            trust_matched[index] = 1;
            trust_residuals[index] = res_last[index];
        }
        std::vector<observation_trust::ScanEvidence> trust_scan;
        if (observation_trust_matched_scan || observation_trust_residual_gated_scan)
        {
            const double scan_started = omp_get_wtime();
            std::vector<unsigned char> scan_query_mask = trust_matched;
            if (observation_trust_residual_gated_scan)
            {
                for (int index = 0; index < feats_down_size; ++index)
                {
                    if (scan_query_mask[index] &&
                        !observation_trust::residualCanTriggerRisk(trust_residuals[index],
                                                                   observation_trust_config))
                    {
                        scan_query_mask[index] = 0;
                        ++observation_trust_scan_queries_skipped;
                    }
                }
            }
            trust_scan = observation_trust::scanEvidence<PointType>(
                feats_down_body, observation_trust_config, &scan_query_mask);
            observation_trust_scan_ms += (omp_get_wtime() - scan_started) * 1000.0;
            trust_started = omp_get_wtime();
        }
        observation_trust_frame.freeze(trust_residuals, trust_matched,
                                      (observation_trust_matched_scan || observation_trust_residual_gated_scan) ?
                                          &trust_scan : nullptr);
        std::fill(observation_trust_states, observation_trust_states + 3, 0);
        for (int index = 0; index < feats_down_size; ++index)
            ++observation_trust_states[static_cast<int>(observation_trust_frame.at(index).state)];
        observation_trust_freeze_ms = (omp_get_wtime() - trust_started) * 1000.0;
        for (int index = 0; index < feats_down_size; ++index)
        {
            const bool allowed = observation_trust_frame.measurementAllowed(index);
            if (trust_matched[index] && !allowed) ++observation_trust_measurement_rejected;
            audit_observation_trust(index, "evidence", allowed);
        }
    }
    effct_feat_num = 0;
    effective_indices.reserve(feats_down_size);

    double selection_start = omp_get_wtime();
    measurement_last_candidates = std::count(point_selected_surf, point_selected_surf + feats_down_size, true);
    if (measurement_first_candidates == 0) measurement_first_candidates = measurement_last_candidates;
    if (measurement_selection_enable && !measurement_selection_frozen && measurement_last_candidates > 0)
    {
        vector<int> candidates;
        vector<Eigen::Vector3d> points, normals;
        candidates.reserve(measurement_last_candidates);
        points.reserve(measurement_last_candidates);
        normals.reserve(measurement_last_candidates);
        for (int index = 0; index < feats_down_size; ++index)
        {
            if (!point_selected_surf[index]) continue;
            candidates.push_back(index);
            const PointType &point = feats_down_world->points[index];
            const PointType &normal = normvec->points[index];
            points.emplace_back(point.x, point.y, point.z);
            normals.emplace_back(normal.x, normal.y, normal.z);
        }
        measurement_selection_mask.assign(feats_down_size, 0);
        const vector<int> selected = select_measurements(points, normals, measurement_selection_budget,
                                                        measurement_selection_mode == "normal");
        for (int index : selected) measurement_selection_mask[candidates[index]] = 1;
        measurement_frozen_count = selected.size();
        measurement_selection_frozen = true;
    }
    if (measurement_selection_enable) measurement_selection_time += omp_get_wtime() - selection_start;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i] && (!measurement_selection_enable || measurement_selection_mask[i]) &&
            (!observation_trust_config.enable || observation_trust_frame.measurementAllowed(i)))
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            effective_indices.push_back(i);  // Store original index
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (observability_enable)
    {
        Eigen::Matrix3d normal_sum = Eigen::Matrix3d::Zero();
        for (int index : effective_indices)
        {
            const PointType &plane = normvec->points[index];
            const Eigen::Vector3d normal(plane.x, plane.y, plane.z);
            normal_sum.noalias() += normal * normal.transpose();
        }
        observability_analyzer.computePreObservability(normal_sum, effct_feat_num);
        observability_analyzer.result.linearization_position = s.pos;
        observability_analyzer.result.rotation_world_body = s.rot.toRotationMatrix();
    }
    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        phase6_measurement(false);
        ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;

    std::vector<double> residual_values;
    std::vector<double> plane_sigma_values;
    residual_values.reserve(effct_feat_num);
    plane_sigma_values.reserve(effct_feat_num);
    
    // Compute residual, geometry, incidence, and history scores for effective points.
    for (int i = 0; i < effct_feat_num; i++)
    {
        int orig_idx = effective_indices[i];
        
        // Residual score: higher residual -> higher suspicion, normalized by specular_residual_scale
        double residual = res_last[orig_idx];
        residual_scores[orig_idx] = clamp_double(
            residual / std::max(1e-6, specular_residual_scale),
            0.0,
            1.0
        );
        residual_values.push_back(residual);
        
        // NN spread score: compute geometric dispersion of nearest neighbors
        auto &points_near = Nearest_Points[orig_idx];
        Eigen::Vector3d centroid(
            feats_down_world->points[orig_idx].x,
            feats_down_world->points[orig_idx].y,
            feats_down_world->points[orig_idx].z
        );
        if (points_near.size() >= 3)
        {
            centroid.setZero();
            for (auto &pt : points_near)
            {
                centroid += Eigen::Vector3d(pt.x, pt.y, pt.z);
            }
            centroid /= points_near.size();
            
            double dispersion = 0.0;
            for (auto &pt : points_near)
            {
                Eigen::Vector3d diff(pt.x - centroid.x(), pt.y - centroid.y(), pt.z - centroid.z());
                dispersion += diff.squaredNorm();
            }
            dispersion /= points_near.size();
            
            // Normalize dispersion using specular_nn_spread_scale
            nn_spread_scores[orig_idx] = clamp_double(
                dispersion / std::max(1e-6, specular_nn_spread_scale),
                0.0,
                1.0
            );
        }

        Eigen::Vector3d normal_world(
            normvec->points[orig_idx].x,
            normvec->points[orig_idx].y,
            normvec->points[orig_idx].z
        );
        double plane_var = compute_plane_thickness_var(points_near, normal_world, &centroid);
        double plane_sigma = std::sqrt(std::max(0.0, plane_var));
        plane_sigmas[orig_idx] = plane_sigma;
        plane_sigma_values.push_back(plane_sigma);

        LocalGeomFeature geom = compute_local_geom_feature(points_near);
        linearity_scores[orig_idx] = geom.linearity;
        planarity_scores[orig_idx] = geom.planarity;
        scattering_scores[orig_idx] = geom.scattering;

        Eigen::Vector3d p_world(
            feats_down_world->points[orig_idx].x,
            feats_down_world->points[orig_idx].y,
            feats_down_world->points[orig_idx].z
        );
        incidence_scores[orig_idx] = compute_incidence_score(p_world, current_lidar_origin, normal_world);

        NoiseVoxelKey key = make_noise_key(centroid, adaptive_noise_voxel_size);
        adaptive_keys[orig_idx] = key;
        adaptive_key_valid[orig_idx] = 1;
    }

    if (geometry_audit_enabled)
    {
        std::fill(geometry_audit_last_counts, geometry_audit_last_counts + 6, 0);
        for (unsigned char reason : geometry_audit_current_rejection) ++geometry_audit_last_counts[reason];
        if (ekfom_data.converge)
        {
            std::copy(geometry_audit_last_counts, geometry_audit_last_counts + 6, geometry_audit_last_search_counts);
            geometry_audit_last_search_iteration = baseline_measurement_calls;
        }
    }
    if (audit_first_iteration)
    {
        std::fill(geometry_audit_counts, geometry_audit_counts + 6, 0);
        for (unsigned char reason : geometry_audit_rejection) ++geometry_audit_counts[reason];
        if (geometry_audit_frame_selected())
        {
            Eigen::Matrix3d constraint = Eigen::Matrix3d::Zero();
            for (int index : effective_indices)
            {
                const PointType &plane = normvec->points[index];
                Eigen::Vector3d normal(plane.x, plane.y, plane.z);
                normal.normalize();
                constraint.noalias() += normal * normal.transpose();
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(constraint);
            Eigen::Vector3d weakest = solver.eigenvectors().col(0);
            Eigen::Index sign_index;
            weakest.cwiseAbs().maxCoeff(&sign_index);
            if (weakest[sign_index] < 0) weakest = -weakest;
            const string prefix = geometry_audit_output_dir + "/frame_" + to_string(baseline_frame_index);
            ofstream matches(prefix + "_matches.csv");
            matches.precision(17);
            matches << "down_index,body_x,body_y,body_z,world_x,world_y,world_z,normal_x,normal_y,normal_z,plane_sigma,residual_abs,max_neighbor_distance_sq,scan_offset_ms,weak_x,weak_y,weak_z\n";
            for (int index : effective_indices)
            {
                const PointType &body = feats_down_body->points[index];
                const PointType &world = feats_down_world->points[index];
                const PointType &plane = normvec->points[index];
                Eigen::Vector3d normal(plane.x, plane.y, plane.z);
                normal.normalize();
                matches << index << ',' << body.x << ',' << body.y << ',' << body.z << ','
                        << world.x << ',' << world.y << ',' << world.z << ','
                        << normal.x() << ',' << normal.y() << ',' << normal.z() << ','
                        << plane_sigmas[index] << ',' << res_last[index] << ','
                        << geometry_audit_max_neighbor_distance_sq[index] << ',' << body.curvature << ','
                        << weakest.x() << ',' << weakest.y() << ',' << weakest.z() << '\n';
            }
            if (geometry_audit_samples_enabled)
            {
                vector<int> failure_indices;
                vector<int> accepted_indices;
                for (int index = 0; index < feats_down_size; ++index)
                {
                    if (geometry_audit_rejection[index] == 5) accepted_indices.push_back(index);
                    else failure_indices.push_back(index);
                }
                auto select_evenly = [](const vector<int> &indices, size_t limit)
                {
                    vector<int> selected;
                    if (indices.size() <= limit) return indices;
                    selected.reserve(limit);
                    for (size_t sample = 0; sample < limit; ++sample)
                    {
                        size_t position = sample * (indices.size() - 1) / (limit - 1);
                        selected.push_back(indices[position]);
                    }
                    return selected;
                };
                vector<int> sampled_failures = select_evenly(failure_indices, 200);
                vector<int> sampled_accepted = select_evenly(accepted_indices, 100);
                ofstream support;
                if (geometry_audit_support_enabled)
                {
                    support.open(prefix + "_support.csv");
                    support.precision(17);
                    support << "stamp,frame,iteration,sampling_phase,down_index,category,query_x,query_y,query_z,body_x,body_y,body_z,original_neighbors,all_neighbors,all_dist_sq,extra_neighbors,extra_dist_sq,background_count,background_points\n";
                }
                ofstream samples(prefix + "_samples.csv");
                samples.precision(9);
                samples << "down_index,category,query_x,query_y,query_z,region_x,region_y,region_z,neighbor_count,neighbor_dist_sq,neighbor_points,plane_a,plane_b,plane_c,plane_d,plane_max_residual,residual_gate_s,point_residual,scan_offset_ms\n";
                auto write_sample = [&](int index)
                {
                    const PointType &query = feats_down_world->points[index];
                    const auto &neighbors = geometry_audit_neighbor_points[index];
                    const auto &distances = geometry_audit_neighbor_sqdist[index];
                    samples << index << ',' << static_cast<int>(geometry_audit_rejection[index]) << ','
                            << query.x << ',' << query.y << ',' << query.z << ','
                            << static_cast<int>(floor(query.x)) << ',' << static_cast<int>(floor(query.y)) << ','
                            << static_cast<int>(floor(query.z)) << ',' << neighbors.size() << ",\"";
                    for (size_t neighbor_index = 0; neighbor_index < distances.size(); ++neighbor_index)
                    {
                        if (neighbor_index) samples << ';';
                        samples << distances[neighbor_index];
                    }
                    samples << "\",";
                    for (size_t neighbor_index = 0; neighbor_index < neighbors.size(); ++neighbor_index)
                    {
                        if (neighbor_index) samples << '|';
                        samples << neighbors[neighbor_index].x << ':' << neighbors[neighbor_index].y << ':' << neighbors[neighbor_index].z;
                    }
                    const Eigen::Vector4f &plane = geometry_audit_plane_coefficients[index];
                    samples << "\"," << plane(0) << ',' << plane(1) << ',' << plane(2) << ',' << plane(3) << ','
                            << geometry_audit_plane_max_residual[index] << ',' << geometry_audit_residual_metric[index] << ','
                            << res_last[index] << ',' << query.curvature << '\n';
                    if (geometry_audit_support_enabled)
                    {
                        const auto &support_points = geometry_audit_support_points[index];
                        const auto &support_distances = geometry_audit_support_sqdist[index];
                        const PointType &body = feats_down_body->points[index];
                        support << Measures.lidar_beg_time << ',' << baseline_frame_index << ',' << geometry_audit_first_measurement_call << ",pre_map_update," <<
                                index << ',' << static_cast<int>(geometry_audit_rejection[index]) << ','
                                << query.x << ',' << query.y << ',' << query.z << ',' << body.x << ',' << body.y << ',' << body.z << ",\"";
                        for (size_t neighbor_index = 0; neighbor_index < neighbors.size(); ++neighbor_index)
                        {
                            if (neighbor_index) support << '|';
                            support << neighbors[neighbor_index].x << ':' << neighbors[neighbor_index].y << ':' << neighbors[neighbor_index].z;
                        }
                        vector<bool> original_used(neighbors.size(), false);
                        vector<size_t> extra_indices;
                        for (size_t support_index = 0; support_index < support_points.size(); ++support_index)
                        {
                            size_t matched_index = support_points.size();
                            float matched_distance_sq = 1e-7f;
                            for (size_t original_index = 0; original_index < neighbors.size(); ++original_index)
                            {
                                if (original_used[original_index]) continue;
                                const float dx = support_points[support_index].x - neighbors[original_index].x;
                                const float dy = support_points[support_index].y - neighbors[original_index].y;
                                const float dz = support_points[support_index].z - neighbors[original_index].z;
                                const float distance_sq = dx * dx + dy * dy + dz * dz;
                                if (distance_sq <= matched_distance_sq)
                                {
                                    matched_index = original_index;
                                    matched_distance_sq = distance_sq;
                                }
                            }
                            if (matched_index < neighbors.size()) original_used[matched_index] = true;
                            else extra_indices.push_back(support_index);
                        }
                        support << "\",\"";
                        for (size_t neighbor_index = 0; neighbor_index < support_points.size(); ++neighbor_index)
                        {
                            if (neighbor_index) support << '|';
                            support << support_points[neighbor_index].x << ':' << support_points[neighbor_index].y << ':' << support_points[neighbor_index].z;
                        }
                        support << "\",\"";
                        for (size_t neighbor_index = 0; neighbor_index < support_distances.size(); ++neighbor_index)
                        {
                            if (neighbor_index) support << ';';
                            support << support_distances[neighbor_index];
                        }
                        support << "\",\"";
                        for (size_t extra_position = 0; extra_position < extra_indices.size(); ++extra_position)
                        {
                            if (extra_position) support << '|';
                            const auto &point = support_points[extra_indices[extra_position]];
                            support << point.x << ':' << point.y << ':' << point.z;
                        }
                        support << "\",\"";
                        for (size_t extra_position = 0; extra_position < extra_indices.size(); ++extra_position)
                        {
                            if (extra_position) support << ';';
                            support << support_distances[extra_indices[extra_position]];
                        }
                        BoxPointType support_box;
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            support_box.vertex_min[axis] = query.data[axis] - 1.5f;
                            support_box.vertex_max[axis] = query.data[axis] + 1.5f;
                        }
                        KD_TREE<PointType>::PointVector support_background;
                        ikdtree.Box_Search(support_box, support_background);
                        support << "\"," << support_background.size() << ",\"";
                        const size_t background_limit = std::min<size_t>(500, support_background.size());
                        for (size_t background_index = 0; background_index < background_limit; ++background_index)
                        {
                            if (background_index) support << '|';
                            const size_t position = background_index * support_background.size() / background_limit;
                            const auto &background = support_background[position];
                            support << background.x << ':' << background.y << ':' << background.z;
                        }
                        support << "\"\n";
                    }
                };
                for (int index : sampled_failures) write_sample(index);
                for (int index : sampled_accepted) write_sample(index);
            }
            ofstream undistorted(prefix + "_undistorted.csv");
            undistorted.precision(17);
            undistorted << "undist_index,body_x,body_y,body_z,scan_offset_ms\n";
            for (size_t index = 0; index < feats_undistort->size(); ++index)
            {
                const PointType &point = feats_undistort->points[index];
                undistorted << index << ',' << point.x << ',' << point.y << ',' << point.z << ','
                            << point.curvature << '\n';
            }
        }
    }

    const bool first_mpaw_iteration = mpaw_temporal && !mirror_ray_frozen;
    if ((mpaw_temporal || mirror_ray_audit.is_open() || mirror_ray_weight < 1.0) && !mirror_ray_frozen)
    {
        // Associate rays at the first valid linearization and hold the labels for this scan.
        mirror_ray_matches.assign(feats_down_size, 0);
        if (mpaw_temporal) mpaw_surface_risk.assign(feats_down_size, 0.0);
        for (int index : effective_indices)
        {
            const auto &point = feats_down_world->points[index];
            const Eigen::Vector3f position(point.x, point.y, point.z);
            for (const auto &plane : confirmed_specular_planes)
            {
                const float depth = std::abs(plane.coefficients.head<3>().dot(position) +
                                             plane.coefficients.w());
                if (depth >= mirror_ray_min_depth &&
                    finite_plane_ray_hit(point, current_lidar_origin, plane))
                {
                    mirror_ray_matches[index] = 1;
                    break;
                }
                if (mirror_surface_band > 0.0 && depth <= mirror_surface_band)
                {
                    const Eigen::Vector3f relative = position - plane.centroid.head<3>();
                    const float u = relative.dot(plane.u_dir);
                    const float v = relative.dot(plane.v_dir);
                    const double score = compute_fused_specular_score(
                        feats_down_body->points[index].normal_x, residual_scores[index],
                        nn_spread_scores[index], 0.0);
                    if (u >= plane.u_min && u <= plane.u_max && v >= plane.v_min &&
                        v <= plane.v_max && score >= mirror_surface_min_score)
                    {
                        mirror_ray_matches[index] = 2;
                        if (mpaw_temporal)
                        {
                            const double freshness = 1.0 - double(plane.newest_age) / specular_history_length;
                            mpaw_surface_risk[index] = std::max(mpaw_surface_risk[index], freshness);
                        }
                    }
                }
            }
        }
        mirror_ray_frozen = true;
    }
    RobustStat residual_stat = compute_robust_stat(residual_values);
    RobustStat plane_stat = compute_robust_stat(plane_sigma_values);
    SpecularEarlyEvidence early_evidence =
        compute_specular_early_evidence(effective_indices, effct_feat_num);
    
    if (specular_enable && !confirmed_specular_planes.empty())
    {
        for (int orig_idx : effective_indices)
        {
            if (reflection_scores[orig_idx] > 0.0)
            {
                symmetry_scores[orig_idx] = reflection_scores[orig_idx];
            }
            else
            {
                symmetry_scores[orig_idx] = compute_mirror_symmetry_score(feats_down_world->points[orig_idx], current_lidar_origin);
            }
        }
    }

    double solve_start_  = omp_get_wtime();
    reflection_observation_residual_scores = residual_scores;
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);
    std::vector<double> mirror_weights_eff(effct_feat_num, 1.0);
    std::vector<double> candidate_weights_eff(effct_feat_num, 1.0);
    std::vector<double> amnm_raw_metrics(effct_feat_num, 0.0);
    std::vector<double> amnm_raw_risks(effct_feat_num, 0.0);
    std::vector<double> amnm_sparse_risks(effct_feat_num, 0.0);
    std::vector<double> micro_risks(effct_feat_num, 0.0);
    std::vector<char> amnm_blocked_by_mirror(effct_feat_num, 0);
    std::vector<double> mirror_ownership_values;
    mirror_ownership_values.reserve(effct_feat_num);
    int owner_by_reflection = 0;
    int owner_by_scan = 0;
    int owner_by_fused_scan = 0;
    int owner_strong = 0;
    int reflection_used_count = 0;
    double owner_sum = 0.0;

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        int orig_idx = effective_indices[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);
        if (mirror_geometry_active &&
            reflection_used[orig_idx])
        {
            Eigen::Vector3d mirror_n = reflection_normals[orig_idx];
            if (mirror_n.norm() > 1e-6)
            {
                mirror_n.normalize();
                Eigen::Matrix3d reflect_jacobian = Eigen::Matrix3d::Identity() - 2.0 * mirror_n * mirror_n.transpose();
                Eigen::Vector3d map_norm(norm_p.x, norm_p.y, norm_p.z);
                Eigen::Vector3d corrected_norm = reflect_jacobian * map_norm;
                Eigen::Vector3d blended_norm =
                    (1.0 - mirror_projection_gain_this_frame) * map_norm +
                    mirror_projection_gain_this_frame * corrected_norm;
                if (blended_norm.norm() > 1e-6)
                {
                    blended_norm.normalize();
                    norm_vec = V3D(blended_norm.x(), blended_norm.y(), blended_norm.z());
                }
            }
        }

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
        
        // Mirror risk stays separate from AMNM risk.
        double fused_score = 0.0;
        double mirror_weight = 1.0;
        if (specular_enable || reflection_evidence_observe)
        {
            double scan_score = feats_down_body->points[orig_idx].normal_x;
            double residual_score = residual_scores[orig_idx];
            double nn_spread_score = nn_spread_scores[orig_idx];
            double symmetry_score = symmetry_scores[orig_idx];

            fused_score = compute_fused_specular_score(
                scan_score,
                residual_score,
                nn_spread_score,
                symmetry_score
            );
            fused_scores[orig_idx] = fused_score;

            if (specular_measurement_weight_enable &&
                mirror_weight_active &&
                (runtime_mode_this_frame != SPECULAR_RUNTIME_MIRROR_PREARM ||
                 is_strong_specular_quarantine_candidate(
                     feats_down_body->points[orig_idx]
                 )))
            {
                double full_mirror_weight = std::max(specular_min_measurement_weight, 1.0 - fused_score);

                if (reflection_used[orig_idx])
                {
                    double recovered_weight = specular_pose_opt_weight * reflection_scores[orig_idx];
                    full_mirror_weight = std::max(full_mirror_weight, recovered_weight);
                    full_mirror_weight = std::min(1.0, full_mirror_weight);
                }
                mirror_weight =
                    (1.0 - mirror_weight_gain_this_frame) +
                    mirror_weight_gain_this_frame * full_mirror_weight;
                mirror_weight = clamp_double(mirror_weight, specular_min_measurement_weight, 1.0);
            }

            // Generate specular frame point if fused_score > threshold.
            // This remains mirror-only; AMNM risk must not change specular statistics.
            if (fused_score > 0.35 && (!mpaw_temporal || first_mpaw_iteration))
            {
                PointType spec_pt;
                spec_pt.x = feats_down_world->points[orig_idx].x;
                spec_pt.y = feats_down_world->points[orig_idx].y;
                spec_pt.z = feats_down_world->points[orig_idx].z;
                spec_pt.intensity = fused_score;
                specular_frame->push_back(spec_pt);
                if (runtime_mode_this_frame == SPECULAR_RUNTIME_MIRROR &&
                    specular_confirmed_map_active_now())
                {
                    is_high_specular[orig_idx] = true;
                }
            }
        }

        double raw_metric = 0.0;
        bool blocked_by_mirror = false;
        double mirror_ownership = 0.0;
        if (specular_enable)
        {
            const PointType &body_pt = feats_down_body->points[orig_idx];
            if (adaptive_noise_ownership_mode == "confirmed_only")
            {
                mirror_ownership = reflection_used[orig_idx] ? 1.0 : 0.0;
            }
            else
            {
                bool near_confirmed_mirror_plane =
                    !confirmed_specular_planes.empty() &&
                    is_point_on_mirror_surface(
                        feats_down_world->points[orig_idx],
                        confirmed_specular_planes
                    );
                mirror_ownership = compute_mirror_ownership_score(
                    body_pt,
                    fused_score,
                    reflection_used[orig_idx],
                    near_confirmed_mirror_plane
                );
            }

            double scan_score = clamp_double(body_pt.normal_x, 0.0, 1.0);
            double intensity_score = clamp_double(body_pt.normal_y, 0.0, 1.0);
            double range_jump_score = clamp_double(body_pt.normal_z, 0.0, 1.0);

            if (reflection_used[orig_idx])
            {
                owner_by_reflection++;
                reflection_used_count++;
            }
            if (scan_score > adaptive_noise_owner_scan_strong_thr &&
                intensity_score > adaptive_noise_owner_aux_thr &&
                range_jump_score > adaptive_noise_owner_aux_thr)
            {
                owner_by_scan++;
            }
            if (fused_score > adaptive_noise_owner_fused_thr &&
                scan_score > adaptive_noise_owner_fused_scan_thr)
            {
                owner_by_fused_scan++;
            }
        }

        if (!adaptive_noise_apply_to_mirror &&
            mirror_ownership >= adaptive_noise_owner_block_thr)
        {
            blocked_by_mirror = true;
        }

        if (mirror_ownership >= adaptive_noise_owner_block_thr) owner_strong++;
        owner_sum += mirror_ownership;
        mirror_ownership_values.push_back(mirror_ownership);

        double ownership_scale = 1.0;
        if (!adaptive_noise_apply_to_mirror)
        {
            if (adaptive_noise_soft_mirror_ownership)
            {
                ownership_scale = clamp_double(1.0 - mirror_ownership, 0.0, 1.0);
                ownership_scale = std::pow(
                    ownership_scale,
                    adaptive_noise_owner_soft_power
                );
            }
        }

        if (adaptive_noise_enable && !blocked_by_mirror)
        {
            double residual_metric = 0.0;
            double plane_metric = 0.0;

            if (adaptive_noise_use_residual)
            {
                residual_metric = robust_upper_metric(
                    res_last[orig_idx],
                    residual_stat,
                    adaptive_noise_residual_start_k,
                    adaptive_noise_residual_full_k
                );
            }

            if (adaptive_noise_use_plane)
            {
                plane_metric = robust_upper_metric(
                    plane_sigmas[orig_idx],
                    plane_stat,
                    adaptive_noise_plane_start_k,
                    adaptive_noise_plane_full_k
                );
            }

            if (adaptive_noise_use_residual && adaptive_noise_use_plane)
            {
                if (residual_metric > adaptive_noise_risk_gate &&
                    plane_metric > adaptive_noise_plane_gate)
                {
                    raw_metric = residual_metric;
                }
            }
            else if (adaptive_noise_use_residual)
            {
                if (residual_metric > adaptive_noise_risk_gate)
                {
                    raw_metric = residual_metric;
                }
            }
            else if (adaptive_noise_use_plane)
            {
                if (!adaptive_noise_plane_gate_only &&
                    plane_metric > adaptive_noise_risk_gate)
                {
                    raw_metric = plane_metric;
                }
            }

            raw_metric *= ownership_scale;
        }

        mirror_weights_eff[i] = mirror_weight;
        candidate_weights_eff[i] = mirror_weight;
        amnm_raw_metrics[i] = raw_metric;
        amnm_raw_risks[i] = clamp_double(raw_metric, 0.0, 1.0);
        amnm_blocked_by_mirror[i] = blocked_by_mirror ? 1 : 0;
    }

    std::vector<AmnmRiskItem> risk_items;
    risk_items.reserve(effct_feat_num);
    std::vector<double> raw_metric_values;
    raw_metric_values.reserve(effct_feat_num);
    for (int i = 0; i < effct_feat_num; i++)
    {
        double metric = amnm_raw_metrics[i];
        if (metric > 0.0)
        {
            raw_metric_values.push_back(metric);
        }
        if (metric > adaptive_noise_sparse_min_metric)
        {
            risk_items.push_back(AmnmRiskItem{i, metric});
        }
    }

    std::sort(
        risk_items.begin(),
        risk_items.end(),
        [](const AmnmRiskItem &a, const AmnmRiskItem &b)
        {
            return a.metric > b.metric;
        }
    );

    int raw_active_count = static_cast<int>(risk_items.size());
    double raw_active_ratio = static_cast<double>(raw_active_count) /
                              static_cast<double>(std::max(1, effct_feat_num));

    std::vector<double> pose_infos(effct_feat_num, 0.0);
    std::vector<double> pose_info_values;
    pose_info_values.reserve(effct_feat_num);
    int pose_cols = std::min(6, static_cast<int>(ekfom_data.h_x.cols()));
    for (int i = 0; i < effct_feat_num; i++)
    {
        double info = 0.0;
        for (int c = 0; c < pose_cols; c++)
        {
            double v = ekfom_data.h_x(i, c);
            info += v * v;
        }
        pose_infos[i] = info;
        pose_info_values.push_back(info);
    }
    RobustStat pose_info_stat = compute_robust_stat(pose_info_values);

    int blocked_mirror_count = 0;
    for (int i = 0; i < effct_feat_num; i++)
    {
        if (amnm_blocked_by_mirror[i]) blocked_mirror_count++;
    }

    std::vector<MicroRiskItem> micro_items;
    micro_items.reserve(effct_feat_num);
    if (specular_enable &&
        runtime_mode_this_frame == SPECULAR_RUNTIME_MICRO &&
        specular_micro_enable)
    {
        for (int i = 0; i < effct_feat_num; i++)
        {
            int orig_idx = effective_indices[i];
            const PointType &pt = feats_down_body->points[orig_idx];

            double scan_score = clamp_double(pt.normal_x, 0.0, 1.0);
            double intensity_score = clamp_double(pt.normal_y, 0.0, 1.0);
            double range_score = clamp_double(pt.normal_z, 0.0, 1.0);

            bool direct_reflection =
                scan_score > specular_micro_scan_thr &&
                (intensity_score > specular_micro_intensity_thr ||
                 range_score > specular_micro_range_thr);
            if (!direct_reflection)
                continue;

            double residual_metric = robust_upper_metric(
                res_last[orig_idx],
                residual_stat,
                specular_micro_residual_start_k,
                specular_micro_residual_full_k
            );
            if (residual_metric <= 0.0)
                continue;

            double structure_penalty = 0.0;
            double lin = linearity_scores[orig_idx];
            double pla = planarity_scores[orig_idx];
            double sca = scattering_scores[orig_idx];
            if (lin > adaptive_noise_linearity_guard_thr)
                structure_penalty += specular_micro_structure_soft_k;
            if (pla > adaptive_noise_planarity_keep_thr &&
                sca < adaptive_noise_scattering_bad_thr)
                structure_penalty += specular_micro_structure_soft_k;

            double leverage_score = robust_upper_score(
                pose_infos[i],
                pose_info_stat,
                adaptive_noise_leverage_start_k,
                adaptive_noise_leverage_full_k
            );
            double leverage_penalty = specular_micro_leverage_soft_k * leverage_score;

            double score =
                0.40 * scan_score +
                0.25 * intensity_score +
                0.25 * range_score +
                0.10 * clamp_double(residual_metric, 0.0, 1.0);
            score = score * std::exp(-structure_penalty) * std::exp(-leverage_penalty);

            if (score > 0.05)
            {
                micro_items.push_back(MicroRiskItem{i, score});
            }
        }

        std::sort(
            micro_items.begin(),
            micro_items.end(),
            [](const MicroRiskItem &a, const MicroRiskItem &b)
            {
                return a.score > b.score;
            }
        );

        int micro_k_by_frame = static_cast<int>(
            std::round(static_cast<double>(effct_feat_num) * specular_micro_sparse_max_ratio)
        );
        int micro_k = std::max(specular_micro_sparse_min_points, micro_k_by_frame);
        micro_k = std::min(micro_k, specular_micro_sparse_max_points);
        micro_k = std::min(micro_k, static_cast<int>(micro_items.size()));

        for (int rank = 0; rank < micro_k; rank++)
        {
            int i = micro_items[rank].idx;
            double rank_score = 1.0;
            if (micro_k > 1)
            {
                rank_score = 1.0 -
                    static_cast<double>(rank) /
                    static_cast<double>(micro_k - 1);
            }
            micro_risks[i] = clamp_double(rank_score, 0.2, 1.0);
        }
    }

    int keep_by_raw = static_cast<int>(
        std::round(static_cast<double>(raw_active_count) * adaptive_noise_sparse_keep_ratio)
    );
    int keep_by_frame = static_cast<int>(
        std::round(static_cast<double>(effct_feat_num) * adaptive_noise_sparse_max_ratio)
    );
    int target_k = std::min(keep_by_raw, keep_by_frame);
    target_k = std::max(target_k, adaptive_noise_sparse_min_points);
    target_k = std::min(target_k, adaptive_noise_sparse_max_points);
    target_k = std::min(target_k, raw_active_count);

    double selected_metric_max = 0.0;
    double selected_metric_min = 0.0;
    if (target_k > 0)
    {
        selected_metric_max = risk_items.front().metric;
        selected_metric_min = risk_items[target_k - 1].metric;
    }

    int leverage_guard_count = 0;
    int structure_guard_count = 0;
    for (int rank = 0; rank < target_k; rank++)
    {
        int i = risk_items[rank].idx;
        int orig_idx = effective_indices[i];
        double metric = risk_items[rank].metric;

        double metric_score = 1.0;
        if (selected_metric_max > selected_metric_min + 1e-6)
        {
            metric_score = (metric - selected_metric_min) /
                           (selected_metric_max - selected_metric_min);
        }

        double rank_score = 1.0;
        if (target_k > 1)
        {
            rank_score = 1.0 -
                         static_cast<double>(rank) /
                         static_cast<double>(target_k - 1);
        }

        double sparse_risk = 0.5 * clamp_double(metric_score, 0.0, 1.0) +
                             0.5 * clamp_double(rank_score, 0.0, 1.0);
        sparse_risk = clamp_double(sparse_risk, 0.10, 1.0);

        double leverage_score = 0.0;
        if (adaptive_noise_use_leverage_guard || adaptive_noise_log_leverage)
        {
            leverage_score = robust_upper_score(
                pose_infos[i],
                pose_info_stat,
                adaptive_noise_leverage_start_k,
                adaptive_noise_leverage_full_k
            );
        }
        if (adaptive_noise_use_leverage_guard &&
            sparse_risk > 1e-6 &&
            leverage_score > adaptive_noise_leverage_block_score)
        {
            sparse_risk = 0.0;
            leverage_guard_count++;
        }

        if (adaptive_noise_use_structure_guard && sparse_risk > 1e-6)
        {
            double lin = linearity_scores[orig_idx];
            double pla = planarity_scores[orig_idx];
            double sca = scattering_scores[orig_idx];
            bool is_edge_like = lin > adaptive_noise_linearity_guard_thr;
            bool is_good_plane = pla > adaptive_noise_planarity_keep_thr &&
                                 sca < adaptive_noise_scattering_bad_thr;
            if (is_edge_like || is_good_plane)
            {
                sparse_risk = 0.0;
                structure_guard_count++;
            }
        }

        amnm_sparse_risks[i] = sparse_risk;
    }

    int active_count = 0;
    double active_risk_sum = 0.0;
    std::vector<double> selected_residuals;
    selected_residuals.reserve(target_k);
    PointCloudXYZI::Ptr amnm_selected_points(new PointCloudXYZI());
    int micro_selected_count = 0;
    for (int i = 0; i < effct_feat_num; i++)
    {
        int orig_idx = effective_indices[i];
        double sparse_risk = amnm_sparse_risks[i];
        adaptive_noise_scores[orig_idx] = sparse_risk;

        if (adaptive_noise_enable && sparse_risk > 1e-6)
        {
            active_count++;
            active_risk_sum += sparse_risk;
            selected_residuals.push_back(res_last[orig_idx]);
            double mirror_weight = mirror_weights_eff[i];
            double candidate_weight = mirror_weight * (1.0 - adaptive_noise_drop_max * sparse_risk);
            candidate_weights_eff[i] = clamp_double(
                candidate_weight,
                specular_min_measurement_weight,
                mirror_weight
            );

            PointType p;
            p.x = feats_down_world->points[orig_idx].x;
            p.y = feats_down_world->points[orig_idx].y;
            p.z = feats_down_world->points[orig_idx].z;
            p.intensity = sparse_risk;
            amnm_selected_points->push_back(p);
        }
        if (micro_risks[i] > 1e-6)
        {
            micro_selected_count++;
            adaptive_noise_scores[orig_idx] = std::max(
                adaptive_noise_scores[orig_idx],
                micro_risks[i]
            );

            PointType p;
            p.x = feats_down_world->points[orig_idx].x;
            p.y = feats_down_world->points[orig_idx].y;
            p.z = feats_down_world->points[orig_idx].z;
            p.intensity = micro_risks[i];
            amnm_selected_points->push_back(p);
        }
    }

    double active_ratio = static_cast<double>(active_count) /
                          static_cast<double>(std::max(1, effct_feat_num));
    double sparse_active_ratio = active_ratio;
    double active_risk_mean = active_count > 0 ?
                              active_risk_sum / static_cast<double>(active_count) :
                              0.0;
    double owner_mean = owner_sum / static_cast<double>(std::max(1, effct_feat_num));
    double strong_mirror_ratio = static_cast<double>(owner_strong) /
                                 static_cast<double>(std::max(1, effct_feat_num));
    double reflection_used_ratio = static_cast<double>(reflection_used_count) /
                                   static_cast<double>(std::max(1, effct_feat_num));
    int confirmed_plane_count = static_cast<int>(confirmed_specular_planes.size());
    amnm_mirror_ratio_ema = adaptive_noise_mirror_scene_ema_beta * amnm_mirror_ratio_ema +
                            (1.0 - adaptive_noise_mirror_scene_ema_beta) * strong_mirror_ratio;
    bool mirror_dominant_scene = false;
    if (adaptive_noise_disable_in_mirror_scene)
    {
        mirror_dominant_scene =
            confirmed_plane_count > 0 &&
            reflection_used_ratio > adaptive_noise_reflection_used_ratio_thr;
    }
    double selected_residual_median = selected_residuals.empty() ?
                                      0.0 :
                                      median_of_vector(selected_residuals);
    bool residual_benefit_gate =
        selected_residual_median >
        residual_stat.median + adaptive_noise_selected_residual_gain * residual_stat.mad;

    double amnm_frame_gate = 0.0;
    if (active_ratio >= adaptive_noise_min_active_ratio &&
        active_ratio <= adaptive_noise_max_active_ratio &&
        active_risk_mean >= adaptive_noise_frame_gate_min_risk &&
        residual_benefit_gate &&
        !mirror_dominant_scene)
    {
        amnm_frame_gate = 1.0;
    }
    double temporal_scale = update_amnm_temporal_gate(amnm_frame_gate > 0.5);

    double amnm_gamma = 0.0;
    if (temporal_scale > 1e-6)
    {
        amnm_gamma = temporal_scale * select_amnm_gamma(mirror_weights_eff, candidate_weights_eff);
    }
    amnm_gamma = std::min(amnm_gamma, adaptive_noise_strength_max);
    if (adaptive_noise_discovery_mode)
    {
        amnm_gamma = 0.0;
    }
    double mean_mirror_w = 0.0;
    double mean_candidate_w = 0.0;
    double mean_final_w = 0.0;
    double max_fallback_diff = 0.0;
    // Use the full, unweighted system once. Freeze the result by scan index
    // so rematching cannot move a weight onto a different measurement.
    if (first_mpaw_iteration && !confirmed_specular_planes.empty())
    {
        const auto info = native_direction::characterize(ekfom_data.h_x);
        // Use the same first-iteration associations for all variants. Only
        // the confidence of surface-band observations changes.
        std::vector<float> angular;
        if (mpaw_surface_evidence != "scan" &&
            std::find(mirror_ray_matches.begin(), mirror_ray_matches.end(), 2) != mirror_ray_matches.end())
        {
            const auto values = mpaw::angularOcclusion(*feats_undistort, mpaw_jump_scale);
            angular = mpaw::voxelMeanScores(*feats_undistort, *feats_down_body,
                                            filter_size_surf_min, &values);
        }
        for (int row = 0; row < effct_feat_num; ++row)
        {
            const int index = effective_indices[row];
            if (mirror_ray_matches[index] != 2) continue;
            const double projection = ekfom_data.h_x.block<1, 3>(row, 0).dot(info.weak_direction);
            const float scan = feats_down_body->points[index].normal_x;
            const float evidence = mpaw_surface_evidence == "scan" ? scan :
                (mpaw_surface_evidence == "occlusion" ? angular.at(index) :
                 mpaw::contextualScore(scan, angular.at(index)));
            mpaw_surface_risk[index] = info.valid && info.translation_rank == 3 ?
                mpaw::surfaceRisk(evidence, projection, mpaw_surface_risk[index]) : 0.0;
        }
    }
    int low_weight_count = 0;
    mirror_ray_active_rows = 0;
    mirror_surface_active_rows = 0;
    // A single surface-band match is too weak to justify changing the
    // measurement system until it has persisted across the support history.
    // Dense reflective returns with two or more same-frame matches remain
    // eligible immediately, while isolated normal-scene coincidences do not.
    const int surface_match_count = mirror_ray_frozen ?
        static_cast<int>(std::count(mirror_ray_matches.begin(), mirror_ray_matches.end(), 2)) : 0;
    int surface_support_scans = confirmed_specular_planes.empty() ? 0 : specular_history_length;
    for (const auto &plane : confirmed_specular_planes)
        surface_support_scans = std::min(surface_support_scans, plane.stable_count);
    const bool surface_weighting_confirmed =
        surface_match_count >= 2 || (surface_match_count >= 1 && surface_support_scans >= 8);

    for (int i = 0; i < effct_feat_num; i++)
    {
        int orig_idx = effective_indices[i];
        double final_weight = mirror_weights_eff[i];
        if (runtime_mode_this_frame == SPECULAR_RUNTIME_MICRO &&
            micro_risks[i] > 1e-6)
        {
            double micro_weight = 1.0 - specular_micro_drop_max * micro_risks[i];
            micro_weight = clamp_double(
                micro_weight,
                specular_micro_min_weight,
                1.0
            );
            final_weight = std::min(final_weight, micro_weight);
        }
        else if (amnm_gamma > 1e-6)
        {
            final_weight = mirror_weights_eff[i] -
                           amnm_gamma * (mirror_weights_eff[i] - candidate_weights_eff[i]);
            final_weight = clamp_double(final_weight, specular_min_measurement_weight, 1.0);
        }
        else
        {
            max_fallback_diff = std::max(
                max_fallback_diff,
                std::fabs(final_weight - mirror_weights_eff[i])
            );
        }
        if (mirror_ray_frozen && mirror_ray_matches[orig_idx] == 1)
        {
            final_weight *= mirror_ray_weight;
            ++mirror_ray_active_rows;
        }
        if (mirror_ray_frozen && surface_weighting_confirmed && mirror_ray_matches[orig_idx] == 2)
        {
            double surface_risk = mpaw_temporal ? mpaw_surface_risk[orig_idx] : 1.0;
            if (mirror_surface_residual_scale > 0.0)
            {
                const double scaled = ekfom_data.h(i) / mirror_surface_residual_scale;
                surface_risk *= scaled * scaled / (1.0 + scaled * scaled);
            }
            final_weight *= 1.0 - (1.0 - mirror_ray_weight) * surface_risk;
            ++mirror_surface_active_rows;
        }
        if (robust_control_scale > 0.0)
        {
            const double scaled = ekfom_data.h(i) / robust_control_scale;
            final_weight *= std::max(0.25, 1.0 / (1.0 + scaled * scaled));
        }
        adaptive_weights[orig_idx] = final_weight;

        double sqrt_weight = std::sqrt(final_weight);
        ekfom_data.h_x.row(i) *= sqrt_weight;
        ekfom_data.h(i) *= sqrt_weight;

        mean_mirror_w += mirror_weights_eff[i];
        mean_candidate_w += candidate_weights_eff[i];
        mean_final_w += final_weight;
        if (final_weight < adaptive_noise_low_weight_thr) low_weight_count++;
    }

    mean_mirror_w /= static_cast<double>(std::max(1, effct_feat_num));
    mean_candidate_w /= static_cast<double>(std::max(1, effct_feat_num));
    mean_final_w /= static_cast<double>(std::max(1, effct_feat_num));
    double low_ratio = static_cast<double>(low_weight_count) /
                       static_cast<double>(std::max(1, effct_feat_num));
    double target_mean = compute_amnm_target_mean(mean_mirror_w);
    double owner_p90 = mirror_ownership_values.empty() ?
                       0.0 :
                       percentile_of_vector(mirror_ownership_values, 0.90);
    double owner_p99 = mirror_ownership_values.empty() ?
                       0.0 :
                       percentile_of_vector(mirror_ownership_values, 0.99);
    double metric_p50 = raw_metric_values.empty() ?
                        0.0 :
                        percentile_of_vector(raw_metric_values, 0.50);
    double metric_p85 = raw_metric_values.empty() ?
                        0.0 :
                        percentile_of_vector(raw_metric_values, 0.85);
    double metric_p95 = raw_metric_values.empty() ?
                        0.0 :
                        percentile_of_vector(raw_metric_values, 0.95);
    double metric_p99 = raw_metric_values.empty() ?
                        0.0 :
                        percentile_of_vector(raw_metric_values, 0.99);
    double metric_max = raw_metric_values.empty() ?
                        0.0 :
                        *std::max_element(raw_metric_values.begin(), raw_metric_values.end());

    int next_runtime_mode = SPECULAR_RUNTIME_NORMAL;
    if (specular_enable)
    {
        if (specular_auto_mode_enable)
        {
            bool confirmed_plane_gate =
                confirmed_plane_count >= specular_mirror_mode_min_confirmed_planes;
            bool reflection_gate =
                confirmed_plane_gate &&
                reflection_used_ratio > specular_mirror_mode_reflection_ratio_thr;
            bool plane_fallback_gate =
                specular_mirror_mode_plane_fallback_enable &&
                confirmed_plane_gate;
            bool projection_support_gate =
                reflection_used_ratio > specular_mirror_mode_reflection_ratio_thr;
            bool stable_cluster_gate = early_evidence.confirm_gate;
            bool confirmed_cluster_gate =
                confirmed_plane_gate && stable_cluster_gate;
            bool prearm_gate =
                early_evidence.prearm_gate ||
                reflection_used_ratio > specular_prearm_ratio_thr;

            if (specular_prearm_cooldown_count > 0)
                specular_prearm_cooldown_count--;

            if (reflection_gate || plane_fallback_gate || confirmed_cluster_gate)
            {
                int sticky_seed = std::max(
                    1,
                    specular_mirror_mode_plane_sticky_frames
                );
                specular_mirror_mode_sticky_count = std::max(
                    specular_mirror_mode_sticky_count,
                    sticky_seed
                );
            }
            else if (specular_mirror_mode_sticky_count > 0)
            {
                specular_mirror_mode_sticky_count--;
            }

            bool runtime_mirror_active =
                reflection_gate ||
                plane_fallback_gate ||
                (confirmed_plane_gate && projection_support_gate) ||
                confirmed_cluster_gate ||
                specular_mirror_mode_sticky_count > 0;

            if (runtime_mirror_active)
            {
                next_runtime_mode = SPECULAR_RUNTIME_MIRROR_ACTIVE;
                specular_recover_count = specular_recover_frames;
                specular_prearm_age = 0;
                specular_prearm_cooldown_count = 0;
            }
            else if (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE ||
                     (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_RECOVER &&
                      specular_recover_count > 0))
            {
                next_runtime_mode = SPECULAR_RUNTIME_MIRROR_RECOVER;
                if (specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_ACTIVE)
                    specular_recover_count = specular_recover_frames;
                else
                    specular_recover_count--;
                specular_prearm_age = 0;
            }
            else if (prearm_gate && specular_prearm_cooldown_count == 0)
            {
                specular_prearm_age =
                    specular_runtime_mode == SPECULAR_RUNTIME_MIRROR_PREARM ?
                    specular_prearm_age + 1 : 1;
                if (specular_prearm_age <= specular_prearm_timeout_frames)
                {
                    next_runtime_mode = SPECULAR_RUNTIME_MIRROR_PREARM;
                }
                else
                {
                    next_runtime_mode = specular_micro_enable ?
                        SPECULAR_RUNTIME_MICRO : SPECULAR_RUNTIME_NORMAL;
                    specular_prearm_age = 0;
                    specular_prearm_cooldown_count = specular_prearm_cooldown_frames;
                }
            }
            else if (specular_micro_enable)
            {
                next_runtime_mode = SPECULAR_RUNTIME_MICRO;
                specular_prearm_age = 0;
            }
        }
        else
        {
            next_runtime_mode = SPECULAR_RUNTIME_MIRROR_ACTIVE;
            specular_mirror_mode_sticky_count = 0;
            specular_recover_count = 0;
            specular_prearm_age = 0;
            specular_prearm_cooldown_count = 0;
        }
    }
    else
    {
        specular_mirror_mode_sticky_count = 0;
        specular_recover_count = 0;
        specular_prearm_age = 0;
        specular_prearm_cooldown_count = 0;
    }
    specular_runtime_mode = next_runtime_mode;

    ROS_INFO_THROTTLE(
        1.0,
        "[Runtime] mode=%d, next_mode=%d, confirmed_planes=%d, reflection_ratio=%.5f, micro_candidates=%zu, micro_selected=%d, amnm_selected=%d, gamma=%.4f, mirror_sticky=%d, mirror_ramp=%.4f, state=%s, map_gain=%.4f, weight_gain=%.4f, projection_gain=%.4f, early_count=%d, early_ratio=%.5f, early_cluster=%d, early_cluster_ratio=%.5f, early_ema=%.5f, early_rise=%.5f, early_prearm=%d, early_confirm=%d, prearm_age=%d, prearm_cooldown=%d",
        runtime_mode_this_frame,
        specular_runtime_mode,
        confirmed_plane_count,
        reflection_used_ratio,
        micro_items.size(),
        micro_selected_count,
        active_count,
        amnm_gamma,
        specular_mirror_mode_sticky_count,
        mirror_weight_gain_this_frame,
        specular_runtime_mode_name(specular_runtime_mode),
        mirror_map_gain_this_frame,
        mirror_weight_gain_this_frame,
        mirror_projection_gain_this_frame,
        early_evidence.risk_count,
        early_evidence.risk_ratio,
        early_evidence.cluster_max_count,
        early_evidence.cluster_ratio,
        early_evidence.ema,
        early_evidence.rise,
        early_evidence.prearm_gate ? 1 : 0,
        early_evidence.confirm_gate ? 1 : 0,
        specular_prearm_age,
        specular_prearm_cooldown_count
    );

	    ROS_INFO_THROTTLE(
	        1.0,
	        "[AMNM-v5] raw_ratio=%.4f, sparse_ratio=%.4f, target_k=%d, raw_count=%d, metric_p50=%.3f, p85=%.3f, p95=%.3f, p99=%.3f, max=%.3f, gamma=%.4f, frame_gate=%.1f, temporal=%.3f, discovery=%d, mirror_scene=%d, owner_mean=%.4f, strong_ratio=%.4f, active_risk=%.4f, target_mean=%.4f, mirror=%.4f, candidate=%.4f, final=%.4f, final_minus_mirror=%.8f, low_ratio=%.3f, fallback_diff=%.8f, blocked_mirror=%d/%d, leverage_guard=%d, structure_guard=%d, selected_residual=%.6f, residual_gate=%d, eff=%d, reflection_used=%.4f, confirmed_planes=%d",
	        raw_active_ratio,
	        sparse_active_ratio,
        target_k,
        raw_active_count,
        metric_p50,
        metric_p85,
        metric_p95,
        metric_p99,
        metric_max,
        amnm_gamma,
        amnm_frame_gate,
        temporal_scale,
        adaptive_noise_discovery_mode ? 1 : 0,
        mirror_dominant_scene ? 1 : 0,
        owner_mean,
        strong_mirror_ratio,
        active_risk_mean,
        target_mean,
        mean_mirror_w,
        mean_candidate_w,
        mean_final_w,
        mean_final_w - mean_mirror_w,
        low_ratio,
	        max_fallback_diff,
	        blocked_mirror_count,
	        effct_feat_num,
	        leverage_guard_count,
	        structure_guard_count,
	        selected_residual_median,
	        residual_benefit_gate ? 1 : 0,
	        effct_feat_num,
	        reflection_used_ratio,
	        confirmed_plane_count
	    );
    ROS_INFO_THROTTLE(
        1.0,
        "[AMNM-owner] owner_mean=%.4f, p90=%.4f, p99=%.4f, strong_ratio=%.4f, by_ref=%d, by_scan=%d, by_fused_scan=%d, eff=%d",
        owner_mean,
        owner_p90,
        owner_p99,
        strong_mirror_ratio,
        owner_by_reflection,
        owner_by_scan,
        owner_by_fused_scan,
        effct_feat_num
    );
    if (pubAmnmSelectedPoints.getNumSubscribers() > 0)
    {
        sensor_msgs::PointCloud2 selected_msg;
        pcl::toROSMsg(*amnm_selected_points, selected_msg);
        selected_msg.header.stamp = ros::Time::now();
        selected_msg.header.frame_id = "camera_init";
        pubAmnmSelectedPoints.publish(selected_msg);
    }

    // Row selection is part of the estimator. Writing a CSV must not enable it.
    const bool audit_selection = native_direction_audit.is_open();
    if (audit_selection || native_direction_mode != "off" || (mpaw_temporal && mirror_ray_audit.is_open()))
    {
        const double started = omp_get_wtime();
        const int full_rows = ekfom_data.h_x.rows();
        auto write_information = [&](const native_direction::Information &info, const Eigen::Vector3d &weak)
        {
            native_direction_audit << ',' << info.valid << ',' << info.translation_rank;
            for (int axis = 0; axis < 3; ++axis) native_direction_audit << ',' << info.translation(axis);
            for (int axis = 0; axis < 3; ++axis) native_direction_audit << ',' << info.rotation(axis);
            native_direction_audit << ',' << weak.dot(info.translation_schur * weak);
        };
        std::vector<int> spatial, directional;
        const bool selecting = native_direction_mask.empty();
        const bool needs_schur = selecting && native_direction_mode == "schur";
        const auto full = (audit_selection || needs_schur) ?
            native_direction::characterize(ekfom_data.h_x) : native_direction::Information{};
        native_direction::Information spatial_info, directional_info;
        if (selecting)
        {
            std::vector<Eigen::Vector3d> points, normals;
            for (int row = 0; row < full_rows; ++row)
            {
                const auto &point = feats_down_body->points[effective_indices[row]];
                points.emplace_back(point.x, point.y, point.z);
                normals.push_back(ekfom_data.h_x.block<1, 3>(row, 0).transpose());
            }
            std::vector<int> normal_balanced;
            if (native_direction_mode == "schur")
            {
                MeasurementSelectionPair candidates = select_spatial_and_balanced_measurements(
                    points, normals, native_direction_budget);
                spatial = std::move(candidates.spatial);
                normal_balanced = std::move(candidates.balanced);
            }
            else if (native_direction_mode == "quality")
            {
                std::vector<double> residuals;
                residuals.reserve(full_rows);
                for (int row = 0; row < full_rows; ++row)
                    residuals.push_back(res_last[effective_indices[row]]);
                spatial = native_quality::select(points, residuals, native_direction_budget);
            }
            else spatial = select_measurements(points, normals, native_direction_budget,
                                                native_direction_mode == "normal");
            std::vector<double> local_plane_quality(full_rows, 0.0);
            if (native_direction_mode == "robust")
            {
                for (int row = 0; row < full_rows; ++row)
                {
                    const int original_index = effective_indices[row];
                    const auto &neighbors = Nearest_Points[original_index];
                    if (neighbors.size() < 3)
                    {
                        local_plane_quality[row] = 0.0;
                        continue;
                    }
                    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
                    for (const auto &neighbor : neighbors)
                        centroid += Eigen::Vector3d(neighbor.x, neighbor.y, neighbor.z);
                    centroid /= static_cast<double>(neighbors.size());
                    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
                    for (const auto &neighbor : neighbors)
                    {
                        const Eigen::Vector3d delta = Eigen::Vector3d(neighbor.x, neighbor.y, neighbor.z) - centroid;
                        covariance.noalias() += delta * delta.transpose();
                    }
                    covariance /= static_cast<double>(neighbors.size());
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
                    if (solver.info() != Eigen::Success)
                    {
                        local_plane_quality[row] = 0.0;
                        continue;
                    }
                    const Eigen::Vector3d eigenvalues = solver.eigenvalues().cwiseMax(0.0);
                    const double roughness = eigenvalues(0) / std::max(eigenvalues.sum(), 1e-12);
                    local_plane_quality[row] = std::exp(-roughness / 0.08);
                }
                std::vector<double> residuals(full_rows);
                for (int row = 0; row < full_rows; ++row)
                    residuals[row] = res_last[effective_indices[row]];
                spatial = native_robust::select(points, normals, residuals, local_plane_quality, native_direction_budget);
            }
            // Computing the unused comparison selector is expensive for dense scans.
            if (audit_selection || native_direction_mode == "direction")
            {
                directional = native_direction::select(ekfom_data.h_x, native_direction_budget);
                if (directional.size() != spatial.size()) throw std::runtime_error("native selector failed");
                if (audit_selection)
                    directional_info = native_direction::characterize(native_direction::subset(ekfom_data.h_x, directional));
            }
            if (audit_selection || needs_schur)
                spatial_info = native_direction::characterize(native_direction::subset(ekfom_data.h_x, spatial));
            native_direction_mask.assign(feats_down_size, 0);
            std::vector<int> regional;
            if (native_direction_mode == "region")
            {
                std::vector<native_region::Key> keys;
                for (int row = 0; row < full_rows; ++row)
                {
                    PointType world;
                    pointBodyToWorld_ikfom(&feats_down_body->points[effective_indices[row]], &world, s);
                    const Eigen::Vector3d position(world.x, world.y, world.z);
                    keys.push_back(native_region::key(position, normals[row], -ekfom_data.h(row) - normals[row].dot(position)));
                }
                regional = native_region::select(points, keys, native_direction_budget);
            }
            if (native_direction_mode == "schur")
            {
                const auto balanced_information = native_direction::characterize(
                    native_direction::subset(ekfom_data.h_x, normal_balanced));
                const double spatial_minimum = spatial_info.valid ? spatial_info.translation(0) : 0.0;
                const double balanced_minimum = balanced_information.valid ? balanced_information.translation(0) : 0.0;
                const double relative_gain = (balanced_minimum - spatial_minimum) / std::max(spatial_minimum, 1e-9);
                std::vector<double> absolute_residuals;
                absolute_residuals.reserve(full_rows);
                double residual_scale = 0.0;
                double squared_weight_sum = 0.0;
                for (int row = 0; row < full_rows; ++row)
                    absolute_residuals.push_back(std::abs(static_cast<double>(res_last[effective_indices[row]])));
                std::vector<double> sorted_residuals = absolute_residuals;
                std::nth_element(sorted_residuals.begin(), sorted_residuals.begin() + sorted_residuals.size() / 2,
                                 sorted_residuals.end());
                residual_scale = std::max(1e-4, 1.4826 * sorted_residuals[sorted_residuals.size() / 2]);
                double weight_sum = 0.0;
                for (double residual : absolute_residuals)
                {
                    const double weight = 1.0 / (1.0 + std::pow(residual / residual_scale, 2.0));
                    weight_sum += weight;
                    squared_weight_sum += weight * weight;
                }
                const double effective_sample_size = squared_weight_sum > 0.0 ?
                    weight_sum * weight_sum / squared_weight_sum : 0.0;
                const double adaptive_threshold = std::max(native_schur_minimum_gain_floor,
                    std::min(native_schur_maximum_gain_ceiling, native_schur_minimum_gain *
                        std::sqrt(static_cast<double>(full_rows) /
                                  std::max(effective_sample_size, 1.0))));
                const bool fallback = !spatial_info.valid || !balanced_information.valid ||
                                      native_schur_force_fallback || relative_gain < adaptive_threshold;
                if (native_schur_audit.is_open())
                    native_schur_audit << baseline_frame_index << ',' << std::setprecision(17) << lidar_end_time << ','
                        << full_rows << ',' << spatial.size() << ',' << normal_balanced.size() << ','
                        << spatial_info.valid << ',' << balanced_information.valid << ','
                        << spatial_minimum << ',' << balanced_minimum << ',' << relative_gain << ','
                        << effective_sample_size << ',' << adaptive_threshold << ',' << fallback << '\n';
                if (native_schur_minimum_retention > 0.0)
                {
                    const auto decision = native_direction::adaptiveBudget(
                        full, fallback ? spatial_info : balanced_information, full_rows,
                        native_direction_budget, native_schur_minimum_retention, native_dense_guard);
                    native_schur_use_full_scan = decision.use_full;
                    if (native_schur_budget_audit.is_open())
                        native_schur_budget_audit << baseline_frame_index << ',' << std::setprecision(17)
                            << lidar_end_time << ',' << full_rows << ',' << full.translation(0) << ','
                            << decision.retention << ',' << decision.use_full << ',' << decision.reason << ','
                            << (fallback ? spatial_info : balanced_information).translation(0) << ','
                            << (decision.use_full ? full_rows : static_cast<int>(spatial.size())) << ','
                            << full.translation_rank << ','
                            << (fallback ? spatial_info : balanced_information).translation_rank << std::endl;
                }
                spatial = fallback ? spatial : normal_balanced;
            }
            const auto randomized = native_direction_mode == "random" ?
                native_random::select(full_rows, native_direction_budget, static_cast<unsigned int>(baseline_frame_index)) :
                std::vector<int>();
            const auto &chosen = (native_direction_mode == "spatial" || native_direction_mode == "quality" ||
                                  native_direction_mode == "normal" || native_direction_mode == "schur") ? spatial :
                native_direction_mode == "robust" ? spatial :
                native_direction_mode == "random" ? randomized : native_direction_mode == "region" ? regional : directional;
            for (int row : chosen) native_direction_mask[effective_indices[row]] = 1;
            if (audit_selection && baseline_frame_index % 100 == 0)
            {
                std::vector<unsigned char> spatial_rows(full_rows, 0), direction_rows(full_rows, 0), selected_rows(full_rows, 0);
                for (int row : spatial) spatial_rows[row] = 1;
                for (int row : directional) direction_rows[row] = 1;
                for (int row : chosen) selected_rows[row] = 1;
                for (int row = 0; row < full_rows; ++row)
                {
                    native_direction_samples << std::setprecision(17) << baseline_frame_index << ',' << row;
                    for (int column = 0; column < 6; ++column)
                        native_direction_samples << ',' << ekfom_data.h_x(row, column);
                    native_direction_samples << ',' << ekfom_data.h(row) << ',' << int(spatial_rows[row])
                        << ',' << int(direction_rows[row]) << ','
                        << int(native_direction_mode == "off" || native_schur_use_full_scan || selected_rows[row]) << '\n';
                    if (native_geometry_samples.is_open())
                    {
                        const int original_index = effective_indices[row];
                        const PointType &body = feats_down_body->points[original_index];
                        PointType world;
                        pointBodyToWorld_ikfom(&body, &world, s);
                        const Eigen::Vector3d normal = normals[row];
                        const double plane_offset = -ekfom_data.h(row) - normal.dot(Eigen::Vector3d(world.x, world.y, world.z));
                        native_geometry_samples << std::setprecision(17)
                            << baseline_frame_index << ',' << row << ',' << original_index << ','
                            << body.x << ',' << body.y << ',' << body.z << ','
                            << world.x << ',' << world.y << ',' << world.z << ','
                            << normal.x() << ',' << normal.y() << ',' << normal.z() << ','
                            << plane_offset << ',' << ekfom_data.h(row) << ','
                            << int(native_direction_mode == "off" || native_schur_use_full_scan || selected_rows[row]) << '\n';
                    }
                }
            }
        }
        int kept = 0;
        if (native_direction_mode != "off" && !native_schur_use_full_scan)
        {
            for (int row = 0; row < full_rows; ++row)
            {
                if (!native_direction_mask[effective_indices[row]]) continue;
                if (kept != row)
                {
                    ekfom_data.h_x.row(kept) = ekfom_data.h_x.row(row);
                    ekfom_data.h(kept) = ekfom_data.h(row);
                }
                ++kept;
            }
            ekfom_data.h_x.conservativeResize(kept, Eigen::NoChange);
            ekfom_data.h.conservativeResize(kept);
        }
        else kept = full_rows;
        mirror_selected_rows = 0;
        mpaw_weighted_rows = 0;
        mpaw_removed_weight = 0.0;
        if (mirror_ray_frozen && kept >= 6)
        {
            for (int index : effective_indices)
            {
                if (!mirror_ray_matches[index]) continue;
                if (native_direction_mode != "off" && !native_schur_use_full_scan &&
                    !native_direction_mask[index]) continue;
                ++mirror_selected_rows;
                if (adaptive_weights[index] < 1.0)
                {
                    ++mpaw_weighted_rows;
                    mpaw_removed_weight += 1.0 - adaptive_weights[index];
                }
            }
        }
        if (audit_selection)
        {
            native_direction_audit << std::setprecision(17) << baseline_frame_index << ',' << Measures.lidar_end_time
                << ',' << baseline_measurement_calls << ',' << full_rows << ',' << kept;
            write_information(full, full.weak_direction);
            write_information(spatial_info, full.weak_direction);
            write_information(directional_info, full.weak_direction);
            native_direction_audit << ',' << 1000.0 * (omp_get_wtime() - started) << ',' << int(selecting) << '\n';
        }
        if (kept < 6)
        {
            ekfom_data.valid = false;
            return;
        }
    }
    if (schur_projection_enable)
    {
        const auto report = schur_projection::apply(ekfom_data.h_x, ekfom_data.h,
            schur_projection_threshold, schur_projection_minimum_weight);
        schur_projection_audit << std::setprecision(17) << baseline_frame_index << ','
            << Measures.lidar_end_time << ',' << baseline_measurement_calls << ',' << report.valid << ','
            << report.weak_modes << ',' << report.minimum_ratio << ',' << report.minimum_weight << ','
            << report.rotation_change << '\n';
    }
    if (direction_soft_enable && effct_feat_num >= 6)
    {
        const direction_soft::Result soft = direction_soft::compute(ekfom_data.h_x,
            direction_soft_threshold, direction_soft_minimum_weight);
        if (soft.valid && static_cast<int>(soft.weights.size()) == effct_feat_num)
        {
            double weight_sum = 0.0;
            double minimum_weight = 1.0;
            for (int row = 0; row < effct_feat_num; ++row)
            {
                const double scale = std::sqrt(soft.weights[row]);
                ekfom_data.h_x.row(row) *= scale;
                ekfom_data.h(row) *= scale;
                weight_sum += soft.weights[row];
                minimum_weight = std::min(minimum_weight, soft.weights[row]);
            }
            if (direction_soft_audit)
                direction_soft_audit << baseline_frame_index << ',' << Measures.lidar_beg_time << ','
                    << baseline_measurement_calls << ',' << soft.minimum_ratio << ',' << soft.weak_modes << ','
                    << minimum_weight << ',' << weight_sum / effct_feat_num << ',' << effct_feat_num << '\n';
        }
    }
    if (baseline_trace_active())
    {
        std::uint64_t measurement_hash = UINT64_C(14695981039346656037);
        for (int row = 0; row < ekfom_data.h_x.rows(); ++row)
        {
            for (int column = 0; column < ekfom_data.h_x.cols(); ++column)
                measurement_hash = baseline_hash_number(measurement_hash, ekfom_data.h_x(row, column));
            measurement_hash = baseline_hash_number(measurement_hash, ekfom_data.h(row));
        }
        ROS_INFO("[BaselineTrace] frame=%d stage=measurement stamp=%.17g iteration=%d effective=%d hash=%016llx",
                 baseline_frame_index, Measures.lidar_beg_time, baseline_measurement_calls,
                 effct_feat_num, static_cast<unsigned long long>(measurement_hash));
    }
    if (observability_enable)
    {
        observability_analyzer.result.iteration = baseline_measurement_calls;
        observability_analyzer.computePostObservability(ekfom_data.h_x);
        observability_analyzer.computeDirectionConsistency();
    }
    if (geometry_diagnostics_enabled)
    {
        double diagnostic_start = omp_get_wtime();
        GeometryDiagnostic snapshot;
        snapshot.iteration = baseline_measurement_calls;
        Eigen::Matrix3d constraint = Eigen::Matrix3d::Zero();
        std::vector<double> residuals;
        residuals.reserve(effective_indices.size());
        for (int index : effective_indices)
        {
            const PointType &plane = normvec->points[index];
            Eigen::Vector3d normal(plane.x, plane.y, plane.z);
            double length = normal.norm();
            if (length <= 1e-12 || !std::isfinite(length) || !std::isfinite(res_last[index])) continue;
            normal /= length;
            constraint.noalias() += normal * normal.transpose();
            residuals.push_back(res_last[index]);
        }
        snapshot.matches = residuals.size();
        if (!residuals.empty())
        {
            constraint /= static_cast<double>(residuals.size());
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(constraint);
            if (solver.info() == Eigen::Success)
            {
                std::sort(residuals.begin(), residuals.end());
                snapshot.residual_median = geometry_quantile(residuals, 0.5);
                snapshot.residual_p95 = geometry_quantile(residuals, 0.95);
                for (int axis = 0; axis < 3; ++axis) snapshot.eigenvalues[axis] = solver.eigenvalues()[axis];
                snapshot.weakest_world = solver.eigenvectors().col(0);
                Eigen::Index sign_index;
                snapshot.weakest_world.cwiseAbs().maxCoeff(&sign_index);
                if (snapshot.weakest_world[sign_index] < 0) snapshot.weakest_world = -snapshot.weakest_world;
                snapshot.rho = snapshot.eigenvalues[0] / solver.eigenvalues().sum();
                snapshot.direction_ambiguous = snapshot.eigenvalues[1] - snapshot.eigenvalues[0] < 1e-4;
                snapshot.valid = true;
            }
        }
        snapshot.duration_ms = (omp_get_wtime() - diagnostic_start) * 1000.0;
        geometry_diagnostic = snapshot;
    }
    phase6_measurement(ekfom_data.valid);
    solve_time += omp_get_wtime() - solve_start_;

    if (adaptive_noise_enable)
    {
        last_adaptive_obs.reserve(effct_feat_num);
        for (int i = 0; i < effct_feat_num; i++)
        {
            int orig_idx = effective_indices[i];
            if (!adaptive_key_valid[orig_idx]) continue;

            AdaptiveObs obs;
            obs.key = adaptive_keys[orig_idx];
            obs.residual_abs = res_last[orig_idx];
            obs.Ri = adaptive_noise_base_var / std::max(1e-6, adaptive_weights[orig_idx]);
            obs.weight = adaptive_weights[orig_idx];
            obs.valid = true;
            last_adaptive_obs.push_back(obs);
        }
    }

    // Create cleaned cloud by removing high specular points
    laserCloudCleaned.reset(new PointCloudXYZI());
    for (int i = 0; i < feats_down_size; i++) {
        if (!is_high_specular[i]) {
            laserCloudCleaned->push_back(feats_down_body->points[i]);
        }
    }
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    laserCloudCleaned.reset(new PointCloudXYZI());

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<int>("max_iteration",NUM_MAX_ITERATIONS,4);
    nh.param<bool>("baseline_diagnostics", baseline_diagnostics, false);
    bool phase6_enable=false, phase6_csv=false;
    std::string phase6_dir;
    nh.param<bool>("phase2e6/enable",phase6_enable,false);
    nh.param<bool>("phase2e6/csv",phase6_csv,false);
    nh.param<std::string>("phase2e6/output",phase6_dir,"");
    phase6::initialize(phase6_enable,phase6_csv,phase6_dir);
    nh.param<bool>("transport01/transport_fix_enable", kf.transport_fix_enable, false);
    std::string transport_output;
    nh.param<std::string>("transport01/output", transport_output, "");
    transport01::initialize(transport_output);
    if (!transport_output.empty())
    {
        kf.transport_iteration_observer = transport01::iteration;
        kf.transport_final_observer = transport01::final;
    }
    nh.param<bool>("observability_enable", observability_enable, false);
    nh.param<bool>("direction_soft/enable", direction_soft_enable, false);
    nh.param<double>("direction_soft/threshold", direction_soft_threshold, 0.05);
    nh.param<double>("direction_soft/minimum_weight", direction_soft_minimum_weight, 0.5);
    nh.param<bool>("dcreg/enable", dcreg_enable, false);
    nh.param<std::string>("native_direction/mode", native_direction_mode, "off");
    nh.param<int>("native_direction/budget", native_direction_budget, 400);
    nh.param<double>("native_direction/noise_multiplier", native_noise_multiplier, 1.0);
    nh.param<std::string>("native_map/mode", native_map_mode, "off");
    nh.param<int>("native_map/budget", native_map_budget, 400);
    std::string native_map_audit_path;
    nh.param<std::string>("native_map/audit", native_map_audit_path, "");
    std::string native_audit_path, native_samples_path;
    nh.param<std::string>("native_direction/audit", native_audit_path, "");
    nh.param<std::string>("native_direction/samples", native_samples_path, "");
    std::string native_geometry_path;
    nh.param<std::string>("native_direction/geometry_samples", native_geometry_path, "");
    if (!native_geometry_path.empty())
    {
        native_geometry_samples.open(native_geometry_path);
        if (!native_geometry_samples) throw std::runtime_error("native geometry audit unavailable");
        native_geometry_samples << "frame,row,original_index,bx,by,bz,wx,wy,wz,nx,ny,nz,plane_d,residual,selected\n";
    }
    if (native_direction_mode != "off" && native_direction_mode != "spatial" &&
        native_direction_mode != "direction" && native_direction_mode != "random" &&
        native_direction_mode != "quality" && native_direction_mode != "region" &&
        native_direction_mode != "normal" && native_direction_mode != "robust" &&
        native_direction_mode != "schur")
        throw std::runtime_error("invalid native direction mode");
    if (!std::isfinite(native_noise_multiplier) || native_noise_multiplier <= 0.0)
        throw std::runtime_error("invalid native noise multiplier");
    double schur_minimum_gain = 0.20;
    double schur_minimum_gain_floor = 0.10;
    double schur_maximum_gain_ceiling = 0.40;
    bool schur_force_fallback = false;
    nh.param<double>("native_direction/schur_minimum_gain", schur_minimum_gain, 0.20);
    nh.param<double>("native_direction/schur_minimum_gain_floor", schur_minimum_gain_floor, 0.10);
    nh.param<double>("native_direction/schur_maximum_gain_ceiling", schur_maximum_gain_ceiling, 0.40);
    nh.param<bool>("native_direction/schur_force_fallback", schur_force_fallback, false);
    if (!std::isfinite(schur_minimum_gain) || schur_minimum_gain < 0.0 || schur_minimum_gain > 1.0 ||
        !std::isfinite(schur_minimum_gain_floor) || schur_minimum_gain_floor <= 0.0 ||
        !std::isfinite(schur_maximum_gain_ceiling) || schur_maximum_gain_ceiling < schur_minimum_gain_floor)
        throw std::runtime_error("invalid native Schur minimum gain");
    native_schur_minimum_gain = schur_minimum_gain;
    native_schur_minimum_gain_floor = schur_minimum_gain_floor;
    native_schur_maximum_gain_ceiling = schur_maximum_gain_ceiling;
    native_schur_force_fallback = schur_force_fallback;
    nh.param<double>("native_direction/schur_minimum_retention", native_schur_minimum_retention, 0.0);
    nh.param<bool>("native_direction/dense_guard", native_dense_guard.enabled, false);
    nh.param<double>("native_direction/dense_min_full_per_row", native_dense_guard.min_full_per_row, 0.08);
    nh.param<double>("native_direction/dense_min_subset_per_row", native_dense_guard.min_subset_per_row, 0.05);
    nh.param<double>("native_direction/dense_min_density", native_dense_guard.min_density, 4.0);
    if (!native_dense_guard.valid() ||
        (native_dense_guard.enabled && native_schur_minimum_retention <= 0.0))
        throw std::runtime_error("invalid dense Schur budget guard");
    if (!std::isfinite(native_schur_minimum_retention) || native_schur_minimum_retention < 0.0 ||
        native_schur_minimum_retention > 1.0 ||
        (native_schur_minimum_retention > 0.0 && native_direction_mode != "schur"))
        throw std::runtime_error("invalid adaptive Schur budget parameters");
    std::string native_schur_budget_audit_path;
    nh.param<std::string>("native_direction/schur_budget_audit", native_schur_budget_audit_path, "");
    if (!native_schur_budget_audit_path.empty())
    {
        native_schur_budget_audit.open(native_schur_budget_audit_path);
        if (!native_schur_budget_audit) throw std::runtime_error("cannot open adaptive Schur budget audit");
        native_schur_budget_audit << "frame,timestamp,candidates,full_weak_information,retention,use_full,reason,subset_min_information,initial_rows,full_rank,subset_rank\n";
    }
    std::string native_schur_audit_path;
    nh.param<std::string>("native_direction/schur_audit", native_schur_audit_path, "");
    if (!native_schur_audit_path.empty())
    {
        native_schur_audit.open(native_schur_audit_path);
        if (!native_schur_audit) throw std::runtime_error("cannot open native Schur audit");
        native_schur_audit << "frame,timestamp,candidates,spatial_count,normal_count,spatial_valid,normal_valid,spatial_min_eigen,normal_min_eigen,relative_gain,effective_sample_size,threshold,fallback\n";
    }
    if (native_map_mode != "off" && native_map_mode != "spatial")
        throw std::runtime_error("invalid native map mode");
    if (native_map_budget < 1)
        throw std::runtime_error("invalid native map budget");
    if (!native_map_audit_path.empty())
    {
        native_map_audit.open(native_map_audit_path);
        if (!native_map_audit) throw std::runtime_error("native map audit unavailable");
        native_map_audit << "frame,timestamp,candidates,selected\n";
    }
    if ((native_direction_mode != "off" || !native_audit_path.empty()) &&
        (native_direction_budget < 6 || direction_soft_enable || dcreg_enable || measurement_selection_enable))
        throw std::runtime_error("incompatible native direction settings");
    if (!native_audit_path.empty())
    {
        if (!baseline_diagnostics || native_samples_path.empty())
            throw std::runtime_error("incompatible native direction settings");
        native_direction_audit.open(native_audit_path);
        native_direction_samples.open(native_samples_path);
        if (!native_direction_audit || !native_direction_samples) throw std::runtime_error("native audit unavailable");
        native_direction_audit << "frame,timestamp,iteration,candidates,kept";
        for (const auto &prefix : {"full", "spatial", "direction"})
            native_direction_audit << ',' << prefix << "_valid," << prefix << "_rank," << prefix << "_t0,"
                << prefix << "_t1," << prefix << "_t2," << prefix << "_r0," << prefix << "_r1,"
                << prefix << "_r2," << prefix << "_on_weak";
        native_direction_audit << ",diagnostic_ms,selection_call\n";
        native_direction_samples << "frame,row,jtx,jty,jtz,jrx,jry,jrz,residual,spatial,direction,selected\n";
    }
    nh.param<bool>("schur_projection/enable", schur_projection_enable, false);
    nh.param<double>("schur_projection/threshold", schur_projection_threshold, 0.05);
    nh.param<double>("schur_projection/minimum_weight", schur_projection_minimum_weight, 0.25);
    if (schur_projection_enable)
    {
        std::string path;
        nh.param<std::string>("schur_projection/audit", path, "");
        if (direction_soft_enable || dcreg_enable || path.empty() ||
            !std::isfinite(schur_projection_threshold) || schur_projection_threshold <= 0.0 ||
            schur_projection_threshold >= 1.0 || !std::isfinite(schur_projection_minimum_weight) ||
            schur_projection_minimum_weight <= 0.0 || schur_projection_minimum_weight > 1.0)
            throw std::runtime_error("invalid Schur projection configuration");
        schur_projection_audit.open(path);
        if (!schur_projection_audit) throw std::runtime_error("cannot open Schur projection audit");
        schur_projection_audit << "frame,timestamp,iteration,valid,weak_modes,minimum_ratio,minimum_weight,rotation_change\n";
    }
    nh.param<double>("dcreg/target_condition", dcreg_target_condition, 30.0);
    nh.param<double>("dcreg/detection_threshold", dcreg_detection_threshold, 20.0);
    nh.param<int>("dcreg/max_iterations", dcreg_max_iterations, 80);
    if (dcreg_enable)
    {
        if (!std::isfinite(dcreg_target_condition) || !std::isfinite(dcreg_detection_threshold) ||
            !(dcreg_target_condition > 1.0) || !(dcreg_detection_threshold > 1.0) || dcreg_max_iterations < 1 ||
            direction_soft_enable)
            throw std::runtime_error("invalid dcreg configuration");
        esekfom::dcreg_control::enabled() = true;
        esekfom::dcreg_control::target_condition() = dcreg_target_condition;
        esekfom::dcreg_control::detection_threshold() = dcreg_detection_threshold;
        esekfom::dcreg_control::max_iterations() = dcreg_max_iterations;
        std::string dcreg_audit_path;
        nh.param<std::string>("dcreg/audit", dcreg_audit_path, "");
        if (dcreg_audit_path.empty()) throw std::runtime_error("dcreg audit path required");
        dcreg_audit.open(dcreg_audit_path);
        if (!dcreg_audit) throw std::runtime_error("cannot open dcreg audit");
        dcreg_audit << "frame,timestamp,iteration,valid,active,fallback,pcg_iterations,relative_residual,translation_ratio,rotation_ratio,translation_weak_modes,rotation_weak_modes,tx,ty,tz,rx,ry,rz\n";
        kf.dcreg_observer = dcreg_log_iteration;
    }
    std::string direction_soft_audit_path;
    nh.param<std::string>("direction_soft/audit", direction_soft_audit_path, "");
    if (direction_soft_enable && (direction_soft_threshold <= 0.0 || direction_soft_minimum_weight <= 0.0 ||
                                  direction_soft_minimum_weight > 1.0 || direction_soft_audit_path.empty()))
        throw std::runtime_error("invalid direction_soft configuration");
    if (direction_soft_enable)
    {
        direction_soft_audit.open(direction_soft_audit_path.c_str());
        if (!direction_soft_audit) throw std::runtime_error("cannot open direction_soft audit");
        direction_soft_audit << "frame,timestamp,iteration,min_eigen_ratio,weak_modes,min_weight,mean_weight,rows\n";
    }
    nh.param<bool>("observability_log_enable", observability_log_enable, false);
    nh.param<string>("observability_log_path", observability_log_path, "observability.csv");
    if (observability_enable && observability_log_enable &&
        !observability_analyzer.openCsv(observability_log_path))
    {
        ROS_WARN("Cannot open observability CSV; continuing without logging");
        observability_log_enable = false;
    }
    nh.param<bool>("geometry_diagnostics/enable", geometry_diagnostics_enabled, false);
    nh.param<bool>("measurement_selection/enable", measurement_selection_enable, false);
    nh.param<string>("measurement_selection/mode", measurement_selection_mode, "spatial");
    nh.param<int>("measurement_selection/budget", measurement_selection_budget, 400);
    if (measurement_selection_budget < 1 ||
        (measurement_selection_mode != "spatial" && measurement_selection_mode != "normal"))
        throw std::runtime_error("invalid measurement_selection configuration");
    nh.param<bool>("geometry_audit/enable", geometry_audit_enabled, false);
    nh.param<bool>("plane_pca_recovery/enable", plane_pca_recovery_enable, false);
    nh.param<bool>("geometry_audit/samples", geometry_audit_samples_enabled, false);
    nh.param<bool>("geometry_audit/support", geometry_audit_support_enabled, false);
    if (geometry_audit_support_enabled && (!geometry_audit_samples_enabled || plane_pca_recovery_enable))
        throw std::runtime_error("support audit requires samples and PCA recovery disabled");
    nh.param<string>("geometry_audit/output_dir", geometry_audit_output_dir, "");
    nh.param<vector<int>>("geometry_audit/frames", geometry_audit_frames, vector<int>());
    if (geometry_audit_enabled && (!baseline_diagnostics || geometry_audit_output_dir.empty()))
        throw std::runtime_error("geometry audit requires baseline_diagnostics and output_dir");
    nh.param<int>("baseline_trace_start", baseline_trace_start, 1450);
    nh.param<bool>("rootcause_diagnostics", rootcause_diagnostics, false);
    nh.param<int>("baseline_trace_end", baseline_trace_end, 1490);
    nh.param<string>("map_file_path",map_file_path,"");
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/time_sync_en", time_sync_en, false);
    nh.param<bool>("common/skip_scans_without_imu", skip_scans_without_imu, false);
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner",filter_size_corner_min,0.5);
    nh.param<double>("filter_size_surf",filter_size_surf_min,0.5);
    nh.param<double>("filter_size_map",filter_size_map_min,0.5);
    nh.param<double>("cube_side_length",cube_len,200);
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<double>("mapping/fov_degree",fov_deg,180);
    nh.param<double>("mapping/gyr_cov",gyr_cov,0.1);
    nh.param<double>("mapping/acc_cov",acc_cov,0.1);
    nh.param<double>("mapping/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("mapping/b_acc_cov",b_acc_cov,0.0001);
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
    nh.param<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());
    
    // Specular-aware parameters
    nh.param<bool>("specular/enable", specular_enable, false);
    nh.param<bool>("specular/quarantine_enable", specular_quarantine_enable, false);
    nh.param<bool>("specular/pose_opt_enable", specular_pose_opt_enable, false);
    nh.param<bool>("specular/measurement_weight_enable", specular_measurement_weight_enable, false);
    nh.param<bool>("specular/auto_mode_enable", specular_auto_mode_enable, true);
    nh.param<bool>("specular/micro_enable", specular_micro_enable, false);
    nh.param<bool>("specular/micro_disable_map_suppression", specular_micro_disable_map_suppression, true);
    nh.param<double>("specular/residual_scale", specular_residual_scale, 1.0);
    nh.param<double>("specular/nn_spread_scale", specular_nn_spread_scale, 1.0);
    nh.param<double>("specular/scan_score_weight", specular_scan_score_weight, 0.3);
    nh.param<double>("specular/residual_weight", specular_residual_weight, 0.4);
    nh.param<double>("specular/nn_spread_weight", specular_nn_spread_weight, 0.3);
    nh.param<double>("specular/symmetry_weight", specular_symmetry_weight, 0.35);
    nh.param<double>("specular/min_measurement_weight", specular_min_measurement_weight, 0.2);
    nh.param<double>("specular/quarantine_threshold", specular_quarantine_threshold, 0.25);
    nh.param<double>("specular/symmetry_search_radius", specular_symmetry_search_radius, 0.25);
    nh.param<int>("specular/symmetry_min_support", specular_symmetry_min_support, 2);
    nh.param<double>("specular/symmetry_ray_prior", specular_symmetry_ray_prior, 0.15);
    nh.param<double>("specular/pose_opt_min_score", specular_pose_opt_min_score, 0.45);
    nh.param<double>("specular/pose_opt_weight", specular_pose_opt_weight, 0.70);
    nh.param<double>("specular/micro_scan_thr", specular_micro_scan_thr, 0.50);
    nh.param<double>("specular/micro_intensity_thr", specular_micro_intensity_thr, 0.40);
    nh.param<double>("specular/micro_range_thr", specular_micro_range_thr, 0.30);
    nh.param<double>("specular/micro_residual_start_k", specular_micro_residual_start_k, 3.0);
    nh.param<double>("specular/micro_residual_full_k", specular_micro_residual_full_k, 7.0);
    nh.param<double>("specular/micro_sparse_max_ratio", specular_micro_sparse_max_ratio, 0.002);
    nh.param<int>("specular/micro_sparse_min_points", specular_micro_sparse_min_points, 1);
    nh.param<int>("specular/micro_sparse_max_points", specular_micro_sparse_max_points, 3);
    nh.param<double>("specular/micro_drop_max", specular_micro_drop_max, 0.015);
    nh.param<double>("specular/micro_min_weight", specular_micro_min_weight, 0.985);
    nh.param<double>("specular/micro_leverage_soft_k", specular_micro_leverage_soft_k, 0.7);
    nh.param<double>("specular/micro_structure_soft_k", specular_micro_structure_soft_k, 0.7);
    nh.param<double>("specular/mirror_mode_reflection_ratio_thr", specular_mirror_mode_reflection_ratio_thr, 0.005);
    nh.param<int>("specular/mirror_mode_min_confirmed_planes", specular_mirror_mode_min_confirmed_planes, 1);
    nh.param<bool>("specular/mirror_mode_plane_fallback_enable", specular_mirror_mode_plane_fallback_enable, false);
    nh.param<int>("specular/mirror_mode_plane_sticky_frames", specular_mirror_mode_plane_sticky_frames, 0);
    nh.param<bool>("specular/mirror_ramp_enable", specular_mirror_ramp_enable, true);
    nh.param<int>("specular/mirror_map_ramp_frames", specular_mirror_map_ramp_frames, 100);
    nh.param<int>("specular/mirror_weight_ramp_frames", specular_mirror_weight_ramp_frames, 300);
    nh.param<int>("specular/mirror_projection_ramp_frames", specular_mirror_projection_ramp_frames, 800);
    nh.param<double>("specular/mirror_cleanup_thr", specular_mirror_cleanup_thr, 0.90);
    nh.param<double>("specular/prearm_ratio_thr", specular_prearm_ratio_thr, 0.002);
    nh.param<bool>("specular/early_risk_enable", specular_early_risk_enable, true);
    nh.param<double>("specular/early_scan_thr", specular_early_scan_thr, 0.50);
    nh.param<double>("specular/early_intensity_thr", specular_early_intensity_thr, 0.40);
    nh.param<double>("specular/early_range_thr", specular_early_range_thr, 0.30);
    nh.param<double>("specular/early_score_thr", specular_early_score_thr, 0.55);
    nh.param<double>("specular/early_ratio_thr", specular_early_ratio_thr, 0.01);
    nh.param<int>("specular/early_min_points", specular_early_min_points, 2);
    nh.param<double>("specular/early_cluster_voxel", specular_early_cluster_voxel, 0.75);
    nh.param<int>("specular/early_cluster_min_points", specular_early_cluster_min_points, 3);
    nh.param<double>("specular/early_cluster_ratio_thr", specular_early_cluster_ratio_thr, 0.002);
    nh.param<double>("specular/early_ema_beta", specular_early_ema_beta, 0.85);
    nh.param<double>("specular/early_rise_thr", specular_early_rise_thr, 0.0015);
    nh.param<double>("specular/early_sustain_ratio_thr", specular_early_sustain_ratio_thr, 0.22);
    nh.param<double>("specular/early_sustain_cluster_ratio_thr", specular_early_sustain_cluster_ratio_thr, 0.012);
    nh.param<int>("specular/early_prearm_frames", specular_early_prearm_frames, 3);
    nh.param<int>("specular/confirm_cluster_frames", specular_confirm_cluster_frames, 5);
    nh.param<int>("specular/confirm_cluster_min_points", specular_confirm_cluster_min_points, 6);
    nh.param<double>("specular/confirm_cluster_ratio_thr", specular_confirm_cluster_ratio_thr, 0.005);
    nh.param<double>("specular/prearm_weight_gain", specular_prearm_weight_gain, 0.10);
    nh.param<int>("specular/prearm_timeout_frames", specular_prearm_timeout_frames, 15);
    nh.param<int>("specular/prearm_cooldown_frames", specular_prearm_cooldown_frames, 60);
    nh.param<int>("specular/recover_frames", specular_recover_frames, 100);
    nh.param<double>("specular/quarantine_scan_thr", specular_quarantine_scan_thr, 0.55);
    nh.param<double>("specular/quarantine_intensity_thr", specular_quarantine_intensity_thr, 0.40);
    nh.param<double>("specular/quarantine_range_thr", specular_quarantine_range_thr, 0.35);
    nh.param<int>("specular/quarantine_delay_frames", specular_quarantine_delay_frames, 15);
    nh.param<double>("specular/quarantine_release_ramp", specular_quarantine_release_ramp, 0.80);
    nh.param<double>("specular/quarantine_min_map_gain", specular_quarantine_min_map_gain, 0.50);
    nh.param<int>("specular/quarantine_max_points", specular_quarantine_max_points, 100000);

    // Adaptive Measurement Noise Model (AMNM) parameters
    nh.param<bool>("adaptive_noise/enable", adaptive_noise_enable, false);
    nh.param<bool>("adaptive_noise/auto_gain", adaptive_noise_auto_gain, true);
    nh.param<bool>("adaptive_noise/use_specular", adaptive_noise_use_specular, false);
    nh.param<bool>("adaptive_noise/use_history", adaptive_noise_use_history, false);
    nh.param<bool>("adaptive_noise/use_incidence", adaptive_noise_use_incidence, false);
    nh.param<bool>("adaptive_noise/use_range", adaptive_noise_use_range, false);
    nh.param<bool>("adaptive_noise/use_plane", adaptive_noise_use_plane, true);
    nh.param<bool>("adaptive_noise/use_residual", adaptive_noise_use_residual, true);
    nh.param<bool>("adaptive_noise/apply_to_mirror", adaptive_noise_apply_to_mirror, false);
    nh.param<bool>("adaptive_noise/plane_gate_only", adaptive_noise_plane_gate_only, true);
    nh.param<bool>("adaptive_noise/temporal_gate_enable", adaptive_noise_temporal_gate_enable, true);
    nh.param<bool>("adaptive_noise/use_leverage_guard", adaptive_noise_use_leverage_guard, true);
    nh.param<bool>("adaptive_noise/log_leverage", adaptive_noise_log_leverage, true);
    nh.param<bool>("adaptive_noise/use_structure_guard", adaptive_noise_use_structure_guard, true);
    nh.param<bool>("adaptive_noise/disable_in_mirror_scene", adaptive_noise_disable_in_mirror_scene, true);
    nh.param<bool>("adaptive_noise/soft_mirror_ownership", adaptive_noise_soft_mirror_ownership, true);
    nh.param<bool>("adaptive_noise/discovery_mode", adaptive_noise_discovery_mode, false);
    nh.param<std::string>("adaptive_noise/ownership_mode", adaptive_noise_ownership_mode, std::string("risk_score"));

    nh.param<double>("adaptive_noise/base_var", adaptive_noise_base_var, LASER_POINT_COV);
    nh.param<double>("adaptive_noise/min_var", adaptive_noise_min_var, 1e-4);
    nh.param<double>("adaptive_noise/max_var", adaptive_noise_max_var, 5e-2);
    nh.param<double>("adaptive_noise/min_weight", adaptive_noise_min_weight, 0.80);
    nh.param<double>("adaptive_noise/strength_max", adaptive_noise_strength_max, 0.02);
    nh.param<double>("adaptive_noise/max_extra_loss", adaptive_noise_max_extra_loss, 0.0001);
    nh.param<double>("adaptive_noise/min_mean_weight", adaptive_noise_min_mean_weight, 0.0);
    nh.param<double>("adaptive_noise/low_weight_thr", adaptive_noise_low_weight_thr, 0.50);
    nh.param<double>("adaptive_noise/max_low_ratio", adaptive_noise_max_low_ratio, 0.03);
    nh.param<double>("adaptive_noise/mirror_block_score", adaptive_noise_mirror_block_score, 0.30);
    nh.param<double>("adaptive_noise/mirror_weight_eps", adaptive_noise_mirror_weight_eps, 1e-3);
    nh.param<double>("adaptive_noise/owner_scan_thr", adaptive_noise_owner_scan_thr, 0.35);
    nh.param<double>("adaptive_noise/owner_scan_strong_thr", adaptive_noise_owner_scan_strong_thr, 0.80);
    nh.param<double>("adaptive_noise/owner_aux_thr", adaptive_noise_owner_aux_thr, 0.60);
    nh.param<double>("adaptive_noise/owner_fused_thr", adaptive_noise_owner_fused_thr, 0.85);
    nh.param<double>("adaptive_noise/owner_fused_scan_thr", adaptive_noise_owner_fused_scan_thr, 0.50);
    nh.param<double>("adaptive_noise/owner_block_thr", adaptive_noise_owner_block_thr, 0.90);
    nh.param<double>("adaptive_noise/owner_soft_power", adaptive_noise_owner_soft_power, 1.0);
    nh.param<double>("adaptive_noise/owner_scene_mean_thr", adaptive_noise_owner_scene_mean_thr, 0.25);
    nh.param<double>("adaptive_noise/residual_start_k", adaptive_noise_residual_start_k, 2.5);
    nh.param<double>("adaptive_noise/residual_full_k", adaptive_noise_residual_full_k, 6.0);
    nh.param<double>("adaptive_noise/plane_start_k", adaptive_noise_plane_start_k, 2.5);
    nh.param<double>("adaptive_noise/plane_full_k", adaptive_noise_plane_full_k, 6.0);
    nh.param<double>("adaptive_noise/plane_gate", adaptive_noise_plane_gate, 0.30);
    nh.param<double>("adaptive_noise/risk_gate", adaptive_noise_risk_gate, 0.25);
    nh.param<double>("adaptive_noise/sparse_percentile", adaptive_noise_sparse_percentile, 0.85);
    nh.param<double>("adaptive_noise/sparse_keep_ratio", adaptive_noise_sparse_keep_ratio, 0.05);
    nh.param<double>("adaptive_noise/sparse_max_ratio", adaptive_noise_sparse_max_ratio, 0.003);
    nh.param<int>("adaptive_noise/sparse_min_points", adaptive_noise_sparse_min_points, 1);
    nh.param<int>("adaptive_noise/sparse_max_points", adaptive_noise_sparse_max_points, 20);
    nh.param<double>("adaptive_noise/sparse_min_metric", adaptive_noise_sparse_min_metric, 0.05);
    nh.param<double>("adaptive_noise/min_active_ratio", adaptive_noise_min_active_ratio, 0.0005);
    nh.param<double>("adaptive_noise/max_active_ratio", adaptive_noise_max_active_ratio, 0.02);
    nh.param<double>("adaptive_noise/drop_max", adaptive_noise_drop_max, 0.01);
    nh.param<double>("adaptive_noise/frame_gate_min_risk", adaptive_noise_frame_gate_min_risk, 0.10);
    nh.param<double>("adaptive_noise/leverage_start_k", adaptive_noise_leverage_start_k, 1.5);
    nh.param<double>("adaptive_noise/leverage_full_k", adaptive_noise_leverage_full_k, 4.0);
    nh.param<double>("adaptive_noise/leverage_block_score", adaptive_noise_leverage_block_score, 0.25);
    nh.param<double>("adaptive_noise/mirror_scene_ratio_thr", adaptive_noise_mirror_scene_ratio_thr, 0.15);
    nh.param<double>("adaptive_noise/reflection_used_ratio_thr", adaptive_noise_reflection_used_ratio_thr, 0.005);
    nh.param<double>("adaptive_noise/mirror_scene_ema_beta", adaptive_noise_mirror_scene_ema_beta, 0.95);
    nh.param<double>("adaptive_noise/linearity_guard_thr", adaptive_noise_linearity_guard_thr, 0.45);
    nh.param<double>("adaptive_noise/planarity_keep_thr", adaptive_noise_planarity_keep_thr, 0.25);
    nh.param<double>("adaptive_noise/scattering_bad_thr", adaptive_noise_scattering_bad_thr, 0.35);
    nh.param<double>("adaptive_noise/selected_residual_gain", adaptive_noise_selected_residual_gain, 3.0);
    nh.param<int>("adaptive_noise/temporal_window", adaptive_noise_temporal_window, 10);
    nh.param<int>("adaptive_noise/temporal_min_hits", adaptive_noise_temporal_min_hits, 3);
    nh.param<int>("adaptive_noise/temporal_ramp_hits", adaptive_noise_temporal_ramp_hits, 6);

    nh.param<double>("adaptive_noise/residual_ref", adaptive_residual_ref, 0.05);
    nh.param<double>("adaptive_noise/plane_sigma_ref", adaptive_plane_sigma_ref, 0.03);
    nh.param<double>("adaptive_noise/range_ref", adaptive_range_ref, 15.0);
    nh.param<double>("adaptive_noise/incidence_min_cos", adaptive_incidence_min_cos, 0.20);

    nh.param<double>("adaptive_noise/k_residual", adaptive_k_residual, 0.25);
    nh.param<double>("adaptive_noise/k_plane", adaptive_k_plane, 0.35);
    nh.param<double>("adaptive_noise/k_range", adaptive_k_range, 0.10);
    nh.param<double>("adaptive_noise/k_incidence", adaptive_k_incidence, 0.10);
    nh.param<double>("adaptive_noise/k_specular", adaptive_k_specular, 0.10);
    nh.param<double>("adaptive_noise/k_history", adaptive_k_history, 0.10);

    nh.param<double>("adaptive_noise/history_beta", adaptive_history_beta, 0.95);
    nh.param<double>("adaptive_noise/voxel_size", adaptive_noise_voxel_size, 0.50);
    nh.param<double>("adaptive_noise/history_init_var", adaptive_history_init_var, LASER_POINT_COV);
    nh.param<double>("adaptive_noise/map_quarantine_var", adaptive_map_quarantine_var, 2e-2);
    nh.param<int>("adaptive_noise/history_min_count", adaptive_history_min_count, 5);
    sanitize_adaptive_noise_params();
    
    // Specular clustering parameters
    nh.param<double>("specular/cluster_tolerance", specular_cluster_tolerance, 0.5);
    nh.param<int>("specular/min_cluster_size", specular_min_cluster_size, 10);
    nh.param<int>("specular/max_cluster_size", specular_max_cluster_size, 10000);
    
    // Specular plane fitting parameters
    nh.param<int>("specular/min_plane_points", specular_min_plane_points, 20);
    nh.param<double>("specular/plane_distance_threshold", specular_plane_distance_threshold, 0.02);
    nh.param<double>("specular/plane_score_threshold", specular_plane_score_threshold, 0.25);
    
    // Specular plane confirmation and purge parameters
    nh.param<int>("specular/confirm_min_stable", specular_confirm_min_stable, 3);
    nh.param<float>("specular/surface_eps", specular_surface_eps, 0.05f);
    nh.param<int>("specular/rebuild_interval", specular_rebuild_interval, 20);
    nh.param<int>("specular/min_map_keep_points", specular_min_map_keep_points, 100);
    nh.param<float>("specular/min_plane_width", specular_min_plane_width, 0.3f);
    nh.param<float>("specular/min_plane_height", specular_min_plane_height, 0.3f);
    nh.param<float>("specular/match_angle_deg", specular_match_angle_deg, 10.0f);
    nh.param<float>("specular/match_dist", specular_match_dist, 0.3f);
    
    double preprocess_intensity_ratio_threshold = 2.0;
    double preprocess_intensity_ratio_weight = 0.45;
    double preprocess_range_jump_threshold = 0.06;
    double preprocess_range_jump_weight = 0.45;
    double preprocess_edge_structure_bonus = 0.25;
    double preprocess_nn_spread_threshold = 0.05;
    double preprocess_nn_spread_weight = 0.1;
    
    nh.param<double>("preprocess/specular_intensity_ratio_threshold", preprocess_intensity_ratio_threshold, 2.0);
    nh.param<double>("preprocess/specular_intensity_ratio_weight", preprocess_intensity_ratio_weight, 0.45);
    nh.param<double>("preprocess/specular_range_jump_threshold", preprocess_range_jump_threshold, 0.06);
    nh.param<double>("preprocess/specular_range_jump_weight", preprocess_range_jump_weight, 0.45);
    nh.param<double>("preprocess/specular_edge_structure_bonus", preprocess_edge_structure_bonus, 0.25);
    nh.param<double>("preprocess/specular_nn_spread_threshold", preprocess_nn_spread_threshold, 0.05);
    nh.param<double>("preprocess/specular_nn_spread_weight", preprocess_nn_spread_weight, 0.1);
    
    // Set specular parameters for preprocessor
    nh.param<bool>("reflection_evidence_observe", reflection_evidence_observe, false);
    nh.param<bool>("mirror_ray/temporal", mpaw_temporal, false);
    nh.param<std::string>("mirror_ray/surface_evidence", mpaw_surface_evidence, "scan");
    mpaw_jump_scale = preprocess_range_jump_threshold;
    if (mpaw_surface_evidence != "scan" &&
        (!mpaw_temporal || !std::isfinite(mpaw_jump_scale) || mpaw_jump_scale <= 0.0 ||
         (mpaw_surface_evidence != "occlusion" && mpaw_surface_evidence != "context")))
        throw std::runtime_error("invalid temporal surface evidence setting");
    nh.param<double>("mirror_ray/weight", mirror_ray_weight, 1.0);
    nh.param<double>("mirror_ray/min_depth", mirror_ray_min_depth, 0.15);
    nh.param<double>("mirror_ray/surface_band", mirror_surface_band, 0.0);
    nh.param<double>("mirror_ray/surface_min_score", mirror_surface_min_score, 0.0);
    nh.param<double>("mirror_ray/surface_residual_scale", mirror_surface_residual_scale, 0.0);
    nh.param<double>("mirror_ray/robust_control_scale", robust_control_scale, 0.0);
    string mirror_ray_audit_path;
    nh.param<string>("mirror_ray/audit", mirror_ray_audit_path, "");
    if (!(mirror_ray_weight > 0.0 && mirror_ray_weight <= 1.0) ||
        !(mirror_ray_min_depth > 0.0 && std::isfinite(mirror_ray_min_depth)) ||
        !(mirror_surface_band >= 0.0 && mirror_surface_band < mirror_ray_min_depth) ||
        !(mirror_surface_min_score >= 0.0 && mirror_surface_min_score <= 1.0) ||
        !(mirror_surface_residual_scale >= 0.0 && std::isfinite(mirror_surface_residual_scale)) ||
        !(robust_control_scale >= 0.0 && std::isfinite(robust_control_scale)) ||
        (mirror_ray_weight < 1.0 && !reflection_evidence_observe))
        throw std::runtime_error("invalid mirror ray configuration");
    if (mpaw_temporal &&
        (!reflection_evidence_observe || specular_enable || adaptive_noise_enable ||
         (native_direction_mode != "schur" && native_direction_mode != "off") ||
         measurement_selection_enable || robust_control_scale > 0.0 ||
         specular_confirm_min_stable < 2 || specular_confirm_min_stable > specular_history_length ||
         specular_min_cluster_size < 3 || specular_min_plane_points < 3))
        throw std::runtime_error("temporal MPAW requires all rows or Schur selection and multi-scan support");
    if (!mirror_ray_audit_path.empty())
    {
        mirror_ray_audit.open(mirror_ray_audit_path);
        if (!mirror_ray_audit) throw std::runtime_error("cannot open mirror ray audit");
        mirror_ray_audit.precision(17);
        mirror_ray_audit << "timestamp,planes,frozen_ray_matches,last_ray_matches,weight,"
                            "frozen_surface_matches,last_surface_matches,selected_mirror_matches";
        if (mpaw_temporal)
            mirror_ray_audit << ",independent_candidates,min_support_scans,weighted_rows,removed_weight";
        mirror_ray_audit << '\n';
    }
    nh.param<bool>("reflection_map_admission", reflection_map_admission, false);
    nh.param<bool>("reflection_oracle_injection_block", reflection_oracle_injection_block, false);
    nh.param<bool>("reflection_observation_log_enable", reflection_observation_log_enable, false);
    nh.param<string>("reflection_observation_log_path", reflection_observation_log_path, "");
    nh.param<string>("reflection_injection_index_path", reflection_injection_index_path, "");
    nh.param<bool>("observation_trust/enable", observation_trust_config.enable, false);
    nh.param<bool>("observation_trust/measurement_reject", observation_trust_config.measurement_reject, false);
    nh.param<bool>("observation_trust/map_admission", observation_trust_config.map_admission, false);
    nh.param<bool>("observation_trust/experimental_actions", observation_trust_config.experimental_actions, false);
    nh.param<int>("observation_trust/neighbors", observation_trust_config.neighbors, 7);
    nh.param<double>("observation_trust/neighborhood_radius", observation_trust_config.neighborhood_radius, 1.0);
    nh.param<double>("observation_trust/intensity_ratio", observation_trust_config.intensity_ratio, 2.0);
    nh.param<double>("observation_trust/range_contrast", observation_trust_config.range_contrast, 0.10);
    nh.param<double>("observation_trust/residual_scale", observation_trust_config.residual_scale, 0.10);
    nh.param<double>("observation_trust/risk_threshold", observation_trust_config.risk_threshold, 0.80);
    std::string trust_unknown_policy, trust_audit_path;
    nh.param<std::string>("observation_trust/unknown_map_policy", trust_unknown_policy, "preserve");
    nh.param<std::string>("observation_trust/audit", trust_audit_path, "");
    std::string trust_audit_mode;
    nh.param<std::string>("observation_trust/audit_mode", trust_audit_mode, "full");
    if (trust_audit_mode != "full" && trust_audit_mode != "summary")
        throw std::runtime_error("invalid observation trust audit_mode; expected full or summary");
    observation_trust_full_audit = trust_audit_mode == "full";
    std::string trust_scan_mode;
    nh.param<std::string>("observation_trust/scan_mode", trust_scan_mode, "all");
    if (trust_scan_mode != "all" && trust_scan_mode != "matched" &&
        trust_scan_mode != "matched_residual")
        throw std::runtime_error("invalid observation trust scan_mode; expected all, matched or matched_residual");
    observation_trust_matched_scan = trust_scan_mode == "matched";
    observation_trust_residual_gated_scan = trust_scan_mode == "matched_residual";
    if (trust_unknown_policy != "preserve" && trust_unknown_policy != "reject")
        throw std::runtime_error("unknown trust map policy; expected preserve or reject");
    observation_trust_config.reject_unknown_map = trust_unknown_policy == "reject";
    if (observation_trust_residual_gated_scan && observation_trust_config.reject_unknown_map)
        throw std::runtime_error("matched_residual scan mode requires unknown_map_policy=preserve");
    observation_trust_config.validate();
    observation_trust_frame = observation_trust::Frame(observation_trust_config);
    if (reflection_map_admission)
        throw std::runtime_error("legacy reflection_map_admission is reserved; use observation_trust/map_admission");
    if (observation_trust_config.enable)
    {
        if (specular_enable || specular_quarantine_enable || specular_pose_opt_enable ||
            specular_measurement_weight_enable || specular_micro_enable || adaptive_noise_enable ||
            reflection_evidence_observe || reflection_oracle_injection_block ||
            !reflection_injection_index_path.empty() || reflection_observation_log_enable ||
            measurement_selection_enable || direction_soft_enable || schur_projection_enable || dcreg_enable ||
            native_direction_mode != "schur" || native_map_mode != "off" || extrinsic_est_en)
            throw std::runtime_error("observation trust requires P6, fixed extrinsics and no legacy intervention/Oracle");
        if (trust_audit_path.empty()) throw std::runtime_error("observation trust requires an audit path");
        observation_trust_audit.open(trust_audit_path);
        if (!observation_trust_audit) throw std::runtime_error("cannot open observation trust audit");
        if (observation_trust_full_audit)
        {
            observation_trust_audit << "frame,timestamp,point,event,state,scan_valid";
            if (observation_trust_residual_gated_scan)
                observation_trust_audit << ",scan_evaluated";
            observation_trust_audit << ",residual_valid,intensity_score,range_score,residual_score,allowed\n";
        }
        else
            observation_trust_audit << "frame,timestamp,points,unknown,supported,suspicious,measurement_rejected,map_rejected,initialization,downsampled,direct\n";
        if (observation_trust_config.reject_unknown_map)
            ROS_WARN("Trust rejects unknown map points, including initialization; no automatic bootstrap bypass is applied");
    }
    if (!reflection_injection_index_path.empty())
    {
        std::ifstream injection_file(reflection_injection_index_path);
        if (!injection_file.is_open())
            throw std::runtime_error("failed to open injection index file");
        string line;
        std::getline(injection_file, line);
        while (std::getline(injection_file, line))
        {
            std::stringstream stream(line);
            string field;
            vector<string> fields;
            while (std::getline(stream, field, ',')) fields.push_back(field);
            if (fields.size() < 2) continue;
            try
            {
                reflection_injection_indices[std::stoi(fields[0])].insert(std::stoi(fields[1]));
            }
            catch (const std::exception &)
            {
                continue;
            }
        }
        ROS_INFO("Loaded %zu injection-index frames from %s", reflection_injection_indices.size(),
                 reflection_injection_index_path.c_str());
    }
    if (reflection_observation_log_enable && reflection_observation_log_path.empty())
        throw std::runtime_error("reflection observation logging requires an output path");
    if (reflection_observation_log_enable)
    {
        reflection_observation_log.open(reflection_observation_log_path);
        if (!reflection_observation_log.is_open())
            throw std::runtime_error("failed to open reflection observation log");
        reflection_observation_log
            << "frame,stamp,path,index,body_x,body_y,body_z,world_x,world_y,world_z,intensity,"
               "scan_score,intensity_score,range_score,matched,residual_valid,residual,fused_score,"
               "injection_fraction,injection_class,oracle_blocked\n";
    }

    p_pre->set_specular_parameters(
        specular_enable || reflection_evidence_observe,
        preprocess_intensity_ratio_threshold,
        preprocess_intensity_ratio_weight,
        preprocess_range_jump_threshold,
        preprocess_range_jump_weight,
        preprocess_edge_structure_bonus,
        preprocess_nn_spread_threshold,
        preprocess_nn_spread_weight
    );
    cout<<"p_pre->lidar_type "<<p_pre->lidar_type<<endl;
    
    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    
    FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
    HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

    _featsArray.reset(new PointCloudXYZI());

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

    /*** debug record ***/
    FILE *fp;
    string pos_log_dir = root_dir + "/Log/pos_log.txt";
    fp = fopen(pos_log_dir.c_str(),"w");

    ofstream fout_pre, fout_out, fout_dbg;
    fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
    fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
    fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
    if (fout_pre && fout_out)
        cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
    else
        cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 100000);
    ros::Publisher pubLaserCloudCleanedMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map_cleaned", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/Odometry", 100000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path> 
            ("/path", 100000);
    ros::Publisher pubSpecularFrame = nh.advertise<sensor_msgs::PointCloud2>
            ("/specular_frame", 100000);
    ros::Publisher pubSpecularHistory = nh.advertise<sensor_msgs::PointCloud2>
            ("/specular_history", 100000);
    ros::Publisher pubSpecularPlanes = nh.advertise<visualization_msgs::Marker>
            ("/specular_planes", 100000);
    ros::Publisher pubLaserCloudCleaned = nh.advertise<sensor_msgs::PointCloud2>
            ("/laser_cloud_cleaned", 100000);
    pubCleanedCloud = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_cleaned", 100000);
    pubAmnmSelectedPoints = nh.advertise<sensor_msgs::PointCloud2>
            ("/amnm_selected_points", 100000);
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        ros::spinOnce();
        if(sync_packages(Measures)) 
        {
            // Initialize specular frame for this scan
            specular_frame.reset(new PointCloudXYZI());
            
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            ++baseline_frame_index;
            baseline_log_packet();
            baseline_log_state("prior");
            phase6_log_state("prior");

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            baseline_log_state("predicted");
            phase6_log_state("predicted");
            if (baseline_trace_active()) baseline_log_cloud("undistorted", feats_undistort->points);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            const int phase6_map_before_delete = phase6::enabled ? ikdtree.validnum() : 0;
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            if (mpaw_temporal)
                mpaw::restoreScanScores(*feats_undistort, *feats_down_body, filter_size_surf_min);
            if (reflection_observation_log_enable && !reflection_injection_indices.empty())
            {
                if (current_lidar_source_indices.size() != Measures.lidar->size() ||
                    feats_undistort->size() != Measures.lidar->size())
                    throw std::runtime_error("injection tracking requires one source index per scan point");
                vector<size_t> ordered_sources(Measures.lidar->size());
                std::iota(ordered_sources.begin(), ordered_sources.end(), 0);
                std::sort(ordered_sources.begin(), ordered_sources.end(),
                          [](size_t lhs, size_t rhs) {
                              return Measures.lidar->points[lhs].curvature < Measures.lidar->points[rhs].curvature;
                          });

                const auto frame_it = reflection_injection_indices.find(current_lidar_source_frame);
                const unordered_set<int> *injected_sources =
                    frame_it == reflection_injection_indices.end() ? nullptr : &frame_it->second;
                pcl::PointCloud<pcl::PointXYZI>::Ptr source_labels(new pcl::PointCloud<pcl::PointXYZI>());
                source_labels->resize(feats_undistort->size());
                size_t injected_after_preprocess = 0;
                for (size_t point_index = 0; point_index < feats_undistort->size(); ++point_index)
                {
                    const int source_index = current_lidar_source_indices[ordered_sources[point_index]];
                    const bool injected = injected_sources != nullptr && injected_sources->count(source_index) != 0;
                    const auto &point = feats_undistort->points[point_index];
                    source_labels->points[point_index].x = point.x;
                    source_labels->points[point_index].y = point.y;
                    source_labels->points[point_index].z = point.z;
                    source_labels->points[point_index].intensity = injected ? 1.0f : 0.0f;
                    if (injected) ++injected_after_preprocess;
                }
                pcl::VoxelGrid<pcl::PointXYZI> label_filter;
                label_filter.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
                label_filter.setInputCloud(source_labels);
                pcl::PointCloud<pcl::PointXYZI> downsampled_labels;
                label_filter.filter(downsampled_labels);
                downsample_injection_fractions.clear();
                if (downsampled_labels.size() == feats_down_body->size())
                {
                    downsample_injection_fractions.reserve(downsampled_labels.size());
                    for (size_t label_index = 0; label_index < downsampled_labels.size(); ++label_index)
                    {
                        const auto &label = downsampled_labels.points[label_index];
                        const auto &point = feats_down_body->points[label_index];
                        if (std::abs(label.x - point.x) > 1e-5 || std::abs(label.y - point.y) > 1e-5 ||
                            std::abs(label.z - point.z) > 1e-5)
                            throw std::runtime_error("injection voxel ordering mismatch");
                        downsample_injection_fractions.push_back(label.intensity);
                    }
                }
                if (downsampled_labels.size() != feats_down_body->size())
                    throw std::runtime_error("injection label/downsample size mismatch");
                size_t full = 0, mixed = 0, clean = 0;
                for (double fraction : downsample_injection_fractions)
                {
                    if (fraction == 1.0) ++full;
                    else if (fraction == 0.0) ++clean;
                    else ++mixed;
                }
                ROS_INFO("[InjectionFlow] frame=%d input=%d source=%zu injected=%zu downsample=%zu full=%zu mixed=%zu clean=%zu",
                         baseline_frame_index, current_lidar_source_frame, feats_undistort->size(),
                         injected_after_preprocess, downsample_injection_fractions.size(), full, mixed, clean);
            }
            if (baseline_trace_active()) baseline_log_cloud("downsampled", feats_down_body->points);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            if (observation_trust_config.enable)
            {
                const double trust_started = omp_get_wtime();
                const auto trust_scan = observation_trust_matched_scan || observation_trust_residual_gated_scan ?
                    std::vector<observation_trust::ScanEvidence>(feats_down_size) :
                    observation_trust::scanEvidence<PointType>(feats_down_body, observation_trust_config);
                observation_trust_frame.begin(trust_scan);
                observation_trust_scan_ms = (omp_get_wtime() - trust_started) * 1000.0;
                observation_trust_freeze_ms = 0.0;
                observation_trust_serialization_ms = 0.0;
                std::fill(observation_trust_states, observation_trust_states + 3, 0);
                std::fill(observation_trust_events, observation_trust_events + 3, 0);
                observation_trust_states[0] = feats_down_size;
                observation_trust_measurement_rejected = 0;
                observation_trust_map_rejected = 0;
                observation_trust_scan_queries_skipped = 0;
            }
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    if (observation_trust_config.enable)
                    {
                        PointVector admitted;
                        admitted.reserve(feats_down_size);
                        for (int index = 0; index < feats_down_size; ++index)
                            if (admit_observation_trust(index, observation_trust::MapPath::Initialization))
                                admitted.push_back(feats_down_world->points[index]);
                        if (admitted.size() >= NUM_MATCH_POINTS) ikdtree.Build(admitted);
                        else ROS_WARN_THROTTLE(1.0, "Trust admission leaves insufficient points to initialize map");
                        flush_observation_trust();
                    }
                    else ikdtree.Build(feats_down_world->points);
                }
                continue;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            double measurement_noise_var = (adaptive_noise_enable ? adaptive_noise_base_var : LASER_POINT_COV) * native_noise_multiplier;
            baseline_measurement_calls = 0;
            native_direction_mask.clear();
            native_schur_use_full_scan = false;
            measurement_selection_frozen = false;
            measurement_selection_mask.clear();
            measurement_first_candidates = measurement_last_candidates = measurement_frozen_count = 0;
            measurement_search_plane_time = measurement_selection_time = 0.0;
            plane_pca_qr_fail_count = 0;
            plane_pca_plane_pass_count = 0;
            plane_pca_quality_pass_count = 0;
            plane_pca_recovered_count = 0;
            if (geometry_diagnostics_enabled) geometry_diagnostic = GeometryDiagnostic();
            if (observability_enable) observability_analyzer.reset();
            if (observability_enable)
                observability_analyzer.setPriorCovariance(Eigen::MatrixXd(kf.get_P()));
            transport01::timestamp = lidar_end_time;
            mirror_ray_frozen = false;
            mirror_ray_active_rows = 0;
            mirror_surface_active_rows = 0;
            mirror_selected_rows = 0;
            mpaw_weighted_rows = 0;
            mpaw_removed_weight = 0.0;
            kf.update_iterated_dyn_share_modified(measurement_noise_var, solve_H_time);
            if (mirror_ray_audit.is_open())
            {
                mirror_ray_audit << lidar_end_time << ',' << confirmed_specular_planes.size() << ','
                                 << (mirror_ray_frozen ? std::count(mirror_ray_matches.begin(),
                                                                  mirror_ray_matches.end(), 1) : 0) << ','
                                 << mirror_ray_active_rows << ',' << mirror_ray_weight << ','
                                 << (mirror_ray_frozen ? std::count(mirror_ray_matches.begin(),
                                                                  mirror_ray_matches.end(), 2) : 0) << ','
                                 << mirror_surface_active_rows << ',' << mirror_selected_rows;
                if (mpaw_temporal)
                {
                    int support = confirmed_specular_planes.empty() ? 0 : specular_history_length;
                    for (const auto &plane : confirmed_specular_planes)
                        support = std::min(support, plane.stable_count);
                    mirror_ray_audit << ',' << specular_frame->size() << ',' << support
                                     << ',' << mpaw_weighted_rows << ',' << mpaw_removed_weight;
                }
                mirror_ray_audit << std::endl;
            }
            const double measurement_update_time = omp_get_wtime() - t_update_start;
            if (geometry_diagnostics_enabled)
            {
                const GeometryDiagnostic &diagnostic = geometry_diagnostic;
                ROS_INFO("[GeometryDiagnostic] stamp=%.9f frame=%d iteration=%d valid=%d down=%d matches=%d ratio=%.9f residual_median=%.9f residual_p95=%.9f lambda1=%.9f lambda2=%.9f lambda3=%.9f rho=%.9f weak_x=%.9f weak_y=%.9f weak_z=%.9f weak_frame=world direction_ambiguous=%d duration_ms=%.6f",
                         Measures.lidar_beg_time, baseline_frame_index, diagnostic.iteration,
                         diagnostic.valid ? 1 : 0, feats_down_size, diagnostic.matches,
                         feats_down_size > 0 ? static_cast<double>(diagnostic.matches) / feats_down_size : 0.0,
                         diagnostic.residual_median, diagnostic.residual_p95,
                         diagnostic.eigenvalues[0], diagnostic.eigenvalues[1], diagnostic.eigenvalues[2],
                         diagnostic.rho, diagnostic.weakest_world.x(), diagnostic.weakest_world.y(),
                         diagnostic.weakest_world.z(), diagnostic.direction_ambiguous ? 1 : 0,
                         diagnostic.duration_ms);
            }
            baseline_log_state("corrected");
            phase6_log_state("corrected");
            update_mirror_gains();
            state_point = kf.get_x();
            if (observability_enable)
                observability_analyzer.computePosteriorCovariance(Eigen::MatrixXd(kf.get_P()), measurement_noise_var);
            update_adaptive_noise_history(lidar_end_time);
            euler_cur = SO3ToEuler(state_point.rot);
            if (observability_enable && observability_log_enable &&
                !observability_analyzer.writeCsv(lidar_end_time, state_point.pos, euler_cur))
            {
                ROS_WARN("Observability CSV write failed; disabling logging only");
                observability_log_enable = false;
            }
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            map_incremental();
            t5 = omp_get_wtime();
            if(phase6::enabled)
            {
                std::vector<double> bounds;
                for(int axis=0; axis<3; ++axis)
                {
                    bounds.push_back(LocalMap_Points.vertex_min[axis]);
                    bounds.push_back(LocalMap_Points.vertex_max[axis]);
                }
                phase6::map(baseline_frame_index,lidar_end_time,phase6_map_before_delete,
                            featsFromMapNum,ikdtree.validnum(),add_point_size,kdtree_delete_counter,bounds);
            }
            if (baseline_diagnostics)
            {
                ROS_INFO("[MeasurementBudget] stamp=%.9f frame=%d enabled=%d mode=%s budget=%d first_candidates=%d last_candidates=%d frozen=%d final_used=%d search_plane_ms=%.6f selection_ms=%.6f matrix_build_ms=%.6f filter_solve_ms=%.6f update_other_ms=%.6f update_total_ms=%.6f frame_ms=%.6f backlog=%zu",
                         lidar_end_time, baseline_frame_index, measurement_selection_enable ? 1 : 0,
                         measurement_selection_mode.c_str(), measurement_selection_budget,
                         measurement_first_candidates, measurement_last_candidates, measurement_frozen_count,
                         effct_feat_num, measurement_search_plane_time * 1000.0,
                         measurement_selection_time * 1000.0, solve_time * 1000.0, solve_H_time * 1000.0,
                         (measurement_update_time - measurement_search_plane_time - measurement_selection_time - solve_time - solve_H_time) * 1000.0,
                         measurement_update_time * 1000.0, (t5 - t0) * 1000.0, lidar_buffer.size());
                ROS_INFO("[BaselineFrame] stamp=%.9f scan_end=%.9f point_ms_first=%.6f point_ms_last=%.6f input=%zu undist=%zu down=%d imu=%zu imu_first=%.9f imu_last=%.9f iterations=%d map_before=%d map_after=%d map_added=%d state=%s map_gain=%.9f weight_gain=%.9f projection_gain=%.9f frame_processing_ms=%.6f pca_qr_fail=%d pca_plane_pass=%d pca_quality_pass=%d pca_recovered=%d",
                    Measures.lidar_beg_time, lidar_end_time,
                    Measures.lidar->empty() ? 0.0 : Measures.lidar->points.front().curvature,
                    Measures.lidar->empty() ? 0.0 : Measures.lidar->points.back().curvature,
                    Measures.lidar->size(), feats_undistort->size(),
                    feats_down_size, Measures.imu.size(),
                    Measures.imu.empty() ? 0.0 : Measures.imu.front()->header.stamp.toSec(),
                    Measures.imu.empty() ? 0.0 : Measures.imu.back()->header.stamp.toSec(),
                    baseline_measurement_calls, featsFromMapNum, ikdtree.validnum(), add_point_size,
                    specular_runtime_mode_name(specular_runtime_mode), compute_mirror_map_gain(),
                    compute_mirror_weight_gain(), compute_mirror_projection_gain(), (t5-t0)*1000.0,
                    plane_pca_qr_fail_count, plane_pca_plane_pass_count, plane_pca_quality_pass_count, plane_pca_recovered_count);
            }
            if (geometry_audit_enabled)
            {
                ROS_INFO("[GeometryAuditFrame] stamp=%.9f frame=%d no_search=%d no_neighbors=%d too_far=%d plane_fail=%d residual_fail=%d accepted=%d local_x_min=%.6f local_x_max=%.6f local_y_min=%.6f local_y_max=%.6f local_z_min=%.6f local_z_max=%.6f delete_boxes=%zu deleted_points=%d map_valid=%d frame_processing_ms=%.6f last_call_no_search=%d last_call_no_neighbors=%d last_call_too_far=%d last_call_plane_fail=%d last_call_residual_fail=%d last_call_accepted=%d last_search_iteration=%d last_search_no_search=%d last_search_no_neighbors=%d last_search_too_far=%d last_search_plane_fail=%d last_search_residual_fail=%d last_search_accepted=%d",
                         Measures.lidar_beg_time, baseline_frame_index,
                         geometry_audit_counts[0], geometry_audit_counts[1], geometry_audit_counts[2],
                         geometry_audit_counts[3], geometry_audit_counts[4], geometry_audit_counts[5],
                         LocalMap_Points.vertex_min[0], LocalMap_Points.vertex_max[0],
                         LocalMap_Points.vertex_min[1], LocalMap_Points.vertex_max[1],
                         LocalMap_Points.vertex_min[2], LocalMap_Points.vertex_max[2],
                         cub_needrm.size(), kdtree_delete_counter, ikdtree.validnum(), (t5-t0)*1000.0,
                         geometry_audit_last_counts[0], geometry_audit_last_counts[1], geometry_audit_last_counts[2],
                         geometry_audit_last_counts[3], geometry_audit_last_counts[4], geometry_audit_last_counts[5],
                         geometry_audit_last_search_iteration,
                         geometry_audit_last_search_counts[0], geometry_audit_last_search_counts[1], geometry_audit_last_search_counts[2],
                         geometry_audit_last_search_counts[3], geometry_audit_last_search_counts[4], geometry_audit_last_search_counts[5]);
            }

            /*** Update specular history ***/
            update_specular_history();

            /*** Extract specular clusters and planes ***/
            auto clusters = extract_specular_clusters();
            extract_specular_planes(clusters);

            /*** Periodically purge map ***/
            specular_rebuild_counter++;
            if (specular_confirmed_map_active_now() &&
                !confirmed_specular_planes.empty() &&
                specular_rebuild_counter >= specular_rebuild_interval)
            {
                purge_mirror_occluded_points_from_map();
                specular_rebuild_counter = 0;
            }

            const bool publish_raw_map = pubLaserCloudMap.getNumSubscribers() > 0;
            const bool publish_filtered_map = pubLaserCloudCleanedMap.getNumSubscribers() > 0;
            if (publish_raw_map || publish_filtered_map || baseline_trace_active())
            {
                featsFromMap->clear();
                ikdtree.flatten(ikdtree.Root_Node, featsFromMap->points, NOT_RECORD);
                featsFromMap->width = featsFromMap->size();
                featsFromMap->height = 1;
                if (baseline_trace_active()) baseline_log_cloud("map_snapshot", featsFromMap->points);
                if (publish_raw_map) publish_map(pubLaserCloudMap);
                if (publish_filtered_map)
                {
                    const bool suppress = specular_map_suppression_active_now() ||
                                          specular_confirmed_map_active_now();
                    featsFromCleanedMap->clear();
                    for (const auto &pt : featsFromMap->points)
                    {
                        if (suppress && (is_point_on_mirror_surface(pt, confirmed_specular_planes) ||
                            is_point_occluded_by_mirror(pt, pos_lid, confirmed_specular_planes)))
                            continue;
                        featsFromCleanedMap->push_back(pt);
                    }
                    publish_cleaned_map(pubLaserCloudCleanedMap);
                }
            }

            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFull, laserCloudCleaned, pubLaserCloudCleaned);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);
            // publish_effect_world(pubLaserCloudEffect);

            if (pubCleanedCloud.getNumSubscribers() > 0)
            {
                sensor_msgs::PointCloud2 msg;
                pcl::toROSMsg(*laserCloudCleaned, msg);
                msg.header.stamp = ros::Time().fromSec(lidar_end_time);
                msg.header.frame_id = "map";
                pubCleanedCloud.publish(msg);
            }

            
            /******* Publish specular data *******/
            publish_specular_frame(pubSpecularFrame);
            publish_specular_history(pubSpecularHistory);
            publish_specular_planes(pubSpecularPlanes);

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
        }

        status = ros::ok();
        rate.sleep();
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    phase6::close();
    if (observation_trust_audit.is_open()) observation_trust_audit.close();
    fout_out.close();
    fout_pre.close();
    if (reflection_observation_log.is_open())
        reflection_observation_log.close();

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
