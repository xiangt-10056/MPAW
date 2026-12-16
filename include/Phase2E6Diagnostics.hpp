#pragma once
#include <Eigen/Core>
#include <limits>
#include <string>
#include <vector>

namespace phase6
{
extern bool enabled;
struct Candidate
{
    int reason = 0;
    bool searched = false;
    bool neighbors_complete = false;
    bool plane_attempt = false;
    bool plane_success = false;
    double raw_residual = std::numeric_limits<double>::quiet_NaN();
    double neighbor_distance_sq = std::numeric_limits<double>::quiet_NaN();
};
void initialize(bool enable, bool csv, const std::string &directory);
void state(int frame, double begin, double end, const char *stage,
           int points, int imu, const std::vector<double> &values, const Eigen::MatrixXd &covariance);
void iteration(int frame, double stamp, int iteration, bool valid, bool search,
               int preprocessed, int downsampled, const std::vector<Candidate> &candidates,
               const Eigen::MatrixXd &jacobian, const Eigen::VectorXd &residual,
               double noise, const Eigen::Matrix3d &rotation, const Eigen::Vector3d &position);
void map(int frame, double stamp, int before_delete, int before_insert, int after,
         int candidates, int deleted, const std::vector<double> &bounds);
void samples(int frame, double stamp, int iteration, const Eigen::MatrixXd &values);
void close();
}
