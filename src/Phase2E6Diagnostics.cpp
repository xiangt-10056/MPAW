#include "Phase2E6Diagnostics.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>

namespace phase6
{
bool enabled = false;
static bool logging = false;
static std::ofstream states, iterations, information, maps, sample_stream;

static void open(std::ofstream &stream, const std::string &path)
{
    stream.open(path);
    if (!stream) throw std::runtime_error("Phase2E6 diagnostic open failed: " + path);
    stream << std::setprecision(17);
}

void initialize(bool enable, bool csv, const std::string &directory)
{
    enabled = enable;
    logging = enable && csv;
    if (!logging) return;
    open(states, directory + "/state_snapshots.csv");
    states << "frame,begin,end,stage,preprocessed,imu";
    for (const auto &block : std::vector<std::pair<std::string, int>>{
        {"pos",3},{"vel",3},{"quat",4},{"bg",3},{"ba",3},{"grav",3},{"extquat",4},{"extt",3}})
        for (int axis=0; axis<block.second; ++axis) states << ',' << block.first << '_' << axis;
    for (int row=0; row<23; ++row) for (int column=0; column<23; ++column)
        states << ",P_" << row << '_' << column;
    states << '\n';
    open(iterations, directory + "/iteration_raw.csv");
    iterations << "frame,timestamp,iteration,valid,search_iteration,preprocessed,downsampled,used,search_count,neighbor_complete,plane_attempt,plane_success,cached_excluded,no_neighbors,too_far,plane_fail,residual_fail,accepted,bookkeeping_total,raw_count,raw_signed_mean,raw_abs_mean,raw_signed_p05,raw_signed_median,raw_signed_p95,raw_rms,used_signed_mean,used_abs_mean,used_signed_p05,used_signed_median,used_signed_p95,used_abs_median,used_abs_p95,used_rms,used_abs_max,nn_distance_sq_median,nn_distance_sq_p95,nonfinite_raw,nonfinite_H_h\n";
    open(information, directory + "/information_raw.csv");
    information << "frame,timestamp,iteration,valid,R_scalar,R_dimension,H_rows,H_columns";
    for (int row=0; row<3; ++row) for (int column=0; column<3; ++column) information << ",RWI_" << row << '_' << column;
    information << ",linearization_x,linearization_y,linearization_z";
    for (int row=0; row<12; ++row) for (int column=0; column<12; ++column) information << ",I_" << row << '_' << column;
    information << '\n';
    open(maps, directory + "/map_raw.csv");
    maps << "frame,timestamp,before_delete,before_insert,after_insert,insertion_candidates,box_deleted,map_delta_after_insert";
    for (int axis=0; axis<3; ++axis) maps << ",min_" << axis << ",max_" << axis;
    maps << '\n';
    open(sample_stream, directory + "/correspondence_samples.csv");
    sample_stream << "frame,timestamp,iteration,down_index,body_x,body_y,body_z,world_x,world_y,world_z,normal_x,normal_y,normal_z,plane_d,h";
    for(int column=0; column<6; ++column) sample_stream << ",H_" << column;
    for(int neighbor=0; neighbor<5; ++neighbor) for (int axis=0; axis<3; ++axis) sample_stream << ",neighbor_" << neighbor << '_' << axis;
    sample_stream << '\n';
}

void state(int frame, double begin, double end, const char *stage, int points, int imu,
           const std::vector<double> &values, const Eigen::MatrixXd &covariance)
{
    if (!enabled) return;
    if (values.size()!=26 || covariance.rows()!=23 || covariance.cols()!=23)
        throw std::runtime_error("Phase2E6 state schema");
    if (!logging) return;
    states << frame << ',' << begin << ',' << end << ',' << stage << ',' << points << ',' << imu;
    for (double value: values) states << ',' << value;
    for(int row=0; row<23; ++row) for(int column=0; column<23; ++column) states << ',' << covariance(row,column);
    states << '\n';
}

static double quantile(const std::vector<double> &sorted, double fraction)
{
    if (sorted.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double index = fraction*(sorted.size()-1);
    const size_t lower = static_cast<size_t>(index);
    const size_t upper = std::min(lower+1, sorted.size()-1);
    return sorted[lower] + (sorted[upper]-sorted[lower])*(index-lower);
}

struct Distribution
{
    double mean, absolute_mean, p05, median, p95, rms, absolute_median, absolute_p95, absolute_max;
};

static Distribution distribution(std::vector<double> values)
{
    std::vector<double> absolute;
    double total=0, absolute_total=0, squared=0;
    for(double value: values)
    {
        total+=value;
        absolute_total+=std::abs(value);
        squared+=value*value;
        absolute.push_back(std::abs(value));
    }
    std::sort(values.begin(), values.end());
    std::sort(absolute.begin(), absolute.end());
    const double denominator = values.empty() ? std::numeric_limits<double>::quiet_NaN() : values.size();
    return {total/denominator,absolute_total/denominator,quantile(values,.05),quantile(values,.5),quantile(values,.95),
            std::sqrt(squared/denominator),quantile(absolute,.5),quantile(absolute,.95),quantile(absolute,1)};
}

void iteration(int frame, double stamp, int count, bool valid, bool search, int preprocessed,
               int downsampled, const std::vector<Candidate> &candidates, const Eigen::MatrixXd &jacobian,
               const Eigen::VectorXd &residual, double noise, const Eigen::Matrix3d &rotation, const Eigen::Vector3d &position)
{
    if (!enabled) return;
    int reasons[6]={0,0,0,0,0,0};
    int searched=0, neighbor=0, attempted=0, success=0, invalid=0;
    std::vector<double> raw, used, distances;
    for (const auto &candidate: candidates)
    {
        ++reasons[candidate.reason];
        searched+=candidate.searched;
        neighbor+=candidate.searched && candidate.neighbors_complete;
        attempted+=candidate.plane_attempt;
        success+=candidate.plane_success;
        if (candidate.plane_success)
        {
            if(std::isfinite(candidate.raw_residual)) raw.push_back(candidate.raw_residual);
            else ++invalid;
        }
        if(candidate.searched && std::isfinite(candidate.neighbor_distance_sq)) distances.push_back(candidate.neighbor_distance_sq);
    }
    int nonfinite=0;
    for(int row=0; row<residual.size(); ++row)
    {
        if(std::isfinite(residual[row])) used.push_back(residual[row]); else ++nonfinite;
    }
    for(int row=0; row<jacobian.rows(); ++row) for(int column=0; column<jacobian.cols(); ++column)
        nonfinite+=!std::isfinite(jacobian(row,column));
    const Distribution initial=distribution(raw), actual=distribution(used);
    std::sort(distances.begin(), distances.end());
    Eigen::MatrixXd info=Eigen::MatrixXd::Zero(12,12);
    if(valid && jacobian.rows()>0) info.noalias()=jacobian.transpose()*jacobian/noise;
    if (!logging) return;
    iterations << frame << ',' << stamp << ',' << count << ',' << valid << ',' << search << ',' << preprocessed << ','
               << downsampled << ',' << residual.size() << ',' << searched << ',' << neighbor << ',' << attempted << ',' << success;
    for(int reason: reasons) iterations << ',' << reason;
    iterations << ',' << std::accumulate(reasons,reasons+6,0) << ',' << raw.size() << ',' << initial.mean << ','
               << initial.absolute_mean << ',' << initial.p05 << ',' << initial.median << ',' << initial.p95 << ',' << initial.rms
               << ',' << actual.mean << ',' << actual.absolute_mean << ',' << actual.p05 << ',' << actual.median << ',' << actual.p95
               << ',' << actual.absolute_median << ',' << actual.absolute_p95 << ',' << actual.rms << ',' << actual.absolute_max
               << ',' << quantile(distances,.5) << ',' << quantile(distances,.95) << ',' << invalid << ',' << nonfinite << '\n';
    information << frame << ',' << stamp << ',' << count << ',' << valid << ',' << noise << ',' << residual.size() << ',' << jacobian.rows() << ',' << jacobian.cols();
    for(int row=0; row<3; ++row) for(int column=0; column<3; ++column) information << ',' << rotation(row,column);
    for(int axis=0; axis<3; ++axis) information << ',' << position[axis];
    for(int row=0; row<12; ++row) for(int column=0; column<12; ++column) information << ',' << info(row,column);
    information << '\n';
}

void map(int frame, double stamp, int before_delete, int before_insert, int after,
         int candidates, int deleted, const std::vector<double> &bounds)
{
    if (!logging) return;
    maps << frame << ',' << stamp << ',' << before_delete << ',' << before_insert << ',' << after << ','
         << candidates << ',' << deleted << ',' << after-before_insert;
    for(double value: bounds) maps << ',' << value;
    maps << '\n';
}

void samples(int frame, double stamp, int count, const Eigen::MatrixXd &values)
{
    if(!logging) return;
    for(int row=0; row<values.rows(); ++row)
    {
        sample_stream << frame << ',' << stamp << ',' << count;
        for(int column=0; column<values.cols(); ++column) sample_stream << ',' << values(row,column);
        sample_stream << '\n';
    }
}

void close()
{
    states.close(); iterations.close(); information.close(); maps.close(); sample_stream.close();
}
}
