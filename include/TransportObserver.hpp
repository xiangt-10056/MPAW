#pragma once
#include <zlib.h>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace transport01
{
using Cov = Eigen::Matrix<double,23,23>;
using Vec = Eigen::Matrix<double,23,1>;
double timestamp = 0;
gzFile measurements = nullptr;
std::ofstream transports;
int last_iteration = 0;

void write(const double *data, size_t count)
{
    const unsigned bytes = static_cast<unsigned>(count*sizeof(double));
    if (gzwrite(measurements, data, bytes) != static_cast<int>(bytes)) throw std::runtime_error("transport measurement write failed");
}

void initialize(const std::string &directory)
{
    if (directory.empty()) return;
    measurements = gzopen((directory+"/measurements.bin.gz").c_str(), "wb1");
    if (!measurements) throw std::runtime_error("transport measurement open failed");
    transports.open(directory+"/transport.csv");
    if (!transports) throw std::runtime_error("transport CSV open failed");
    transports << std::setprecision(17) << "timestamp,iterations,SO3_difference,S2_difference";
    for (const std::string term : {"legacy","fixed"})
        for (int row=0; row<23; ++row)
            for (int column=0; column<23; ++column) transports << ',' << term << '_' << row << '_' << column;
    transports << '\n';
    std::atexit([](){ if (measurements) gzclose(measurements); });
}

void iteration(int index, const Eigen::MatrixXd &jacobian, const Eigen::VectorXd &residual,
               const Cov &prior, const Vec &gain_residual, const Cov &gain_jacobian, const Vec &increment, double variance)
{
    last_iteration=index+2;
    const double header[4]={timestamp,static_cast<double>(index+2),static_cast<double>(jacobian.rows()),variance};
    write(header,4);
    Eigen::MatrixXd gain;
    if (jacobian.rows()<23)
    {
        Eigen::MatrixXd full=Eigen::MatrixXd::Zero(jacobian.rows(),23);full.leftCols(12)=jacobian;
        gain=prior*full.transpose()*(full*prior*full.transpose()/variance+Eigen::MatrixXd::Identity(jacobian.rows(),jacobian.rows())).inverse()/variance;
    }
    else
    {
        Cov precision=(prior/variance).inverse();
        precision.topLeftCorner<12,12>()+=jacobian.transpose()*jacobian;
        const Cov inverse=precision.inverse();
        gain=inverse.leftCols<12>()*jacobian.transpose();
    }
    write(jacobian.data(),jacobian.size());write(residual.data(),residual.size());
    write(gain.data(),gain.size());write(prior.data(),prior.size());
    write(gain_residual.data(),23);write(gain_jacobian.data(),529);write(increment.data(),23);
}

Cov transport(state_ikfom base, state_ikfom updated, const Vec &increment)
{
    Cov result=Cov::Identity();
    for (const auto &entry : updated.SO3_state)
    {
        MTK::vect<3,double> delta=increment.segment<3>(entry.first);
        result.block<3,3>(entry.first,entry.first)=MTK::A_matrix(delta).transpose();
    }
    for (const auto &entry : updated.S2_state)
    {
        Eigen::Matrix<double,2,3> basis;Eigen::Matrix<double,3,2> derivative;
        MTK::vect<2,double> delta=increment.segment<2>(entry.first);
        updated.S2_Nx_yy(basis,entry.first);base.S2_Mx(derivative,delta,entry.first);
        result.block<2,2>(entry.first,entry.first)=basis*derivative;
    }
    return result;
}

void final(const state_ikfom &predicted, const state_ikfom &before, const state_ikfom &updated, const Vec &increment)
{
    const Cov legacy=transport(predicted,updated,increment);
    const Cov fixed=transport(before,updated,increment);
    transports << timestamp << ',' << last_iteration << ',' << (legacy.block<3,3>(3,3)-fixed.block<3,3>(3,3)).norm()
               << ',' << (legacy.block<2,2>(21,21)-fixed.block<2,2>(21,21)).norm();
    for (const Cov &matrix : {legacy,fixed})
        for (int row=0; row<23; ++row)
            for (int column=0; column<23; ++column) transports << ',' << matrix(row,column);
    transports << '\n';
}
}
