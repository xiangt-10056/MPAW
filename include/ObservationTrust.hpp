#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace observation_trust
{
enum class State { Unknown, Supported, Suspicious };
enum class MapPath { Initialization, Downsampled, Direct };

struct Config
{
    bool enable = false;
    bool measurement_reject = false;
    bool map_admission = false;
    bool experimental_actions = false;
    bool reject_unknown_map = false;
    int neighbors = 7;
    double neighborhood_radius = 1.0;
    double intensity_ratio = 2.0;
    double range_contrast = 0.10;
    double residual_scale = 0.10;
    double risk_threshold = 0.80;

    void validate() const
    {
        if (neighbors < 3 || neighbors > 64 ||
            !std::isfinite(neighborhood_radius) || neighborhood_radius <= 0.0 ||
            !std::isfinite(intensity_ratio) || intensity_ratio <= 1.0 ||
            !std::isfinite(range_contrast) || range_contrast <= 0.0 ||
            !std::isfinite(residual_scale) || residual_scale <= 0.0 ||
            !std::isfinite(risk_threshold) || risk_threshold <= 0.0 || risk_threshold > 1.0)
            throw std::invalid_argument("invalid observation_trust parameters");
        if ((measurement_reject || map_admission) && (!enable || !experimental_actions))
            throw std::invalid_argument("trust actions require enable and experimental_actions");
        if (reject_unknown_map && !map_admission)
            throw std::invalid_argument("reject_unknown_map requires map_admission");
    }
};

struct ScanEvidence
{
    bool valid = false;
    bool evaluated = false;
    double intensity = std::numeric_limits<double>::quiet_NaN();
    double range = std::numeric_limits<double>::quiet_NaN();
};

struct Evidence
{
    ScanEvidence scan;
    bool residual_valid = false;
    double residual = std::numeric_limits<double>::quiet_NaN();
    State state = State::Unknown;
};

inline bool unitScore(double value)
{
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

inline double clipped(double value)
{
    return std::max(0.0, std::min(1.0, value));
}

inline double residualScore(double absolute_residual, const Config &config)
{
    return clipped(absolute_residual / config.residual_scale);
}

inline bool residualCanTriggerRisk(double absolute_residual, const Config &config)
{
    return std::isfinite(absolute_residual) && absolute_residual >= 0.0 &&
           residualScore(absolute_residual, config) >= config.risk_threshold;
}

inline Evidence classify(const ScanEvidence &scan, double absolute_residual,
                         bool matched, const Config &config)
{
    Evidence evidence;
    evidence.scan = scan;
    evidence.scan.valid = scan.valid && unitScore(scan.intensity) && unitScore(scan.range);
    evidence.residual_valid = matched && std::isfinite(absolute_residual) && absolute_residual >= 0.0;
    if (evidence.residual_valid)
        evidence.residual = residualScore(absolute_residual, config);
    if (!evidence.scan.valid || !evidence.residual_valid) return evidence;
    evidence.state = scan.intensity >= config.risk_threshold &&
                     scan.range >= config.risk_threshold &&
                     evidence.residual >= config.risk_threshold ? State::Suspicious : State::Supported;
    return evidence;
}

inline const char *stateName(State state)
{
    if (state == State::Supported) return "supported";
    if (state == State::Suspicious) return "suspicious";
    return "unknown";
}

inline const char *pathName(MapPath path)
{
    if (path == MapPath::Initialization) return "initialization";
    if (path == MapPath::Direct) return "direct";
    return "downsampled";
}

class Frame
{
public:
    explicit Frame(const Config &config = Config()) : config_(config) { config_.validate(); }

    void begin(const std::vector<ScanEvidence> &scan)
    {
        frozen_ = false;
        evidence_.clear();
        evidence_.reserve(scan.size());
        for (const auto &entry : scan)
            evidence_.push_back(classify(entry, 0.0, false, config_));
    }

    void freeze(const std::vector<double> &residuals, const std::vector<unsigned char> &matched,
                const std::vector<ScanEvidence> *scan = nullptr)
    {
        if (frozen_) return;
        if (residuals.size() != evidence_.size() || matched.size() != evidence_.size())
            throw std::invalid_argument("trust evidence/point identity mismatch");
        if (scan && scan->size() != evidence_.size())
            throw std::invalid_argument("trust scan/point identity mismatch");
        for (std::size_t index = 0; index < evidence_.size(); ++index)
            evidence_[index] = classify(scan ? (*scan)[index] : evidence_[index].scan,
                                       residuals[index], matched[index] != 0, config_);
        frozen_ = true;
    }

    bool measurementAllowed(std::size_t index) const
    {
        return !config_.enable || !config_.measurement_reject || at(index).state != State::Suspicious;
    }

    bool mapAllowed(std::size_t index) const
    {
        if (!config_.enable || !config_.map_admission) return true;
        const State state = at(index).state;
        return state != State::Suspicious && !(config_.reject_unknown_map && state == State::Unknown);
    }

    const Evidence &at(std::size_t index) const { return evidence_.at(index); }
    std::size_t size() const { return evidence_.size(); }
    bool frozen() const { return frozen_; }

private:
    Config config_;
    bool frozen_ = false;
    std::vector<Evidence> evidence_;
};
}
