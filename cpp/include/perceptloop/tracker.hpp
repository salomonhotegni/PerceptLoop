// C++ port of perceptloop.tracking.Tracker.
//
// Boxes are integer pixel coordinates in the original frame. Times are monotonic
// seconds. Optical flow is not computed here: pass its result to set_motion().
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace perceptloop {

struct Box {
    std::int64_t left = 0, top = 0, right = 0, bottom = 0;
    bool operator==(const Box&) const = default;
};

double iou(const Box& a, const Box& b);

struct Detection {
    Box box;
    std::string label;
    double confidence = 0;
    // Unit vector for what the box shows, or empty. A track does not jump to an object that
    // looks different.
    std::vector<float> look = {};
};

struct Track {
    std::int64_t id = 0;
    std::string label;
    Box box;
    double last_confidence = 0;
    bool observed = false;
    bool confirmed = false;
    int misses = 0;
    double age_since_seen = 0;
    double sigma_px = 0;
    std::optional<Box> measurement;
};

using Shift = std::array<double, 2>;

struct Motion {
    std::optional<Shift> camera;
    std::map<std::int64_t, Shift> local;
};

struct TrackerOptions {
    double max_age = 1.0;
    bool flow = false;
    int confirmed_miss_limit = 3;
    bool recover_overlap = false;
    bool hide_stale = false;
    bool recover_last_observation = false;
    bool reset_recovered_motion = false;
    // Weaker detections only continue confirmed tracks, after the others are matched.
    double start_confidence = 0;
    double weak_iou = 0.5;
};

// Constant-velocity filter for one axis. The axes of the Python filter never mix,
// so its 4x4 matrices split into two of these.
class AxisFilter {
public:
    explicit AxisFilter(double position = 0);
    void predict(double dt);
    void correct(double measured);
    double position = 0, velocity = 0;
    double variance() const { return p00_; }

private:
    double p00_ = 9, p01_ = 0, p10_ = 0, p11_ = 40000;
};

// Copying a Tracker gives an independent snapshot.
class Tracker {
public:
    explicit Tracker(TrackerOptions options = {});

    // Applies to the next update only.
    void set_motion(Motion motion) { motion_ = std::move(motion); }

    // nullopt means the detector was skipped, so tracks are only predicted.
    // An empty list means it ran and found nothing, which counts as a miss.
    // With a region, tracks outside it are not charged with a miss.
    std::vector<Track> update(double t, const std::optional<std::vector<Detection>>& detections,
                              const std::optional<Box>& region = std::nullopt);

private:
    struct State {
        State(std::int64_t uid, const Detection& d, double t);
        void reset_motion(const Detection& d);
        void predict(double dt, const std::optional<Motion>& motion);
        void correct(const Detection& d, double t, bool reset = false);
        Box box() const;

        std::int64_t id;
        Detection last;
        double seen;
        int hits = 1;
        int misses = 0;
        bool observed = true;
        AxisFilter x, y;
        std::vector<float> look;
    };

    bool differs(std::size_t i, const Detection& d, double overlap) const;
    void remember();
    void associate(double t, const std::vector<Detection>& detections, std::vector<bool>& used);
    void recover(double t, const std::vector<Detection>& detections, std::vector<bool>& used);
    void continue_weak(double t, const std::vector<Detection>& weak);
    void prune();

    TrackerOptions options_;
    std::vector<State> states_;
    std::int64_t uid_ = 0;
    std::optional<double> time_;
    std::optional<Motion> motion_;
};

}  // namespace perceptloop
