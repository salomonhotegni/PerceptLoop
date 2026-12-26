#include "perceptloop/tracker.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#include "round.hpp"

namespace perceptloop {
namespace {

constexpr std::size_t kMaxTracks = 256;
constexpr double kMeasurementNoise = 9;
constexpr double kAccelerationNoise = 10000;  // (100 px/s^2)^2
constexpr double kGate = 0.25;                // Overlap that any match needs.
// A detection that looks less similar to a track than this belongs to another object. The
// limit is kLookNear if the detection also overlaps another track of the class by kNear.
constexpr double kLook = 0.6, kLookNear = 0.8, kNear = 0.1;
// At this overlap the box has not moved, so another look means other light, not another object.
constexpr double kStill = 0.9;
constexpr double kKeep = 0.8;  // Weight of the earlier views in the look of a track.

double center_x(const Box& b) { return static_cast<double>(b.left + b.right) / 2; }
double center_y(const Box& b) { return static_cast<double>(b.top + b.bottom) / 2; }

bool covered(const Box& box, const std::optional<Box>& region) {
    return !region || (region->left <= box.left && region->top <= box.top &&
                       box.right <= region->right && box.bottom <= region->bottom);
}

// People are never compared by look.
bool person(const std::string& label) {
    const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
    const auto first = std::find_if_not(label.begin(), label.end(), space);
    const auto last = std::find_if_not(label.rbegin(), label.rend(), space).base();
    std::string name(first, first < last ? last : first);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    static const std::set<std::string> people = {"person", "people", "human", "face", "pedestrian"};
    return people.contains(name);
}

double similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("Looks differ in length");
    double sum = 0;
    for (std::size_t k = 0; k < a.size(); ++k) sum += static_cast<double>(a[k]) * b[k];
    return sum;
}

}  // namespace

double iou(const Box& a, const Box& b) {
    const auto w = std::max<std::int64_t>(0, std::min(a.right, b.right) - std::max(a.left, b.left));
    const auto h = std::max<std::int64_t>(0, std::min(a.bottom, b.bottom) - std::max(a.top, b.top));
    const auto joint = (a.right - a.left) * (a.bottom - a.top) +
                       (b.right - b.left) * (b.bottom - b.top) - w * h;
    return joint > 0 ? static_cast<double>(w * h) / static_cast<double>(joint) : 0.0;
}

AxisFilter::AxisFilter(double start) : position(start) {}

void AxisFilter::predict(double dt) {
    position += dt * velocity;
    // P = F P F' + Q, with white acceleration noise.
    const double a00 = p00_ + dt * p10_, a01 = p01_ + dt * p11_;
    const double g0 = dt * dt / 2, g1 = dt;
    p00_ = a00 + a01 * dt + kAccelerationNoise * (g0 * g0);
    p01_ = a01 + kAccelerationNoise * (g0 * g1);
    p10_ = p10_ + p11_ * dt + kAccelerationNoise * (g1 * g0);
    p11_ = p11_ + kAccelerationNoise * (g1 * g1);
}

void AxisFilter::correct(double measured) {
    const double innovation = p00_ + kMeasurementNoise;
    const double k0 = p00_ / innovation, k1 = p01_ / innovation;
    const double error = measured - position;
    position += k0 * error;
    velocity += k1 * error;
    const double r0 = p00_, r1 = p01_;
    p00_ -= k0 * r0;
    p01_ -= k0 * r1;
    p10_ -= k1 * r0;
    p11_ -= k1 * r1;
}

Tracker::State::State(std::int64_t uid, const Detection& d, double t) : id(uid), last(d), seen(t) {
    reset_motion(d);
}

void Tracker::State::reset_motion(const Detection& d) {
    x = AxisFilter(center_x(d.box));
    y = AxisFilter(center_y(d.box));
}

void Tracker::State::predict(double dt, const std::optional<Motion>& motion) {
    if (motion && dt > 0) {
        const Shift camera = motion->camera.value_or(Shift{0, 0});
        x.position += camera[0];
        y.position += camera[1];
        if (const auto shift = motion->local.find(id); shift != motion->local.end()) {
            // Velocity is relative to camera translation.
            x.velocity = 0.2 * x.velocity + 0.8 * ((shift->second[0] - camera[0]) / dt);
            y.velocity = 0.2 * y.velocity + 0.8 * ((shift->second[1] - camera[1]) / dt);
        }
    }
    x.predict(dt);
    y.predict(dt);
    observed = false;
}

void Tracker::State::correct(const Detection& d, double t, bool reset) {
    if (reset) {
        reset_motion(d);
    } else {
        x.correct(center_x(d.box));
        y.correct(center_y(d.box));
    }
    last = d;
    seen = t;
    misses = 0;
    ++hits;
    observed = true;
}

Box Tracker::State::box() const {
    const auto w = last.box.right - last.box.left, h = last.box.bottom - last.box.top;
    const auto left = round_even(x.position - static_cast<double>(w) / 2);
    const auto top = round_even(y.position - static_cast<double>(h) / 2);
    return {left, top, left + w, top + h};
}

Tracker::Tracker(TrackerOptions options) : options_(options) {
    if (options_.confirmed_miss_limit < 1) {
        throw std::invalid_argument("Confirmed miss limit must be positive");
    }
}

// Whether a detection that overlaps track i shows a different object.
bool Tracker::differs(std::size_t i, const Detection& d, double overlap) const {
    if (states_[i].look.empty() || d.look.empty() || overlap >= kStill) return false;
    const double alike = similarity(states_[i].look, d.look);
    if (alike < kLook || alike >= kLookNear) return alike < kLook;
    for (std::size_t k = 0; k < states_.size(); ++k) {
        const auto& s = states_[k];
        if (k != i && s.hits >= 2 && s.last.label == d.label && iou(s.box(), d.box) >= kNear) {
            return true;
        }
    }
    return false;
}

// Blend the look of each clearly seen object.
void Tracker::remember() {
    for (auto& s : states_) {
        const auto& seen = s.last.look;
        if (!s.observed || seen.empty() || s.last.confidence < options_.start_confidence ||
            person(s.last.label)) {
            continue;
        }
        if (s.look.empty()) {
            s.look = seen;
            continue;
        }
        for (std::size_t k = 0; k < seen.size(); ++k) {
            s.look[k] = static_cast<float>(kKeep) * s.look[k] +
                        static_cast<float>(1 - kKeep) * seen[k];
        }
    }
}

// Greedy matching within a class, best overlap first. Ties go to the older track.
void Tracker::associate(double t, const std::vector<Detection>& detections,
                        std::vector<bool>& used) {
    std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < states_.size(); ++i) {
        const auto& state = states_[i];
        const Box box = state.box();
        for (std::size_t j = 0; j < detections.size(); ++j) {
            if (detections[j].label != state.last.label) continue;
            double score = iou(box, detections[j].box);
            if (score < kGate || differs(i, detections[j], score)) continue;
            // Favor uninterrupted matches during same-class overlap.
            if (options_.flow && state.misses) score *= std::pow(0.9, state.misses);
            pairs.emplace_back(-score, i, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    for (const auto& [_, i, j] : pairs) {
        if (states_[i].observed || used[j]) continue;
        states_[i].correct(detections[j], t);
        used[j] = true;
    }
}

// Reconnect a confirmed missed track only when the remaining pair is unique.
void Tracker::recover(double t, const std::vector<Detection>& detections, std::vector<bool>& used) {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::vector<int> per_track(states_.size()), per_detection(detections.size());
    for (std::size_t i = 0; i < states_.size(); ++i) {
        const auto& state = states_[i];
        if (state.observed || state.hits < 2) continue;
        if (options_.recover_last_observation) {
            if (state.misses > 2 || t - state.seen > 0.125) continue;
        } else if (!state.misses) {
            continue;
        }
        const Box projected = state.box();
        for (std::size_t j = 0; j < detections.size(); ++j) {
            const auto& d = detections[j];
            if (used[j] || d.label != state.last.label) continue;
            const double overlap = iou(state.last.box, d.box);
            const bool eligible = options_.recover_last_observation
                                      ? overlap >= 0.25
                                      : overlap >= 0.35 && iou(projected, d.box) >= 0.10;
            if (!eligible) continue;
            pairs.emplace_back(i, j);
            ++per_track[i];
            ++per_detection[j];
        }
    }
    const bool reset = options_.recover_last_observation && options_.reset_recovered_motion;
    for (const auto& [i, j] : pairs) {
        if (per_track[i] != 1 || per_detection[j] != 1) continue;
        states_[i].correct(detections[j], t, reset);
        used[j] = true;
    }
}

void Tracker::continue_weak(double t, const std::vector<Detection>& weak) {
    std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < states_.size(); ++i) {
        const auto& state = states_[i];
        if (state.observed || state.hits < 2) continue;
        const Box box = state.box();
        for (std::size_t j = 0; j < weak.size(); ++j) {
            if (weak[j].label != state.last.label) continue;
            const double score = iou(box, weak[j].box);
            if (score < options_.weak_iou || differs(i, weak[j], score)) continue;
            pairs.emplace_back(-score, i, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<bool> used(weak.size());
    for (const auto& [score, i, j] : pairs) {
        if (states_[i].observed || used[j]) continue;
        states_[i].correct(weak[j], t);
        used[j] = true;
    }
}

void Tracker::prune() {
    std::vector<std::pair<std::string, Box>> visible;
    for (const auto& s : states_) {
        if (s.observed) visible.emplace_back(s.last.label, s.box());
    }
    std::erase_if(states_, [&](const State& s) {
        if (s.hits < 2) return s.misses > 0;
        const bool occluded =
            options_.flow && s.misses >= 3 &&
            std::any_of(visible.begin(), visible.end(), [&](const auto& other) {
                return other.first == s.last.label && iou(s.box(), other.second) >= 0.3;
            });
        return s.misses >= std::max(options_.confirmed_miss_limit, occluded ? 5 : 0);
    });
}

std::vector<Track> Tracker::update(double t, const std::optional<std::vector<Detection>>& detections,
                                   const std::optional<Box>& region) {
    const double dt = time_ ? t - *time_ : 0.0;
    if (!(dt >= 0)) throw std::invalid_argument("Nonmonotonic tracking time");
    time_ = t;
    std::erase_if(states_, [&](const State& s) { return t - s.seen > options_.max_age; });
    for (auto& s : states_) s.predict(dt, motion_);
    motion_.reset();

    if (detections) {
        std::vector<Detection> strong, weak;
        for (const auto& d : *detections) {
            (d.confidence < options_.start_confidence ? weak : strong).push_back(d);
        }
        std::vector<bool> used(strong.size());
        associate(t, strong, used);
        if (options_.recover_overlap || options_.recover_last_observation) {
            recover(t, strong, used);
        }
        if (!weak.empty()) continue_weak(t, weak);
        for (auto& s : states_) {
            if (!s.observed && covered(s.box(), region)) ++s.misses;
        }
        prune();
        for (std::size_t j = 0; j < strong.size(); ++j) {
            if (!used[j] && states_.size() < kMaxTracks) {
                states_.emplace_back(++uid_, strong[j], t);
            }
        }
        remember();
    }

    std::vector<Track> tracks;
    for (const auto& s : states_) {
        if (options_.hide_stale && s.misses >= 3) continue;
        tracks.push_back({s.id, s.last.label, s.box(), s.last.confidence, s.observed, s.hits >= 2,
                          s.misses, t - s.seen, std::sqrt(std::max(0.0, s.x.variance())),
                          s.observed ? std::optional<Box>(s.last.box) : std::nullopt});
    }
    return tracks;
}

}  // namespace perceptloop
