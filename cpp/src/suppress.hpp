// Non-maximum suppression shared by the detectors.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace perceptloop {

using Corners = std::array<float, 4>;

struct Scored {
    float score;
    int label;
    Corners box;
};

inline float area(const Corners& b) { return (b[2] - b[0]) * (b[3] - b[1]); }

inline float iou(const Corners& a, const Corners& b) {
    const float w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float joint = w * h;
    return joint / (area(a) + area(b) - joint);
}

// Takes the candidates of each class. Within a class, uses the best `limit` and drops a box
// that overlaps a better one. Returns the best `limit` overall, best first.
inline std::vector<Scored> suppress(std::vector<std::vector<Scored>>& found, float overlap,
                                    std::size_t limit) {
    const auto better = [](const Scored& a, const Scored& b) { return a.score > b.score; };
    std::vector<Scored> kept;
    for (auto& group : found) {
        std::stable_sort(group.begin(), group.end(), better);
        if (group.size() > limit) group.resize(limit);
        const auto start = static_cast<std::ptrdiff_t>(kept.size());
        for (const auto& candidate : group) {
            const bool duplicate =
                std::any_of(kept.begin() + start, kept.end(), [&](const Scored& k) {
                    return iou(k.box, candidate.box) > overlap;
                });
            if (!duplicate) kept.push_back(candidate);
        }
    }
    std::stable_sort(kept.begin(), kept.end(), better);
    if (kept.size() > limit) kept.resize(limit);
    return kept;
}

}  // namespace perceptloop
