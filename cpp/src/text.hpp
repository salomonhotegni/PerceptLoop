// The line formats described in docs/cpp_runtime.md.
#pragma once

#include <optional>
#include <ostream>
#include <vector>

#include "perceptloop/tracker.hpp"

namespace perceptloop {

inline void write_tracks(std::ostream& out, std::size_t frame, const std::vector<Track>& tracks) {
    for (const auto& t : tracks) {
        out << frame << ' ' << t.id << ' ' << t.box.left << ' ' << t.box.top << ' ' << t.box.right
            << ' ' << t.box.bottom << ' ' << t.last_confidence << ' ' << t.observed << ' '
            << t.confirmed << ' ' << t.misses << ' ' << t.age_since_seen << ' ' << t.sigma_px << ' '
            << t.label << '\n';
    }
}

inline void write_detections(std::ostream& out, double t,
                             const std::optional<std::vector<Detection>>& detections) {
    out << "frame " << t << (detections ? " detect\n" : " predict\n");
    if (!detections) return;
    for (const auto& d : *detections) {
        out << "det " << d.box.left << ' ' << d.box.top << ' ' << d.box.right << ' '
            << d.box.bottom << ' ' << d.confidence << ' ' << d.label << '\n';
    }
}

}  // namespace perceptloop
