// Types shared by the detectors.
#pragma once

#include <cstddef>
#include <cstdint>

#include "perceptloop/tracker.hpp"

namespace perceptloop {

// Interleaved 8-bit BGR, the layout OpenCV uses. The pixels are not copied.
struct ImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t stride = 0;  // bytes per row
};

struct Candidate {
    Box box;
    int label = 0;
    float score = 0;
};

}  // namespace perceptloop
