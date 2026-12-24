// Image transform and box filtering for the SSDLite graph from scripts/export_onnx.py.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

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

namespace ssd {

inline constexpr int kSize = 320;
inline constexpr std::size_t kInputValues = std::size_t{3} * kSize * kSize;

// Writes RGB planes in [-1, 1]. Matches torch's bilinear interpolate without antialiasing.
void preprocess(const ImageView& image, std::span<float> out);

// scores is anchors x classes with background first, boxes is anchors x 4 in 320-pixel
// coordinates. Returns detections above the threshold in frame coordinates, best first.
std::vector<Candidate> postprocess(std::span<const float> scores, std::span<const float> boxes,
                                   std::size_t classes, int width, int height, float threshold);

}  // namespace ssd
}  // namespace perceptloop
