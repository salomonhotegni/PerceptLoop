// Image transform and box decoding for the YOLOX graphs from scripts/prepare_yolox.py.
#pragma once

#include <span>
#include <vector>

#include "perceptloop/image.hpp"

namespace perceptloop::yolox {

inline constexpr int kStride = 32;  // input sides must be a multiple of this

// Anchors for a width x height input: one per cell of the grids with stride 8, 16 and 32.
std::size_t anchors(int width, int height);

// Writes BGR planes from 0 to 255. The image keeps its aspect ratio in the top left corner,
// and the rest is gray.
void preprocess(const ImageView& image, int width, int height, std::span<float> out);

// output is anchors x (5 + classes): center, size, objectness and class scores. Returns
// detections above the threshold in pixels of the image, best first.
std::vector<Candidate> postprocess(std::span<const float> output, std::size_t classes, int width,
                                   int height, int image_width, int image_height, float threshold);

}  // namespace perceptloop::yolox
