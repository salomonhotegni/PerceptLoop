#include "perceptloop/yolox.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "image.hpp"
#include "round.hpp"
#include "suppress.hpp"

namespace perceptloop::yolox {
namespace {

constexpr float kNmsIou = 0.65f;
constexpr std::size_t kTopK = 300;
constexpr float kGray = 114.0f;

double ratio(int width, int height, int image_width, int image_height) {
    return std::min(static_cast<double>(width) / image_width,
                    static_cast<double>(height) / image_height);
}

}  // namespace

std::size_t anchors(int width, int height) {
    if (width < kStride || height < kStride || width % kStride || height % kStride) {
        throw std::invalid_argument("YOLOX input sides must be multiples of 32");
    }
    std::size_t count = 0;
    for (const int stride : {8, 16, 32}) {
        count += static_cast<std::size_t>(width / stride) * static_cast<std::size_t>(height / stride);
    }
    return count;
}

void preprocess(const ImageView& image, int width, int height, std::span<float> out) {
    const std::size_t plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (out.size() != 3 * plane) throw std::invalid_argument("Wrong input buffer size");
    if (image.width < 1 || image.height < 1) throw std::invalid_argument("Invalid image");
    const double r = ratio(width, height, image.width, image.height);
    const int w = std::max(1, static_cast<int>(image.width * r));
    const int h = std::max(1, static_cast<int>(image.height * r));
    if (w < width || h < height) std::fill(out.begin(), out.end(), kGray);
    float* target = out.data();
    const auto row = static_cast<std::size_t>(width);
    resize(image, w, h, [&](std::size_t channel, std::size_t y, std::size_t x, float value) {
        target[channel * plane + y * row + x] = value;
    });
}

std::vector<Candidate> postprocess(std::span<const float> output, std::size_t classes, int width,
                                   int height, int image_width, int image_height,
                                   float threshold) {
    const std::size_t values = 5 + classes;
    if (!classes || output.size() != anchors(width, height) * values) {
        throw std::invalid_argument("Unexpected detector output shape");
    }
    const auto scale = static_cast<float>(ratio(width, height, image_width, image_height));
    const auto right = static_cast<float>(image_width), bottom = static_cast<float>(image_height);
    std::vector<std::vector<Scored>> found(classes);
    const float* row = output.data();
    for (const int stride : {8, 16, 32}) {
        const auto step = static_cast<float>(stride);
        for (int y = 0; y < height / stride; ++y) {
            for (int x = 0; x < width / stride; ++x, row += values) {
                if (!(row[4] > threshold)) continue;  // class scores are at most 1
                Corners box{};
                bool decoded = false;
                for (std::size_t label = 0; label < classes; ++label) {
                    const float score = row[4] * row[5 + label];
                    if (!(score > threshold)) continue;
                    if (!decoded) {
                        const float cx = (row[0] + static_cast<float>(x)) * step;
                        const float cy = (row[1] + static_cast<float>(y)) * step;
                        const float w = std::exp(row[2]) * step, h = std::exp(row[3]) * step;
                        box = {std::clamp((cx - w / 2) / scale, 0.0f, right),
                               std::clamp((cy - h / 2) / scale, 0.0f, bottom),
                               std::clamp((cx + w / 2) / scale, 0.0f, right),
                               std::clamp((cy + h / 2) / scale, 0.0f, bottom)};
                        decoded = true;
                    }
                    found[label].push_back({score, static_cast<int>(label), box});
                }
            }
        }
    }
    std::vector<Candidate> result;
    for (const auto& k : suppress(found, kNmsIou, kTopK)) {
        result.push_back({{round_even(k.box[0]), round_even(k.box[1]), round_even(k.box[2]),
                           round_even(k.box[3])},
                          k.label,
                          k.score});
    }
    return result;
}

}  // namespace perceptloop::yolox
