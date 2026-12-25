#include "perceptloop/ssd.hpp"

#include <algorithm>
#include <stdexcept>

#include "image.hpp"
#include "round.hpp"
#include "suppress.hpp"

namespace perceptloop::ssd {
namespace {

constexpr float kNmsIou = 0.55f;
constexpr std::size_t kTopK = 300;

}  // namespace

void preprocess(const ImageView& image, std::span<float> out) {
    if (out.size() != kInputValues) throw std::invalid_argument("Wrong input buffer size");
    constexpr std::size_t side = kSize;
    float* target = out.data();
    resize(image, kSize, kSize, [&](std::size_t channel, std::size_t y, std::size_t x, float v) {
        target[((2 - channel) * side + y) * side + x] = v / 127.5f - 1.0f;
    });
}

std::vector<Candidate> postprocess(std::span<const float> scores, std::span<const float> boxes,
                                   std::size_t classes, int width, int height, float threshold) {
    const std::size_t anchors = boxes.size() / 4;
    if (classes < 2 || boxes.size() % 4 || scores.size() != anchors * classes) {
        throw std::invalid_argument("Unexpected detector output shape");
    }
    std::vector<std::vector<Scored>> found(classes);
    for (std::size_t i = 0; i < anchors; ++i) {
        for (std::size_t label = 1; label < classes; ++label) {
            const float score = scores[i * classes + label];
            if (!(score > threshold)) continue;
            Corners box;
            for (std::size_t k = 0; k < 4; ++k) {
                box[k] = std::clamp(boxes[i * 4 + k], 0.0f, static_cast<float>(kSize));
            }
            found[label].push_back({score, static_cast<int>(label), box});
        }
    }
    const auto kept = suppress(found, kNmsIou, kTopK);
    const float sx = static_cast<float>(width) / kSize, sy = static_cast<float>(height) / kSize;
    std::vector<Candidate> result;
    result.reserve(kept.size());
    for (const auto& k : kept) {
        result.push_back({{round_even(k.box[0] * sx), round_even(k.box[1] * sy),
                           round_even(k.box[2] * sx), round_even(k.box[3] * sy)},
                          k.label,
                          k.score});
    }
    return result;
}

}  // namespace perceptloop::ssd
