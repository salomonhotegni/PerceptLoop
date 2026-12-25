#include "perceptloop/ssd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "round.hpp"

namespace perceptloop::ssd {
namespace {

constexpr float kNmsIou = 0.55f;
constexpr std::size_t kTopK = 300;

struct Sample {
    int low, high;
    float weight;  // of high
};

// Half-pixel centers, clamped to the edge.
std::array<Sample, kSize> samples(int length) {
    std::array<Sample, kSize> result;
    const float scale = static_cast<float>(length) / kSize;
    for (int i = 0; i < kSize; ++i) {
        const float at = std::max(0.0f, (static_cast<float>(i) + 0.5f) * scale - 0.5f);
        const int low = std::min(static_cast<int>(at), length - 1);
        result[i] = {low, std::min(low + 1, length - 1), at - static_cast<float>(low)};
    }
    return result;
}

using Corners = std::array<float, 4>;

float area(const Corners& b) { return (b[2] - b[0]) * (b[3] - b[1]); }

bool overlaps(const Corners& a, const Corners& b) {
    const float w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float joint = w * h;
    return joint / (area(a) + area(b) - joint) > kNmsIou;
}

struct Scored {
    float score;
    int label;
    Corners box;
};

bool better(const Scored& a, const Scored& b) { return a.score > b.score; }

}  // namespace

void preprocess(const ImageView& image, std::span<float> out) {
    if (!image.data || image.width < 1 || image.height < 1 ||
        image.stride < static_cast<std::size_t>(image.width) * 3) {
        throw std::invalid_argument("Invalid image");
    }
    if (out.size() != kInputValues) throw std::invalid_argument("Wrong input buffer size");
    const auto columns = samples(image.width), rows = samples(image.height);
    constexpr std::size_t plane = std::size_t{kSize} * kSize;
    // Interpolate each source row once. Neighboring output rows often share one.
    std::array<std::vector<float>, 2> cache{std::vector<float>(3 * kSize),
                                            std::vector<float>(3 * kSize)};
    std::array<int, 2> cached{-1, -1};
    const auto load = [&](int row, int slot) {
        if (cached[slot] == row) return;
        cached[slot] = row;
        const auto* pixels = image.data + static_cast<std::size_t>(row) * image.stride;
        float* red = cache[slot].data();
        for (int x = 0; x < kSize; ++x) {
            const auto& c = columns[x];
            const auto *low = pixels + c.low * 3, *high = pixels + c.high * 3;
            for (int channel = 0; channel < 3; ++channel) {
                const float a = low[channel], b = high[channel];
                red[(2 - channel) * kSize + x] = a + (b - a) * c.weight;
            }
        }
    };
    for (int y = 0; y < kSize; ++y) {
        const auto& r = rows[y];
        if (cached[1] == r.low) {
            std::swap(cache[0], cache[1]);
            std::swap(cached[0], cached[1]);
        }
        load(r.low, 0);
        load(r.high, 1);
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const float* top = cache[0].data() + channel * kSize;
            const float* bottom = cache[1].data() + channel * kSize;
            float* target = out.data() + channel * plane + static_cast<std::size_t>(y) * kSize;
            for (int x = 0; x < kSize; ++x) {
                const float value = top[x] + (bottom[x] - top[x]) * r.weight;
                target[x] = value / 127.5f - 1.0f;
            }
        }
    }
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
    std::vector<Scored> kept;
    for (auto& group : found) {
        std::stable_sort(group.begin(), group.end(), better);
        if (group.size() > kTopK) group.resize(kTopK);
        const std::size_t start = kept.size();
        for (const auto& candidate : group) {
            const bool duplicate =
                std::any_of(kept.begin() + static_cast<std::ptrdiff_t>(start), kept.end(),
                            [&](const Scored& k) { return overlaps(k.box, candidate.box); });
            if (!duplicate) kept.push_back(candidate);
        }
    }
    std::stable_sort(kept.begin(), kept.end(), better);
    if (kept.size() > kTopK) kept.resize(kTopK);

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
