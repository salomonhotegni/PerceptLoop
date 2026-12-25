// Resizing shared by the detectors.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "perceptloop/image.hpp"

namespace perceptloop {

struct Sample {
    int low, high;
    float weight;  // of high
};

// Half-pixel centers, clamped to the edge.
inline std::vector<Sample> samples(int from, int to) {
    std::vector<Sample> result(static_cast<std::size_t>(to));
    const float scale = static_cast<float>(from) / static_cast<float>(to);
    for (int i = 0; i < to; ++i) {
        const float at = std::max(0.0f, (static_cast<float>(i) + 0.5f) * scale - 0.5f);
        const int low = std::min(static_cast<int>(at), from - 1);
        result[static_cast<std::size_t>(i)] = {low, std::min(low + 1, from - 1),
                                               at - static_cast<float>(low)};
    }
    return result;
}

// Bilinear without antialiasing. Calls store(channel, y, x, value) in BGR order.
template <typename Store>
void resize(const ImageView& image, int width, int height, const Store& store) {
    if (!image.data || image.width < 1 || image.height < 1 ||
        image.stride < static_cast<std::size_t>(image.width) * 3) {
        throw std::invalid_argument("Invalid image");
    }
    const auto columns = samples(image.width, width), rows = samples(image.height, height);
    const auto length = static_cast<std::size_t>(width);
    // Interpolate each source row once. Neighboring output rows often share one.
    std::array<std::vector<float>, 2> cache{std::vector<float>(3 * length),
                                            std::vector<float>(3 * length)};
    std::array<int, 2> cached{-1, -1};
    const auto load = [&](int row, std::size_t slot) {
        if (cached[slot] == row) return;
        cached[slot] = row;
        const auto* pixels = image.data + static_cast<std::size_t>(row) * image.stride;
        float* out = cache[slot].data();
        for (std::size_t x = 0; x < length; ++x) {
            const auto& c = columns[x];
            const auto *low = pixels + c.low * 3, *high = pixels + c.high * 3;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const float a = low[channel], b = high[channel];
                out[channel * length + x] = a + (b - a) * c.weight;
            }
        }
    };
    for (std::size_t y = 0; y < rows.size(); ++y) {
        const auto& r = rows[y];
        if (cached[1] == r.low) {
            std::swap(cache[0], cache[1]);
            std::swap(cached[0], cached[1]);
        }
        load(r.low, 0);
        load(r.high, 1);
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const float* top = cache[0].data() + channel * length;
            const float* bottom = cache[1].data() + channel * length;
            for (std::size_t x = 0; x < length; ++x) {
                store(channel, y, x, top[x] + (bottom[x] - top[x]) * r.weight);
            }
        }
    }
}

}  // namespace perceptloop
