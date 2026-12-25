#include "perceptloop/tiles.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace perceptloop {
namespace {

constexpr double kStep = 0.75;     // distance between neighbors, in tile widths
constexpr double kEdge = 0.02;     // a box this close to a tile edge counts as cut off
constexpr double kSameIou = 0.55;  // as in the detector's own suppression
constexpr double kInside = 0.6;

double number(const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) throw std::invalid_argument("Not a number");
    return value;
}

TileRow parse_row(const std::string& text) {
    TileRow row;
    const auto at = text.find('@');
    const double columns = number(text.substr(0, at));
    if (!(columns >= 1 && columns <= 64) || columns != std::floor(columns)) {
        throw std::invalid_argument("Columns must be 1 to 64");
    }
    row.columns = static_cast<int>(columns);
    if (at != std::string::npos) {
        const auto dash = text.find('-', at);
        if (dash == std::string::npos) throw std::invalid_argument("No band");
        row.top = number(text.substr(at + 1, dash - at - 1));
        row.bottom = number(text.substr(dash + 1));
    }
    if (!(row.top >= 0 && row.top < row.bottom && row.bottom <= 1)) {
        throw std::invalid_argument("Band outside the frame");
    }
    return row;
}

bool cut_off(const Box& box, const Box& tile, int width, int height) {
    const double x = kEdge * (tile.right - tile.left), y = kEdge * (tile.bottom - tile.top);
    return (tile.left > 0 && box.left <= x) || (tile.top > 0 && box.top <= y) ||
           (tile.right < width && box.right >= tile.right - tile.left - x) ||
           (tile.bottom < height && box.bottom >= tile.bottom - tile.top - y);
}

double area(const Box& b) {
    return static_cast<double>(b.right - b.left) * static_cast<double>(b.bottom - b.top);
}

bool duplicate(const Box& a, const Box& b) {
    const double w = std::min(a.right, b.right) - std::max(a.left, b.left);
    const double h = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    if (w <= 0 || h <= 0) return false;
    const double shared = w * h;
    return shared > kSameIou * (area(a) + area(b) - shared) ||
           shared > kInside * std::min(area(a), area(b));
}

}  // namespace

std::vector<TileRow> parse_tiles(std::string_view text) {
    std::vector<TileRow> rows;
    try {
        for (std::size_t start = 0; start <= text.size();) {
            const auto end = std::min(text.find(',', start), text.size());
            rows.push_back(parse_row(std::string(text.substr(start, end - start))));
            start = end + 1;
        }
    } catch (const std::logic_error&) {
        throw std::invalid_argument("Invalid tiles \"" + std::string(text) +
                                    "\". Use rows such as 4,7@0.3-0.9");
    }
    return rows;
}

std::vector<Box> tile_boxes(int width, int height, const std::vector<TileRow>& rows) {
    std::vector<Box> result{{0, 0, width, height}};
    for (const auto& row : rows) {
        const double size = width / (1 + (row.columns - 1) * kStep);
        const int top = static_cast<int>(std::lround(row.top * height));
        const int bottom = static_cast<int>(std::lround(row.bottom * height));
        for (int i = 0; i < row.columns; ++i) {
            const int left = static_cast<int>(std::lround(i * size * kStep));
            const int right = static_cast<int>(std::lround(i * size * kStep + size));
            const Box box{left, top, std::min(right, width), bottom};
            if (box.right <= box.left || box.bottom <= box.top) {
                throw std::invalid_argument("The frame is too small for these tiles");
            }
            result.push_back(box);
        }
    }
    return result;
}

std::vector<Detection> merge_tiles(const std::vector<std::vector<Detection>>& found,
                                   const std::vector<Box>& tiles, int width, int height) {
    if (found.size() != tiles.size()) throw std::invalid_argument("One result per tile expected");
    std::vector<Detection> all;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const auto& tile = tiles[i];
        for (auto d : found[i]) {
            if (cut_off(d.box, tile, width, height)) continue;
            d.box = {d.box.left + tile.left, d.box.top + tile.top, d.box.right + tile.left,
                     d.box.bottom + tile.top};
            all.push_back(std::move(d));
        }
    }
    std::stable_sort(all.begin(), all.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });
    std::vector<Detection> kept;
    std::map<std::string, std::vector<Box>> by_label;
    for (auto& d : all) {
        auto& boxes = by_label[d.label];
        if (std::any_of(boxes.begin(), boxes.end(),
                        [&](const Box& b) { return duplicate(b, d.box); })) {
            continue;
        }
        boxes.push_back(d.box);
        kept.push_back(std::move(d));
    }
    return kept;
}

}  // namespace perceptloop
