// Overlapping tiles, so that small objects in wide frames reach the network larger.
#pragma once

#include <string_view>
#include <vector>

#include "perceptloop/tracker.hpp"

namespace perceptloop {

// One row of equally wide tiles over a horizontal band of the frame. Neighbors overlap by a
// quarter of their width. The band limits are fractions of the frame height.
struct TileRow {
    int columns = 1;
    double top = 0, bottom = 1;
};

// Reads rows such as "4,7@0.3-0.9": four full-height tiles, then seven over 30% to 90%.
std::vector<TileRow> parse_tiles(std::string_view text);

// The full frame first, then the tiles of every row from left to right.
std::vector<Box> tile_boxes(int width, int height, const std::vector<TileRow>& rows);

// Combines detections from each tile, in tile coordinates, into frame coordinates, best score
// first. Drops boxes cut off by a tile edge inside the frame, then drops a box when a better
// one of the same class overlaps it by IoU above 0.55 or shares over 60% of the smaller one.
std::vector<Detection> merge_tiles(const std::vector<std::vector<Detection>>& found,
                                   const std::vector<Box>& tiles, int width, int height);

}  // namespace perceptloop
