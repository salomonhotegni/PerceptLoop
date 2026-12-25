// Exposes ssd.cpp, yolox.cpp and tiles.cpp to tests/test_cpp_detector.py. Raw values arrive on standard input.
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "perceptloop/ssd.hpp"
#include "perceptloop/tiles.hpp"
#include "perceptloop/yolox.hpp"

using namespace perceptloop;

template <typename T>
std::vector<T> read(std::size_t count) {
    std::vector<T> values(count);
    std::cin.read(reinterpret_cast<char*>(values.data()),
                  static_cast<std::streamsize>(count * sizeof(T)));
    if (!std::cin) std::exit(3);
    return values;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "preprocess" && argc == 5) {
        const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
        const auto stride = static_cast<std::size_t>(std::atoi(argv[4]));
        const auto pixels = read<std::uint8_t>(stride * static_cast<std::size_t>(height));
        std::vector<float> out(ssd::kInputValues);
        ssd::preprocess({pixels.data(), width, height, stride}, out);
        std::cout.write(reinterpret_cast<const char*>(out.data()),
                        static_cast<std::streamsize>(out.size() * sizeof(float)));
        return 0;
    }
    if (mode == "yolox-preprocess" && argc == 6) {
        const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
        const int to_width = std::atoi(argv[4]), to_height = std::atoi(argv[5]);
        const auto stride = static_cast<std::size_t>(width) * 3;
        const auto pixels = read<std::uint8_t>(stride * static_cast<std::size_t>(height));
        std::vector<float> out(3 * static_cast<std::size_t>(to_width * to_height));
        yolox::preprocess({pixels.data(), width, height, stride}, to_width, to_height, out);
        std::cout.write(reinterpret_cast<const char*>(out.data()),
                        static_cast<std::streamsize>(out.size() * sizeof(float)));
        return 0;
    }
    if (mode == "yolox-postprocess" && argc == 8) {
        const auto classes = static_cast<std::size_t>(std::atoi(argv[2]));
        const int width = std::atoi(argv[3]), height = std::atoi(argv[4]);
        const auto output = read<float>(yolox::anchors(width, height) * (5 + classes));
        std::cout.precision(9);
        for (const auto& c :
             yolox::postprocess(output, classes, width, height, std::atoi(argv[5]),
                                std::atoi(argv[6]), std::strtof(argv[7], nullptr))) {
            std::cout << c.box.left << ' ' << c.box.top << ' ' << c.box.right << ' ' << c.box.bottom
                      << ' ' << c.label << ' ' << c.score << '\n';
        }
        return 0;
    }
    if (mode == "postprocess" && argc == 7) {
        const auto anchors = static_cast<std::size_t>(std::atoi(argv[2]));
        const auto classes = static_cast<std::size_t>(std::atoi(argv[3]));
        const auto scores = read<float>(anchors * classes), boxes = read<float>(anchors * 4);
        std::cout.precision(9);
        for (const auto& c : ssd::postprocess(scores, boxes, classes, std::atoi(argv[4]),
                                              std::atoi(argv[5]), std::strtof(argv[6], nullptr))) {
            std::cout << c.box.left << ' ' << c.box.top << ' ' << c.box.right << ' ' << c.box.bottom
                      << ' ' << c.label << ' ' << c.score << '\n';
        }
        return 0;
    }
    if ((mode == "tiles" || mode == "merge") && argc == 5) {
        const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
        std::vector<Box> tiles;
        try {
            tiles = tile_boxes(width, height, parse_tiles(argv[4]));
        } catch (const std::invalid_argument& error) {
            std::cerr << error.what() << '\n';
            return 4;
        }
        if (mode == "tiles") {
            for (const auto& t : tiles) {
                std::cout << t.left << ' ' << t.top << ' ' << t.right << ' ' << t.bottom << '\n';
            }
            return 0;
        }
        std::vector<std::vector<Detection>> found(tiles.size());
        std::size_t tile = 0;
        for (Detection d; std::cin >> tile >> d.box.left >> d.box.top >> d.box.right >>
                          d.box.bottom >> d.confidence >> d.label;) {
            found.at(tile).push_back(d);
        }
        std::cout.precision(17);
        for (const auto& d : merge_tiles(found, tiles, width, height)) {
            std::cout << d.box.left << ' ' << d.box.top << ' ' << d.box.right << ' ' << d.box.bottom
                      << ' ' << d.confidence << ' ' << d.label << '\n';
        }
        return 0;
    }
    return 2;
}
