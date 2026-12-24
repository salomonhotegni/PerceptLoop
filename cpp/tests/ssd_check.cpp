// Exposes ssd.cpp to tests/test_cpp_detector.py. Raw values arrive on standard input.
#include <cstdlib>
#include <iostream>
#include <string>

#include "perceptloop/ssd.hpp"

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
    return 2;
}
