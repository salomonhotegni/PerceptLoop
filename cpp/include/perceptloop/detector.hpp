// SSDLite on ONNX Runtime, for the file written by scripts/export_onnx.py.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "perceptloop/ssd.hpp"
#include "perceptloop/tiles.hpp"

namespace perceptloop {

struct DetectorOptions {
    std::string device = "cpu";  // cpu or cuda. An unavailable device is an error
    float confidence = 0.4f;
    int threads = 0;  // CPU threads for the model. 0 lets ONNX Runtime choose
    std::vector<TileRow> tiles;  // also run on these tiles, in one batch with the full frame
};

struct StageTimes {
    double preprocess_ms = 0, inference_ms = 0, postprocess_ms = 0;  // sums over all tiles
};

class Detector {
public:
    explicit Detector(const std::filesystem::path& model, const DetectorOptions& options = {});
    ~Detector();
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;

    // Boxes are in pixels of the given image, best score first. Not thread-safe.
    std::vector<Detection> detect(const ImageView& image);

    // Times for the last detect() call. Inference includes copies to and from the device.
    const StageTimes& times() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace perceptloop
