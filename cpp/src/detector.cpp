#include "perceptloop/detector.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

#include "perceptloop/ssd.hpp"
#include "perceptloop/yolox.hpp"

namespace perceptloop {
namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Ort::SessionOptions session_options(const DetectorOptions& options) {
    Ort::SessionOptions result;
    result.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (options.threads < 0) throw std::invalid_argument("Threads must not be negative");
    if (options.threads) result.SetIntraOpNumThreads(options.threads);
    if (options.device == "cuda") {
        // Fail at load time instead of quietly running part of the model on the CPU.
        result.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        const OrtApi& api = Ort::GetApi();
        OrtCUDAProviderOptionsV2* raw = nullptr;
        Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
        const std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)>
            cuda(raw, api.ReleaseCUDAProviderOptions);
        result.AppendExecutionProvider_CUDA_V2(*cuda);
    } else if (options.device != "cpu") {
        throw std::invalid_argument("Unknown device " + options.device);
    }
    return result;
}

std::string metadata(const Ort::Session& session, const char* key) {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto text = session.GetModelMetadata().LookupCustomMetadataMapAllocated(key, allocator);
    return text ? text.get() : "";
}

std::vector<std::string> read_labels(const Ort::Session& session) {
    const auto text = metadata(session, "labels");
    if (text.empty()) throw std::runtime_error("The model has no labels. Export it again");
    std::vector<std::string> labels(1);
    for (const char c : text) {
        if (c == '\n') labels.emplace_back();
        else labels.back() += c;
    }
    return labels;
}

}  // namespace

struct Detector::Impl {
    Impl(const std::filesystem::path& model, const DetectorOptions& options)
        : confidence(options.confidence),
          environment(ORT_LOGGING_LEVEL_WARNING, "perceptloop"),
          session(environment, model.c_str(), session_options(options)),
          labels(read_labels(session)),
          yolox(metadata(session, "model") == "yolox"),
          tiles(options.tiles) {
        const bool square = !yolox && !options.input_width && !options.input_height;
        if (!yolox && !square) throw std::invalid_argument("SSDLite has a fixed input size");
        if (yolox) {
            width = options.input_width ? options.input_width : 640;
            height = options.input_height ? options.input_height : 640;
            yolox::anchors(width, height);  // checks the size
        }
        if (session.GetInputCount() != 1 || session.GetOutputCount() != (yolox ? 1u : 2u)) {
            throw std::runtime_error("Unexpected model inputs or outputs");
        }
        auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        const bool any_batch = !shape.empty() && shape[0] == -1;
        if (any_batch) shape[0] = 1;
        if (shape != (yolox ? std::vector<std::int64_t>{1, 3, -1, -1}
                            : std::vector<std::int64_t>{1, 3, height, width})) {
            throw std::runtime_error("Unexpected model input shape");
        }
        if (!tiles.empty() && !any_batch) {
            throw std::runtime_error("The model takes one image at a time. Export it again");
        }
        input_name = session.GetInputNameAllocated(0, allocator).get();
        for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
            output_names.push_back(session.GetOutputNameAllocated(i, allocator).get());
        }
    }

    void preprocess(const ImageView& image, std::span<float> out) const {
        if (yolox) yolox::preprocess(image, width, height, out);
        else ssd::preprocess(image, out);
    }

    std::vector<Candidate> postprocess(const std::vector<std::span<const float>>& outputs,
                                       int image_width, int image_height) const {
        if (yolox) {
            return yolox::postprocess(outputs[0], labels.size(), width, height, image_width,
                                      image_height, confidence);
        }
        return ssd::postprocess(outputs[0], outputs[1], labels.size(), image_width, image_height,
                                confidence);
    }

    float confidence;
    Ort::Env environment;
    Ort::Session session;
    std::vector<std::string> labels;
    bool yolox;
    int width = ssd::kSize, height = ssd::kSize;
    std::vector<TileRow> tiles;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name;
    std::vector<std::string> output_names;
    std::vector<float> input;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    StageTimes times;
};

Detector::Detector(const std::filesystem::path& model, const DetectorOptions& options)
    : impl_(std::make_unique<Impl>(model, options)) {}
Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

const StageTimes& Detector::times() const { return impl_->times; }

std::vector<Detection> Detector::detect(const ImageView& image) {
    auto& m = *impl_;
    auto start = Clock::now();
    const auto tiles = tile_boxes(image.width, image.height, m.tiles);
    const std::size_t values = std::size_t{3} * static_cast<std::size_t>(m.width * m.height);
    m.input.resize(tiles.size() * values);
    const auto part = [&](const Box& t) {
        const std::size_t offset = static_cast<std::size_t>(t.top) * image.stride +
                                   static_cast<std::size_t>(t.left) * 3;
        return ImageView{image.data ? image.data + offset : nullptr,
                         static_cast<int>(t.right - t.left), static_cast<int>(t.bottom - t.top),
                         image.stride};
    };
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        m.preprocess(part(tiles[i]), std::span(m.input).subspan(i * values, values));
    }
    m.times.preprocess_ms = since(start);

    start = Clock::now();
    const std::array<std::int64_t, 4> shape{static_cast<std::int64_t>(tiles.size()), 3, m.height,
                                            m.width};
    const auto tensor = Ort::Value::CreateTensor<float>(m.memory, m.input.data(), m.input.size(),
                                                        shape.data(), shape.size());
    const char* input = m.input_name.c_str();
    std::vector<const char*> outputs;
    for (const auto& name : m.output_names) outputs.push_back(name.c_str());
    const auto result = m.session.Run(Ort::RunOptions{nullptr}, &input, &tensor, 1, outputs.data(),
                                      outputs.size());
    m.times.inference_ms = since(start);

    start = Clock::now();
    std::vector<std::vector<Detection>> found(tiles.size());
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        std::vector<std::span<const float>> parts;
        for (const auto& v : result) {
            const std::size_t size = v.GetTensorTypeAndShapeInfo().GetElementCount() / tiles.size();
            parts.emplace_back(v.GetTensorData<float>() + i * size, size);
        }
        const auto view = part(tiles[i]);
        for (const auto& c : m.postprocess(parts, view.width, view.height)) {
            found[i].push_back({c.box, m.labels[static_cast<std::size_t>(c.label)], c.score});
        }
    }
    auto detections = m.tiles.empty()
                          ? std::move(found.front())
                          : merge_tiles(found, tiles, image.width, image.height);
    m.times.postprocess_ms = since(start);
    return detections;
}

}  // namespace perceptloop
