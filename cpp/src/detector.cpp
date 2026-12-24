#include "perceptloop/detector.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <chrono>
#include <stdexcept>
#include <unordered_map>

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

std::vector<std::string> read_labels(const Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto text =
        session.GetModelMetadata().LookupCustomMetadataMapAllocated("labels", allocator);
    if (!text) throw std::runtime_error("The model has no labels. Export it again");
    std::vector<std::string> labels(1);
    for (const char* c = text.get(); *c; ++c) {
        if (*c == '\n') labels.emplace_back();
        else labels.back() += *c;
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
          input(ssd::kInputValues) {
        const std::vector<std::int64_t> expected(shape.begin(), shape.end());
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 2 ||
            session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() != expected) {
            throw std::runtime_error("Unexpected model inputs or outputs");
        }
    }

    static constexpr std::array<std::int64_t, 4> shape{1, 3, ssd::kSize, ssd::kSize};
    float confidence;
    Ort::Env environment;
    Ort::Session session;
    std::vector<std::string> labels;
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
    ssd::preprocess(image, m.input);
    m.times.preprocess_ms = since(start);

    start = Clock::now();
    const auto tensor = Ort::Value::CreateTensor<float>(m.memory, m.input.data(), m.input.size(),
                                                        m.shape.data(), m.shape.size());
    constexpr std::array<const char*, 1> inputs{"image"};
    constexpr std::array<const char*, 2> outputs{"scores", "boxes"};
    const auto result = m.session.Run(Ort::RunOptions{nullptr}, inputs.data(), &tensor, 1,
                                      outputs.data(), outputs.size());
    m.times.inference_ms = since(start);

    start = Clock::now();
    const auto values = [](const Ort::Value& v) {
        return std::span<const float>(v.GetTensorData<float>(),
                                      v.GetTensorTypeAndShapeInfo().GetElementCount());
    };
    std::vector<Detection> detections;
    for (const auto& c : ssd::postprocess(values(result[0]), values(result[1]), m.labels.size(),
                                          image.width, image.height, m.confidence)) {
        detections.push_back({c.box, m.labels[static_cast<std::size_t>(c.label)], c.score});
    }
    m.times.postprocess_ms = since(start);
    return detections;
}

}  // namespace perceptloop
