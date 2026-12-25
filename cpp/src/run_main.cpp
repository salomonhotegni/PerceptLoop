// Detects and tracks objects in a video file or a folder of images.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>

#include "perceptloop/detector.hpp"
#include "text.hpp"

using namespace perceptloop;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    fs::path model, source, detections, tracks;
    DetectorOptions detector;
    double fps = 0;
    float keep_confidence = 0;  // 0: off
    std::size_t interval = 1, limit = 0, warmup = 3;
};

constexpr const char* kUsage =
    "perceptloop-run --model FILE --source VIDEO_OR_FOLDER [--device cpu|cuda|tensorrt]\n"
    "  [--confidence 0.4] [--keep-confidence 0.1] [--interval 1] [--fps 30] [--limit 0] [--warmup 3] [--threads 0]\n"
    "  [--precision fp32|fp16] [--engine-cache FOLDER] [--input 640x640]\n"
    "  [--tiles 4,7@0.3-0.9] [--detections NEW_FILE] [--tracks NEW_FILE]\n";

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        if (name == "--help") {
            std::cout << kUsage;
            std::exit(0);
        }
        if (++i >= argc) throw std::invalid_argument(name + " needs a value");
        const std::string value = argv[i];
        const auto count = [&](unsigned long low) -> std::size_t {
            const long long n = std::stoll(value);
            if (n < static_cast<long long>(low)) throw std::invalid_argument("Invalid " + name);
            return static_cast<std::size_t>(n);
        };
        if (name == "--model") o.model = value;
        else if (name == "--source") o.source = value;
        else if (name == "--device") o.detector.device = value;
        else if (name == "--confidence") o.detector.confidence = std::stof(value);
        else if (name == "--keep-confidence") {
            o.keep_confidence = std::stof(value);
            if (!(o.keep_confidence > 0)) throw std::invalid_argument("Invalid " + name);
        } else if (name == "--threads") o.detector.threads = static_cast<int>(count(0));
        else if (name == "--engine-cache") o.detector.engine_cache = value;
        else if (name == "--precision") {
            if (value != "fp32" && value != "fp16") throw std::invalid_argument("Invalid " + name);
            o.detector.fp16 = value == "fp16";
        } else if (name == "--input") {
            std::size_t used = 0, more = 0;
            const int width = std::stoi(value, &used);
            const int height = value[used] == 'x' ? std::stoi(value.substr(used + 1), &more) : 0;
            if (width < 1 || height < 1 || used + 1 + more != value.size()) {
                throw std::invalid_argument("Use --input WIDTHxHEIGHT, for example 1248x384");
            }
            o.detector.input_width = width;
            o.detector.input_height = height;
        } else if (name == "--tiles") o.detector.tiles = parse_tiles(value);
        else if (name == "--fps") o.fps = std::stod(value);
        else if (name == "--interval") o.interval = count(1);
        else if (name == "--limit") o.limit = count(0);
        else if (name == "--warmup") o.warmup = count(0);
        else if (name == "--detections") o.detections = value;
        else if (name == "--tracks") o.tracks = value;
        else throw std::invalid_argument("Unknown option " + name);
    }
    if (o.model.empty() || o.source.empty()) throw std::invalid_argument("Missing --model or --source");
    if (!fs::exists(o.source)) throw std::invalid_argument("No such source " + o.source.string());
    if (!(o.keep_confidence < o.detector.confidence)) {
        throw std::invalid_argument("--keep-confidence must be below --confidence");
    }
    if (!(o.detector.confidence > 0 && o.detector.confidence < 1)) {
        throw std::invalid_argument("Confidence must be between 0 and 1");
    }
    if (!(o.fps >= 0) || !std::isfinite(o.fps)) throw std::invalid_argument("Invalid --fps");
    return o;
}

class Source {
public:
    Source(const fs::path& path, double fps) : fps_(fps) {
        if (fs::is_directory(path)) {
            for (const auto& entry : fs::directory_iterator(path)) {
                const auto suffix = entry.path().extension();
                if (suffix == ".jpg" || suffix == ".png") files_.push_back(entry.path());
            }
            std::sort(files_.begin(), files_.end());
            if (files_.empty()) throw std::runtime_error("No .jpg or .png files in " + path.string());
        } else {
            if (!video_.open(path.string())) throw std::runtime_error("Cannot open " + path.string());
            // Phone videos are often stored sideways with a rotation mark.
            video_.set(cv::CAP_PROP_ORIENTATION_AUTO, 1);
            if (fps_ == 0) fps_ = video_.get(cv::CAP_PROP_FPS);
        }
        if (!(fps_ > 0) || !std::isfinite(fps_)) fps_ = 30;
    }

    bool read(cv::Mat& image) {
        if (files_.empty()) return video_.read(image);
        if (next_ >= files_.size()) return false;
        image = cv::imread(files_[next_].string(), cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot read " + files_[next_].string());
        ++next_;
        return true;
    }

    double fps() const { return fps_; }

private:
    double fps_;
    std::vector<fs::path> files_;
    std::size_t next_ = 0;
    cv::VideoCapture video_;
};

std::ofstream create(const fs::path& path) {
    std::ofstream file;
    if (path.empty()) return file;
    if (fs::exists(path)) throw std::invalid_argument(path.string() + " already exists");
    file.open(path);
    if (!file) throw std::runtime_error("Cannot write " + path.string());
    file << std::setprecision(17);
    return file;
}

// Linear interpolation between order statistics, like numpy.percentile.
double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const double at = q * static_cast<double>(values.size() - 1);
    const auto low = static_cast<std::size_t>(at);
    const auto high = std::min(low + 1, values.size() - 1);
    return values[low] + (values[high] - values[low]) * (at - static_cast<double>(low));
}

double mean(const std::vector<double>& values) {
    double sum = 0;
    for (const double v : values) sum += v;
    return values.empty() ? 0 : sum / static_cast<double>(values.size());
}

ImageView view(const cv::Mat& image) {
    if (image.type() != CV_8UC3) throw std::runtime_error("Expected 8-bit BGR frames");
    return {image.data, image.cols, image.rows, image.step[0]};
}

void run(const Options& o) {
    auto detection_file = create(o.detections), track_file = create(o.tracks);
    Source source(o.source, o.fps);
    DetectorOptions options = o.detector;
    TrackerOptions tracking_options;
    if (o.keep_confidence > 0) {
        options.confidence = o.keep_confidence;
        tracking_options.start_confidence = o.detector.confidence;
    }
    Detector detector(o.model, options);
    Tracker tracker(tracking_options);
    std::vector<double> total, before, inference, after, tracking;
    std::size_t frames = 0, found = 0;
    double decode_ms = 0;
    cv::Mat image;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    Clock::time_point begin;
    for (;; ++frames) {
        if (o.limit && frames >= o.limit) break;
        auto start = Clock::now();
        if (!source.read(image)) break;
        const double decoded = elapsed(start);
        if (frames == 0) {
            for (std::size_t i = 0; i < o.warmup; ++i) detector.detect(view(image));
            begin = Clock::now();
        } else {
            decode_ms += decoded;
        }
        const double t = static_cast<double>(frames) / source.fps();
        std::optional<std::vector<Detection>> detections;
        if (frames % o.interval == 0) {
            start = Clock::now();
            detections = detector.detect(view(image));
            total.push_back(elapsed(start));
            const auto& stage = detector.times();
            before.push_back(stage.preprocess_ms);
            inference.push_back(stage.inference_ms);
            after.push_back(stage.postprocess_ms);
            found += detections->size();
        }
        start = Clock::now();
        const auto tracks = tracker.update(t, detections);
        tracking.push_back(elapsed(start));
        if (detection_file.is_open()) write_detections(detection_file, t, detections);
        if (track_file.is_open()) write_tracks(track_file, frames, tracks);
    }
    if (!frames) throw std::runtime_error("No frames in " + o.source.string());
    const double seconds = elapsed(begin) / 1000;
    for (auto* file : {&detection_file, &track_file}) {
        if (file->is_open() && !file->flush()) throw std::runtime_error("Cannot write the results");
    }
    std::cout << "{\n  \"device\": \"" << o.detector.device << "\",\n  \"frames\": " << frames
              << ",\n  \"detector_calls\": " << total.size() << ",\n  \"detections\": " << found
              << ",\n  \"seconds\": " << seconds
              << ",\n  \"processed_fps\": " << static_cast<double>(frames) / seconds
              << ",\n  \"detector_ms\": {\"mean\": " << mean(total)
              << ", \"p50\": " << percentile(total, 0.5) << ", \"p95\": " << percentile(total, 0.95)
              << ", \"p99\": " << percentile(total, 0.99)
              << "},\n  \"stage_mean_ms\": {\"preprocess\": " << mean(before)
              << ", \"inference\": " << mean(inference) << ", \"postprocess\": " << mean(after)
              << ", \"tracking\": " << mean(tracking)
              << ", \"decode\": " << decode_ms / static_cast<double>(std::max<std::size_t>(1, frames - 1))
              << "}\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "perceptloop-run: " << error.what() << '\n';
        return 2;
    }
}
