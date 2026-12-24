// Runs the tracker over a text stream. See docs/cpp_runtime.md for the format.
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "perceptloop/tracker.hpp"

using namespace perceptloop;

namespace {

TrackerOptions parse_options(int argc, char** argv) {
    TrackerOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        const auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument(name + " needs a value");
            return argv[i];
        };
        if (name == "--max-age") o.max_age = std::stod(value());
        else if (name == "--confirmed-miss-limit") o.confirmed_miss_limit = std::stoi(value());
        else if (name == "--flow") o.flow = true;
        else if (name == "--recover-overlap") o.recover_overlap = true;
        else if (name == "--hide-stale") o.hide_stale = true;
        else if (name == "--recover-last-observation") o.recover_last_observation = true;
        else if (name == "--reset-recovered-motion") o.reset_recovered_motion = true;
        else throw std::invalid_argument("Unknown option " + name);
    }
    return o;
}

void write(std::ostream& out, std::size_t frame, const std::vector<Track>& tracks) {
    for (const auto& t : tracks) {
        out << frame << ' ' << t.id << ' ' << t.box.left << ' ' << t.box.top << ' ' << t.box.right
            << ' ' << t.box.bottom << ' ' << t.last_confidence << ' ' << t.observed << ' '
            << t.confirmed << ' ' << t.misses << ' ' << t.age_since_seen << ' ' << t.sigma_px << ' '
            << t.label << '\n';
    }
}

void run(std::istream& in, std::ostream& out, Tracker tracker) {
    struct Frame {
        double t = 0;
        std::optional<std::vector<Detection>> detections;
        std::optional<Box> region;
        std::optional<Motion> motion;
    };
    std::optional<Frame> frame;
    std::size_t index = 0, line_number = 0;
    const auto flush = [&] {
        if (!frame) return;
        if (frame->motion) tracker.set_motion(*frame->motion);
        write(out, index++, tracker.update(frame->t, frame->detections, frame->region));
    };
    for (std::string line; std::getline(in, line);) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream fields(line);
        std::string kind;
        fields >> kind;
        const auto motion = [&]() -> Motion& {
            if (!frame->motion) frame->motion.emplace();
            return *frame->motion;
        };
        if (kind == "frame") {
            flush();
            std::string mode;
            frame.emplace();
            fields >> frame->t >> mode;
            if (mode == "detect") frame->detections.emplace();
            else if (mode != "predict") fields.setstate(std::ios::failbit);
        } else if (!frame) {
            fields.setstate(std::ios::failbit);
        } else if (kind == "det" && frame->detections) {
            Detection d;
            fields >> d.box.left >> d.box.top >> d.box.right >> d.box.bottom >> d.confidence;
            std::getline(fields >> std::ws, d.label);
            frame->detections->push_back(std::move(d));
        } else if (kind == "region") {
            Box b;
            fields >> b.left >> b.top >> b.right >> b.bottom;
            frame->region = b;
        } else if (kind == "motion") {
            motion();
        } else if (kind == "camera") {
            Shift s{};
            fields >> s[0] >> s[1];
            motion().camera = s;
        } else if (kind == "local") {
            std::int64_t id = 0;
            Shift s{};
            fields >> id >> s[0] >> s[1];
            motion().local[id] = s;
        } else {
            fields.setstate(std::ios::failbit);
        }
        if (fields.fail()) {
            throw std::invalid_argument("Invalid input on line " + std::to_string(line_number));
        }
    }
    flush();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::ios::sync_with_stdio(false);
        std::cout << std::setprecision(17);
        run(std::cin, std::cout, Tracker(parse_options(argc, argv)));
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "perceptloop-track: " << error.what() << '\n';
        return 2;
    }
}
