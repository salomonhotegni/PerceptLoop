#pragma once

#include <cmath>
#include <cstdint>

namespace perceptloop {

// Python's round(): halves go to the even neighbour, whatever the FPU rounding mode.
inline std::int64_t round_even(double value) {
    const double low = std::floor(value);
    const double part = value - low;
    const bool up = part > 0.5 || (part == 0.5 && std::fmod(low, 2) != 0);
    return static_cast<std::int64_t>(low) + (up ? 1 : 0);
}

}  // namespace perceptloop
