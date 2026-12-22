#include <radix/math.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace radix {

double sqrt(double x) noexcept {
    static_assert(std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    if (x < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0 || !std::isfinite(x)) return x;

    // x = m * 2^e, 1 <= m < 4, e even. frexp also handles subnormal inputs.
    int e;
    double m = std::frexp(x, &e) * 2.0;
    --e;
    if (e % 2 != 0) {
        m *= 2.0;
        --e;
    }

    // Compute floor(sqrt(m * 2^104)). Read two input bits per output
    // bit from the left, shifting in zeros after the significand runs out.
    auto pairs = static_cast<std::uint64_t>(std::ldexp(m, 62));
    std::uint64_t root = 0, remainder = 0;
    for (int i = 0; i < 53; ++i) {
        remainder = (remainder << 2) | (pairs >> 62);
        pairs <<= 2;
        // (2r + 1)^2 - (2r)^2 = 4r + 1.
        const auto trial = 4 * root + 1;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            ++root;
        }
    }

    // The midpoint squared is root^2 + root + 1/4. Integer remainder
    // makes a tie impossible. Reattach the exponent only after rounding.
    if (remainder > root) ++root;
    return std::ldexp(static_cast<double>(root), e / 2 - 52);
}

}  // namespace radix
