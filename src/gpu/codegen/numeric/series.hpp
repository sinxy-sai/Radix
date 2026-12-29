#pragma once

#include "compensated.hpp"

namespace radix::gpu::source {

template <class T> inline void factorial_series(Kernel& out, const char* name, int start, int step) {
    constexpr bool wide = sizeof(T) == 8;
    const int end = step == 1 ? (wide ? 18 : 12) : (wide ? 22 : 14) + (start % 2);
    const int split = step == 1 ? 8 : 12 + (start % 2);
    reciprocal_series<T>(out, name, start, step, split, end, [&](int n) {
        // The factorials through 22! are exactly representable in double.
        double d = 1.;
        for (int k = 2; k <= n; ++k) d *= k;
        return step == 2 && (n & 2) ? -d : d;
    });
}

inline void emit_factorial_series(Kernel& out, bool wide, bool exponential, bool circle, bool exp_tail,
                                  bool cos_tail) {
    const auto series = wide ? factorial_series<double> : factorial_series<float>;
    if (exponential) series(out, "dd_exp", 0, 1);
    if (circle) {
        series(out, "dd_cos", 0, 2);
        series(out, "dd_sinc", 1, 2);
    }
    if (exp_tail) series(out, "dd_exp_tail", 2, 1);
    if (cos_tail) series(out, "dd_cos_tail", 4, 2);
}

} // namespace radix::gpu::source
