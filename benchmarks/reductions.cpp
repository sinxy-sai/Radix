// Compare the public C++ reductions with both ordered and reorderable
// standard algorithms. Generate one pair of inputs per size and precision.
#include <radix/core/backend.hpp>
#include <radix/core/execution.hpp>
#include <radix/linalg/products.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using radix::VectorView;
using Size = std::size_t;
using Clock = std::chrono::steady_clock;
volatile double sink;

struct Settings {
    Size rounds{9}, ms{4};
    std::vector<Size> sizes{7, 32, 256, 1024, 4096, 8192, 65536, 65539, 1048576};
    bool positive{};
    Size bits{};
    std::vector<std::string_view> operations;
};

Size number(std::string_view value) {
    Size n{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || !n)
        throw std::invalid_argument("expected a positive integer");
    return n;
}

template <class T> using Fn = T (*)(VectorView<T>, VectorView<T>);

template <class T> double elapsed(Fn<T> fn, VectorView<T> x, VectorView<T> y, Size count) {
    // Reload the target on every call to prevent invariant-code motion.
    Fn<T> volatile invoke = fn;
    const auto start = Clock::now();
    for (Size j = 0; j < count; ++j) sink = invoke(x, y);
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

template <class T>
void measure(const Settings& opts, VectorView<T> x, VectorView<T> y, std::string_view op,
             std::array<Fn<T>, 3> functions) {
    if (!opts.operations.empty() &&
        std::find(opts.operations.begin(), opts.operations.end(), op) == opts.operations.end())
        return;
    std::array<Size, 3> counts{};
    std::array<std::vector<double>, 3> times;
    std::array<T, 3> results{};
    for (Size i = 0; i < 3; ++i) {
        results[i] = functions[i](x, y);
        if (!std::isfinite(results[i])) throw std::runtime_error("non-finite result");
        times[i].reserve(opts.rounds);
        Size loops = 1;
        double ns;
        while ((ns = elapsed(functions[i], x, y, loops)) < 100'000) loops *= 2;
        counts[i] = std::max<Size>(1, static_cast<Size>(opts.ms * 1e6 / ns * loops));
    }
    // Rotate which implementation runs first in each timed round.
    for (Size r = 0; r < opts.rounds; ++r) {
        for (Size j = 0; j < 3; ++j) {
            const Size i = (j + r) % 3;
            times[i].push_back(elapsed(functions[i], x, y, counts[i]) / counts[i]);
        }
    }
    std::cout << radix::backend::name() << ',' << radix::execution::thread_limit() << ','
              << (opts.positive ? "positive" : "mixed") << ',' << sizeof(T) * 8 << ',' << op << ','
              << x.size() << ',' << opts.rounds << ',' << opts.ms << std::setprecision(10);
    for (auto& group : times) {
        std::sort(group.begin(), group.end());
        std::cout << ',' << (group[opts.rounds / 2] + group[(opts.rounds - 1) / 2]) * .5;
    }
    std::cout << std::setprecision(std::numeric_limits<T>::max_digits10);
    for (T value : results) std::cout << ',' << value;
    std::cout << '\n';
}

template <class T> void run(const Settings& opts, Size n) {
    namespace la = radix::linalg;
    using View = VectorView<T>;
    std::mt19937_64 generator(0x2495u + n);
    const auto next = [&]() {
        constexpr int bits = std::numeric_limits<T>::digits;
        const T unit = std::ldexp(static_cast<T>(generator() >> (64 - bits)), -bits);
        return opts.positive ? unit : 2 * unit - 1;
    };
    std::vector<T> x(n), y(n);
    std::generate(x.begin(), x.end(), next);
    std::generate(y.begin(), y.end(), next);
    measure<T>(opts, x, y, "sum",
               {[](View a, View) { return la::sum<T>(a); },
                [](View a, View) { return std::accumulate(a.begin(), a.end(), T{}); },
                [](View a, View) { return std::reduce(a.begin(), a.end(), T{}); }});
    measure<T>(opts, x, y, "mean",
               {[](View a, View) { return la::mean<T>(a); },
                [](View a, View) { return std::accumulate(a.begin(), a.end(), T{}) / T(a.size()); },
                [](View a, View) { return std::reduce(a.begin(), a.end(), T{}) / T(a.size()); }});
    measure<T>(opts, x, y, "dot",
               {[](View a, View b) { return la::dot<T>(a, b); },
                [](View a, View b) { return std::inner_product(a.begin(), a.end(), b.begin(), T{}); },
                [](View a, View b) { return std::transform_reduce(a.begin(), a.end(), b.begin(), T{}); }});
    measure<T>(
        opts, x, y, "norm",
        {[](View a, View) { return la::norm<T>(a); },
         [](View a, View) { return std::sqrt(std::inner_product(a.begin(), a.end(), a.begin(), T{})); },
         [](View a, View) { return std::sqrt(std::transform_reduce(a.begin(), a.end(), a.begin(), T{})); }});
}
} // namespace

int main(int argc, char** argv) try {
    Settings opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--positive")
            opts.positive = true;
        else if (arg == "--ms" && i + 1 < argc)
            opts.ms = number(argv[++i]);
        else if (arg == "--rounds" && i + 1 < argc)
            opts.rounds = number(argv[++i]);
        else if (arg == "--bits" && i + 1 < argc) {
            opts.bits = number(argv[++i]);
            if (opts.bits != 32 && opts.bits != 64) throw std::invalid_argument("expected 32 or 64 bits");
        } else if (arg == "--ops" && i + 1 < argc) {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string_view name = argv[++i];
                if (name != "sum" && name != "mean" && name != "dot" && name != "norm")
                    throw std::invalid_argument("unknown reduction");
                opts.operations.push_back(name);
            }
            if (opts.operations.empty()) throw std::invalid_argument("empty operation list");
        } else if (arg == "--sizes" && i + 1 < argc) {
            opts.sizes.clear();
            while (i + 1 < argc && argv[i + 1][0] != '-') opts.sizes.push_back(number(argv[++i]));
            if (opts.sizes.empty()) throw std::invalid_argument("empty sizes");
        } else {
            std::cerr << "radix_reductions [--rounds N] [--ms N] [--positive] [--bits 32|64] [--ops sum mean "
                         "dot norm] [--sizes N ...]\n";
            return arg == "--help" ? 0 : 2;
        }
    }
    std::cout << "backend,threads,distribution,bits,op,n,rounds,ms,radix_ns,ordered_ns,reduce_ns,"
                 "radix_value,ordered_value,reduce_value\n";
    for (const auto n : opts.sizes) {
        if (opts.bits != 64) run<float>(opts, n);
        if (opts.bits != 32) run<double>(opts, n);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
