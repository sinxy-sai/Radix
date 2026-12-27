#pragma once
#include "substitution.hpp"
#include "kernels/correction.hpp"
#include "linalg/matrix_ops.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <vector>

namespace radix::linalg::detail::refinement {

struct Layout {
    std::size_t width;
    CorrectionFn kernel;
};
Layout layout(std::size_t cols);
bool residuals(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> x, Matrix<double>& r,
               Buffer<double>& norms, double* loss = nullptr);
double row_norm(MatrixView<double> a);
Matrix<double> gather(MatrixView<double> a, VectorView<std::size_t> active);

struct Bounds {
    double matrix{}, inverse{};
};

struct Residual {
    Matrix<double> values;
    Buffer<double> norms, loss;

    Residual(std::size_t n, std::size_t cols)
        : values(MatrixAccess::output<double>(n, cols)), norms(cols), loss(cols) {}

    void select(VectorView<std::size_t> indices) {
        values = gather(values.view(), indices);
        for (std::size_t k = 0; k < indices.size(); ++k) {
            norms[k] = norms[indices[k]];
            loss[k] = loss[indices[k]];
        }
    }
};

// Use the shorter side at powers of two. A zero gap requests a
// separate check for very small or subnormal components.
inline double midpoint_gap(double y, double residual) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(y);
    const auto unit = std::bit_cast<double>(bits & 0x7ff0000000000000ULL);
    if (unit < 0x1p-900) return 0;
    const auto radius = unit * ((bits & 0x000fffffffffffffULL) ? 0x1p-53 : 0x1p-54);
    return radius - std::abs(residual);
}

template <class Pending> std::vector<std::size_t> active_columns(std::size_t cols, Pending pending) {
    // Keep pending columns on their original accumulation path. Pad
    // the vector prefix with finished columns and keep the scalar tail.
    const auto width = layout(cols).width;
    const auto prefix = cols / width * width;
    std::size_t count = 0;
    for (std::size_t j = 0; j < prefix; ++j) count += pending(j);
    auto padding = (width - count % width) % width;
    std::vector<std::size_t> active;
    for (std::size_t j = 0; j < cols; ++j) {
        if (pending(j))
            active.push_back(j);
        else if (j < prefix && padding) {
            active.push_back(j);
            --padding;
        }
    }
    if (!active.empty() && active.size() < 8 && active.size() < cols) {
        active.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) active[j] = j;
    }
    return active;
}

void refine_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, std::optional<Bounds> verified = {},
                    std::optional<Residual> initial = {});
bool certify_inverse(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system);

} // namespace radix::linalg::detail::refinement
