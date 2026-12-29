#pragma once
#include "substitution.hpp"
#include "kernels/correction.hpp"
#include "linalg/matrix_ops.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace radix::linalg::detail {
void refine_standard(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system, bool inverse);
}
namespace radix::linalg::detail::refinement {

struct Layout {
    std::size_t width;
    CorrectionFn kernel;
};
Layout layout(std::size_t cols);
double shifted_residuals(Layout path, const Correction& work);
bool residuals(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> x, Matrix<double>& r,
               Buffer<double>& norms, double* loss = nullptr);
double row_norm(MatrixView<double> a);
Matrix<double> gather(MatrixView<double> a, VectorView<std::size_t> active);

struct Bounds {
    double matrix{}, inverse{};
};

std::optional<Bounds> bounds(MatrixView<double> a, MatrixView<double> x, VectorView<double> norms,
                             bool inverse, VectorView<std::size_t> permutation = {});

struct Column {
    double correction{}, defect{}, rounding{};
    double gap = std::numeric_limits<double>::max();

    double add(double x, double w, double& error, double weight, double scale) noexcept;

    double radius(const Bounds& b, double norm, std::size_t n, double residual_error) const noexcept {
        if (!(norm > 0x1p-900 && norm < 0x1p900)) return std::numeric_limits<double>::infinity();
        // residual_error bounds the estimated b - Ax in infinity norm.
        // A length-n FMA update gives z = r - Aw
        // with absolute error <= gamma(n)(||r|| + ||A|| ||w||) plus
        // underflow. Thus ||b - A(x+w)|| is bounded by delta.
        const auto scale = norm + b.matrix * correction;
        const auto delta = defect + residual_error + scale * (n * 0x1p-51) + 0x1p-1000;
        return 2 * b.inverse * delta;
    }
};

std::vector<Column> check_correction(MatrixView<double> a, MatrixView<double> x, Matrix<double>& correction,
                                     Matrix<double>& residual, VectorView<double> weights = {},
                                     VectorView<double> scales = {});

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
    if (!active.empty() && active.size() < width && active.size() < cols && layout(active.size()).width > 1) {
        active.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) active[j] = j;
    }
    return active;
}

void refine_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, std::optional<Bounds> verified = {},
                    std::optional<Residual> initial = {}, VectorView<unsigned char> pending = {});
void finish_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, Bounds b, Matrix<double>&& change,
                    VectorView<unsigned char> pending, std::optional<Residual> measured = {});
double refine_entry(MatrixView<double> a, MatrixView<double> x, MatrixView<double> r, std::size_t i,
                    std::size_t j, double first, double second, double tail);
Matrix<double> certified_step(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> y,
                              const Substitution& system, double inverse_norm, bool inverse,
                              VectorView<double> previous);
bool certify_solve(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                   const Substitution& system);
bool certify_inverse(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system);

} // namespace radix::linalg::detail::refinement
