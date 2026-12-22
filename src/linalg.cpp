#include <radix/math.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace radix {
namespace {

// Neumaier summation recovers low bits lost when two magnitudes differ.
struct Accumulator {
    double total = 0.0;
    double correction = 0.0;

    void add(double x) noexcept {
        const double next = total + x;
        if (std::isfinite(next)) {
            correction += std::abs(total) >= std::abs(x)
                ? (total - next) + x
                : (x - next) + total;
        }
        total = next;
    }

    double value() const noexcept { return total + correction; }
};

std::size_t element_count(std::size_t rows, std::size_t cols) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols)
        throw std::length_error("matrix size overflow");
    return rows * cols;
}

std::size_t edge_index(std::size_t center, std::size_t offset,
                       std::size_t radius, std::size_t extent) {
    if (offset < radius) return center - std::min(center, radius - offset);
    return center + std::min(extent - 1 - center, offset - radius);
}

}  // namespace

double sum(VectorView x) noexcept {
    Accumulator result;
    for (double v : x) result.add(v);
    return result.value();
}

double dot(VectorView a, VectorView b) {
    if (a.size() != b.size())
        throw std::invalid_argument("dot requires vectors of equal length");
    Accumulator result;
    for (std::size_t i = 0; i < a.size(); ++i) result.add(a[i] * b[i]);
    return result.value();
}

double norm(VectorView x) noexcept {
    // Scale before squaring to avoid artificial overflow and underflow.
    double scale = 0.0;
    bool has_nan = false;
    for (double v : x) {
        if (std::isinf(v)) return std::numeric_limits<double>::infinity();
        if (std::isnan(v)) has_nan = true;
        scale = std::max(scale, std::abs(v));
    }
    if (has_nan) return std::numeric_limits<double>::quiet_NaN();
    if (scale == 0.0) return 0.0;
    Accumulator squares;
    for (double v : x) {
        const double scaled = v / scale;
        squares.add(scaled * scaled);
    }
    return scale * radix::sqrt(squares.value());
}

MatrixView::MatrixView(VectorView values, std::size_t rows, std::size_t cols)
    : values_(values), rows_(rows), cols_(cols) {
    if (values.size() != element_count(rows, cols))
        throw std::invalid_argument("matrix shape does not match storage size");
}

Matrix::Matrix(std::size_t rows, std::size_t cols)
    : values_(element_count(rows, cols), 0.0), rows_(rows), cols_(cols) {}

Matrix matmul(MatrixView a, MatrixView b) {
    if (a.cols() != b.rows())
        throw std::invalid_argument("matmul requires a.cols == b.rows");
    Matrix result(a.rows(), b.cols());
    if (a.rows() == 0 || b.cols() == 0 || a.cols() == 0) return result;
    // The innermost loop walks contiguous rows of B and the result.
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j)
                result(i, j) += aik * b(k, j);
        }
    }
    return result;
}

Matrix correlate2d(MatrixView image, MatrixView kernel) {
    if (kernel.rows() % 2 == 0 || kernel.cols() % 2 == 0)
        throw std::invalid_argument("kernel dimensions must be positive and odd");
    Matrix result(image.rows(), image.cols());
    if (image.rows() == 0 || image.cols() == 0) return result;
    for (std::size_t i = 0; i < image.rows(); ++i) {
        for (std::size_t j = 0; j < image.cols(); ++j) {
            Accumulator pixel;
            for (std::size_t y = 0; y < kernel.rows(); ++y) {
                const auto row = edge_index(i, y, kernel.rows() / 2, image.rows());
                for (std::size_t x = 0; x < kernel.cols(); ++x) {
                    const auto col = edge_index(j, x, kernel.cols() / 2, image.cols());
                    pixel.add(image(row, col) * kernel(y, x));
                }
            }
            result(i, j) = pixel.value();
        }
    }
    return result;
}

}  // namespace radix
