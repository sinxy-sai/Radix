#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace radix {

using VectorView = std::span<const double>;
using Complex = std::complex<double>;

// Round to nearest for binary64. Negative arguments yield NaN, -0 is preserved.
[[nodiscard]] double sqrt(double x) noexcept;
[[nodiscard]] double sum(VectorView x) noexcept;
[[nodiscard]] double dot(VectorView a, VectorView b);
[[nodiscard]] double norm(VectorView x) noexcept;

// Non-owning, contiguous, row-major view. The backing storage must outlive the view.
class MatrixView {
public:
    MatrixView(VectorView values, std::size_t rows, std::size_t cols);
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] double operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

private:
    VectorView values_;
    std::size_t rows_, cols_;
};

class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols);
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] MatrixView view() const & { return {values_, rows_, cols_}; }
    MatrixView view() const && = delete;
    [[nodiscard]] double* data() noexcept { return values_.data(); }
    [[nodiscard]] const double* data() const noexcept { return values_.data(); }
    double& operator()(std::size_t row, std::size_t col) noexcept {
        return values_[row * cols_ + col];
    }
    double operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

private:
    std::vector<double> values_;
    std::size_t rows_, cols_;
};

[[nodiscard]] Matrix matmul(MatrixView a, MatrixView b);
// Odd kernel, no flipping, edge replication. Output shape matches the input.
[[nodiscard]] Matrix correlate2d(MatrixView image, MatrixView kernel);

// Non-empty power-of-two lengths. Forward uses a negative sign, inverse scales by 1/N.
[[nodiscard]] std::vector<Complex> fft(std::span<const Complex> x);
[[nodiscard]] std::vector<Complex> ifft(std::span<const Complex> x);

}  // namespace radix
