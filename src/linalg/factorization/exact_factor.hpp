#pragma once

#include <radix/arithmetic/big_int.hpp>
#include <radix/core/matrix.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace radix::linalg::detail {

// A bounded retry for small, numerically ambiguous systems. A column of
// the inverse is stored as integers with a shared denominator. No floating
// inverse is formed when solving with these factors.
struct ExactFactor {
    static constexpr std::size_t limit = 24;
    ExactFactor() = default;
    explicit ExactFactor(MatrixView<double> a);
    static std::shared_ptr<ExactFactor> attempt(MatrixView<double> a);
    template <Real T> Matrix<T> solve(MatrixView<double> rhs) const;

    double determinant{};
    std::pair<int, double> logarithm{0, -std::numeric_limits<double>::infinity()};

private:
    struct Block {
        std::vector<std::size_t> indices;
        std::unique_ptr<ExactFactor> factor;
    };
    std::vector<Block> blocks_;
    Buffer<int> scale_;
    arithmetic::BigInt denominator_;
    std::vector<arithmetic::BigInt> numerators_;
    int power_ = 0;
    void finish(int sign);
};

double exact_determinant(MatrixView<double> a);
double exact_tridiagonal_entry(MatrixView<double> a, std::optional<MatrixView<double>> rhs, std::size_t i,
                               std::size_t j);

template <Real T> Matrix<T> exact_cholesky(MatrixView<T> a);

} // namespace radix::linalg::detail
