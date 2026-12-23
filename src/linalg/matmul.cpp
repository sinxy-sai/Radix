#include <radix/linalg.hpp>
#include "backend/scalar/reduction.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace radix::linalg {

template<Real T>
Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b) {
    if (a.cols() != b.rows()) throw std::invalid_argument("matmul requires a.cols == b.rows");
    Matrix<T> result(a.rows(), b.cols());
    if (!a.rows() || !b.cols() || !a.cols()) return result;

    // Keep a bounded strip of compensated sums hot while walking B by rows.
    // Each output has the same accumulation order as the corresponding dot.
    constexpr std::size_t block = 32;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t start = 0; start < b.cols(); start += block) {
            const auto width = std::min(block, b.cols() - start);
            std::array<backend::scalar::Accumulator<T>, block> sums{};
            for (std::size_t k = 0; k < a.cols(); ++k) {
                const T aik = a(i, k);
                for (std::size_t j = 0; j < width; ++j)
                    sums[j].add_product(aik, b(k, start + j));
            }
            for (std::size_t j = 0; j < width; ++j)
                result(i, start + j) = sums[j].value();
        }
    }
    return result;
}

template Matrix<float> matmul(MatrixView<float>, MatrixView<float>);
template Matrix<double> matmul(MatrixView<double>, MatrixView<double>);

}  // namespace radix::linalg
