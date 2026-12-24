#include <radix/linalg.hpp>
#include "reduction.hpp"

#include <algorithm>
#include <array>

namespace radix::linalg {

template<Real T>
Buffer<T> matvec(MatrixView<T> a, VectorView<T> x) {
    if (a.cols() != x.size()) throw ShapeError("matvec requires a.cols == x.size");
    Buffer<T> result(a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i)
        result[i] = detail::products<T>(a.cols(), [&](std::size_t k) {
            return std::pair{a(i, k), x[k]};
        });
    return result;
}

template<Real T>
Matrix<T> matmul(MatrixView<T> a, MatrixView<T> b) {
    if (a.cols() != b.rows()) throw ShapeError("matmul requires a.cols == b.rows");
    Matrix<T> result(a.rows(), b.cols());
    if (!a.rows() || !b.cols() || !a.cols()) return result;

    // Walk B by contiguous row segments. Each cell sees the same sequence
    // of products as dot, including the final partial block.
    constexpr std::size_t block = 32;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t start = 0; start < b.cols(); start += block) {
            const auto width = std::min(block, b.cols() - start);
            std::array<detail::Accumulator<T>, block> sums{};
            for (std::size_t k = 0; k < a.cols(); ++k) {
                const T aik = a(i, k);
                for (std::size_t j = 0; j < width; ++j)
                    sums[j].product(aik, b(k, start + j));
            }
            for (std::size_t j = 0; j < width; ++j)
                result(i, start + j) = sums[j].finish(a.cols(), [&](std::size_t k) {
                    return std::pair{a(i, k), b(k, start + j)};
                });
        }
    }
    return result;
}

template Buffer<float> matvec(MatrixView<float>, VectorView<float>);
template Buffer<double> matvec(MatrixView<double>, VectorView<double>);
template Matrix<float> matmul(MatrixView<float>, MatrixView<float>);
template Matrix<double> matmul(MatrixView<double>, MatrixView<double>);

}  // namespace radix::linalg
