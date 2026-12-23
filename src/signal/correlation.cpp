#include <radix/signal.hpp>
#include "backend/scalar/reduction.hpp"

#include <algorithm>
#include <stdexcept>

namespace radix::signal {
namespace {

std::size_t edge_index(std::size_t center, std::size_t offset,
                       std::size_t radius, std::size_t extent) {
    if (offset < radius) return center - std::min(center, radius - offset);
    return center + std::min(extent - 1 - center, offset - radius);
}

}  // namespace

template<Real T>
Matrix<T> correlate2d(MatrixView<T> image, MatrixView<T> kernel) {
    if (kernel.rows() % 2 == 0 || kernel.cols() % 2 == 0)
        throw std::invalid_argument("kernel dimensions must be positive and odd");
    Matrix<T> result(image.rows(), image.cols());
    if (!image.rows() || !image.cols()) return result;
    for (std::size_t i = 0; i < image.rows(); ++i) {
        for (std::size_t j = 0; j < image.cols(); ++j) {
            backend::scalar::Accumulator<T> pixel;
            for (std::size_t y = 0; y < kernel.rows(); ++y) {
                const auto row = edge_index(i, y, kernel.rows() / 2, image.rows());
                for (std::size_t x = 0; x < kernel.cols(); ++x) {
                    const auto col = edge_index(j, x, kernel.cols() / 2, image.cols());
                    pixel.add_product(image(row, col), kernel(y, x));
                }
            }
            result(i, j) = pixel.value();
        }
    }
    return result;
}

template Matrix<float> correlate2d(MatrixView<float>, MatrixView<float>);
template Matrix<double> correlate2d(MatrixView<double>, MatrixView<double>);

}  // namespace radix::signal
