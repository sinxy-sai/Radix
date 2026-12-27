#pragma once

#include "linalg/matrix_ops.hpp"
#include "kernels.hpp"
#include <radix/linalg/orthogonal.hpp>

namespace radix::linalg::detail {

double make_reflector(std::span<double> x, double& beta);

// In each column the entries above and on the diagonal belong to R.
// Below it are the tails of Householder vectors with implicit leading 1.
// Save power-of-two column scales separately, including when R would
// overflow. The same packed factors can lift singular vectors of R.
struct Householder {
    Matrix<double> packed;
    Buffer<double> tau;
    Buffer<int> scale;
    Reflect reflect;

    explicit Householder(Matrix<double> a);
    Matrix<double> upper() const;
    Matrix<double> basis() const;
    enum class Action { direct, basis, transpose };
    void apply(Matrix<double>& x, Action action = Action::direct) const;
};

} // namespace radix::linalg::detail
