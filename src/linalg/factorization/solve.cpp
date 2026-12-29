#include "linalg/matrix_ops.hpp"
#include "exact_factor.hpp"
#include "substitution.hpp"
#include "tridiagonal.hpp"
#include <radix/core/traits.hpp>

namespace radix::linalg {

template <Real T> Matrix<T> LUFactor::solve(MatrixView<T> rhs) const {
    if (rhs.rows() != size()) throw ShapeError("right-hand side has the wrong number of rows");
    if (singular()) throw LinAlgError("singular matrix");
    if (diagonal_) {
        auto x = detail::MatrixAccess::output<T>(size(), rhs.cols());
        for (std::size_t i = 0; i < size(); ++i) {
            for (std::size_t j = 0; j < rhs.cols(); ++j) {
                const auto v = detail::finite_entry(rhs(i, j)) / original_(i, i);
                if (!radix::detail::is_finite(v)) throw LinAlgError("nonfinite solution during substitution");
                x(i, j) = static_cast<T>(v);
            }
        }
        return x;
    }
    auto run = [&](MatrixView<double> b) {
        if (exact_) return exact_->solve<T>(b);
        if constexpr (std::same_as<T, double>) {
            if (tridiagonal_) {
                if (auto result = detail::solve_tridiagonal(original_.view(), b)) return std::move(*result);
            }
        }
        const detail::Substitution system{packed_, permutation_.span(), shifts_.span(), bool(balanced_)};
        auto x = system.apply(b);
        system.check(b, x, "nonfinite solution during substitution");
        if constexpr (std::same_as<T, double>) detail::refine(original_.view(), b, x, system);
        return detail::cast_result<T>(std::move(x));
    };
    if constexpr (std::same_as<T, double>) {
        for (std::size_t i = 0; i < size(); ++i)
            for (const auto v : rhs.row(i)) detail::finite_entry(v);
        return run(rhs);
    } else {
        const auto b = detail::copy_finite(rhs);
        return run(b.view());
    }
}

template <Real T> Buffer<T> LUFactor::solve(VectorView<T> rhs) const {
    return detail::MatrixAccess::take(solve(MatrixView<T>(rhs, rhs.size(), 1)));
}

template <Real T> Matrix<T> LUFactor::inverse() const {
    if (singular()) throw LinAlgError("singular matrix");
    if (diagonal_) {
        Matrix<T> x(size(), size());
        for (std::size_t i = 0; i < size(); ++i) {
            const auto v = 1. / original_(i, i);
            if (!radix::detail::is_finite(v)) throw LinAlgError("nonfinite inverse during substitution");
            x(i, i) = static_cast<T>(v);
        }
        return x;
    }
    if constexpr (std::same_as<T, double>) {
        if (tridiagonal_ && !exact_) {
            if (auto result = detail::solve_tridiagonal(original_.view())) return std::move(*result);
        }
    }
    const detail::Substitution system{packed_, permutation_.span(), shifts_.span(), bool(balanced_)};
    const bool panels = !exact_ && size() >= 64 && system.can_form_identity();
    const auto order = panels && std::same_as<T, float> ? 0 : size();
    Matrix<double> identity(order, order);
    for (std::size_t i = 0; i < order; ++i) identity(i, i) = 1;
    if (exact_) return exact_->solve<T>(identity.view());
    auto x = panels ? system.inverse_panels() : system.apply(identity.view());
    system.check(identity.view(), x, "nonfinite inverse during substitution");
    if constexpr (std::same_as<T, double>) detail::refine(original_.view(), identity.view(), x, system, true);
    return detail::cast_result<T>(std::move(x));
}

#define RADIX_SOLVE(T)                                                                                       \
    template Buffer<T> LUFactor::solve(VectorView<T>) const;                                                 \
    template Matrix<T> LUFactor::solve(MatrixView<T>) const;                                                 \
    template Matrix<T> LUFactor::inverse<T>() const
RADIX_SOLVE(float);
RADIX_SOLVE(double);
#undef RADIX_SOLVE

} // namespace radix::linalg
