#include <radix/tensor.hpp>
#include <radix/core/workspace.hpp>
#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>

namespace radix::tensor {

namespace {
template<Real T>
void step(Operation op, VectorView<T> x, VectorView<T> y, std::span<T> z, VectorView<T> third = {}) {
    switch (op) {
        case Operation::add: return arithmetic::add_into<T>(x, y, z);
        case Operation::subtract: return arithmetic::subtract_into<T>(x, y, z);
        case Operation::multiply: return arithmetic::multiply_into<T>(x, y, z);
        case Operation::divide: return arithmetic::divide_into<T>(x, y, z);
        case Operation::exp2: return elementary::exp2_into<T>(x, z);
        case Operation::expm1: return elementary::expm1_into<T>(x, z);
        case Operation::log2: return elementary::log2_into<T>(x, z);
        case Operation::log10: return elementary::log10_into<T>(x, z);
        case Operation::log1p: return elementary::log1p_into<T>(x, z);
        case Operation::tan: return elementary::tan_into<T>(x, z);
        case Operation::asin: return elementary::asin_into<T>(x, z);
        case Operation::acos: return elementary::acos_into<T>(x, z);
        case Operation::atan: return elementary::atan_into<T>(x, z);
        case Operation::pow: return elementary::pow_into<T>(x, y, z);
        case Operation::atan2: return elementary::atan2_into<T>(x, y, z);
        case Operation::sqrt: return elementary::sqrt_into<T>(x, z);
        case Operation::exp: return elementary::exp_into<T>(x, z);
        case Operation::log: return elementary::log_into<T>(x, z);
        case Operation::sin: return elementary::sin_into<T>(x, z);
        case Operation::cos: return elementary::cos_into<T>(x, z);
        case Operation::negate:
            for (std::size_t i = 0; i < z.size(); ++i) z[i] = -x[i];
            return;
        case Operation::conj: std::copy(x.begin(), x.end(), z.begin()); return;
        case Operation::multiply_add: return arithmetic::multiply_add_into<T>(x,y,third,z);
        default: break;
    }
    for (std::size_t i=0; i<z.size(); ++i) {
        const T a=x[i], b=y[i], c=third[i];
        switch (op) {
            case Operation::abs: z[i] = arithmetic::abs(a); break;
            case Operation::trunc: z[i] = arithmetic::trunc(a); break;
            case Operation::floor: z[i] = arithmetic::floor(a); break;
            case Operation::ceil: z[i] = arithmetic::ceil(a); break;
            case Operation::round: z[i] = arithmetic::round(a); break;
            case Operation::rint: z[i] = arithmetic::rint(a); break;
            case Operation::signbit: z[i] = arithmetic::signbit(a); break;
            case Operation::isfinite: z[i] = arithmetic::isfinite(a); break;
            case Operation::isnan: z[i] = arithmetic::isnan(a); break;
            case Operation::isinf: z[i] = arithmetic::isinf(a); break;
            case Operation::fmod: z[i] = arithmetic::fmod(a,b); break;
            case Operation::floor_divide: z[i] = arithmetic::floor_divide(a,b); break;
            case Operation::remainder: z[i] = arithmetic::remainder(a,b); break;
            case Operation::ieee_remainder: z[i] = arithmetic::ieee_remainder(a,b); break;
            case Operation::copysign: z[i] = arithmetic::copysign(a,b); break;
            case Operation::nextafter: z[i] = arithmetic::nextafter(a,b); break;
            case Operation::minimum: z[i] = arithmetic::minimum(a,b); break;
            case Operation::maximum: z[i] = arithmetic::maximum(a,b); break;
            case Operation::fmin: z[i] = arithmetic::fmin(a,b); break;
            case Operation::fmax: z[i] = arithmetic::fmax(a,b); break;
            case Operation::fma: z[i] = arithmetic::fma(a,b,c); break;
            case Operation::clip: z[i] = arithmetic::clip(a,b,c); break;
            case Operation::sinh: z[i] = elementary::sinh(a); break;
            case Operation::cosh: z[i] = elementary::cosh(a); break;
            case Operation::tanh: z[i] = elementary::tanh(a); break;
            case Operation::asinh: z[i] = elementary::asinh(a); break;
            case Operation::acosh: z[i] = elementary::acosh(a); break;
            case Operation::atanh: z[i] = elementary::atanh(a); break;
            case Operation::sinpi: z[i] = elementary::sinpi(a); break;
            case Operation::cospi: z[i] = elementary::cospi(a); break;
            case Operation::cbrt: z[i] = elementary::cbrt(a); break;
            case Operation::equal: z[i]=T(a==b); break;
            case Operation::not_equal: z[i]=T(a!=b); break;
            case Operation::less: z[i]=T(a<b); break;
            case Operation::less_equal: z[i]=T(a<=b); break;
            case Operation::greater: z[i]=T(a>b); break;
            case Operation::greater_equal: z[i]=T(a>=b); break;
            case Operation::logical_and: z[i]=T(a!=0 && b!=0); break;
            case Operation::logical_or: z[i]=T(a!=0 || b!=0); break;
            case Operation::logical_xor: z[i]=T((a!=0)!=(b!=0)); break;
            case Operation::logical_not: z[i]=T(a==0); break;
            case Operation::where: z[i]=a!=0 ? b : c; break;
            case Operation::hypot: z[i]=elementary::hypot(a,b); break;
            case Operation::mantissa: z[i]=elementary::frexp(a).first; break;
            case Operation::exponent: z[i]=static_cast<T>(elementary::frexp(a).second); break;
            case Operation::ldexp: {
                // Beyond this range every nonzero finite input is already
                // saturated. Clamp before converting a floating register to int.
                if (std::isnan(b)) throw std::invalid_argument("invalid exponent");
                z[i]=std::ldexp(a,static_cast<int>(std::clamp(b,T(-4096),T(4096))));
                break;
            }
            case Operation::fractional: z[i]=elementary::modf(a).first; break;
            case Operation::integral: z[i]=elementary::modf(a).second; break;
            default: throw std::invalid_argument("unsupported real operation");
        }
    }
}

template<Real T> Complex<T> complex_sqrt(Complex<T> z) {
    // Some standard libraries compute sqrt through polar coordinates,
    // leaving cos(pi/2) in the real component on the negative real axis.
    const T x = z.real(), y = z.imag();
    if (y == 0 && !std::isnan(x)) {
        const T root = std::sqrt(std::abs(x));
        if (x < 0) return {T(0), std::copysign(root, y)};
        return {root, y};
    }
    return std::sqrt(z);
}

// The double-angle denominator cos(2*x)+cosh(2*y) loses its significant
// bits at a pole. Use cos(x)^2+sinh(y)^2 there for both tan and tanh.
template<Real T> Complex<T> complex_tangent(Complex<T> z, bool hyperbolic) {
    const T x = hyperbolic ? z.imag() : z.real();
    const T y = hyperbolic ? z.real() : z.imag();
    if (std::abs(y) < T(0.5) && std::isfinite(x)) {
        const T c = std::cos(x);
        if (std::abs(c) < T(0.5)) {
            const T s = std::sinh(y);
            const T d = std::fma(s, s, c*c);
            const T circular = std::sin(x)*c/d;
            const T hyper = s*std::cosh(y)/d;
            return hyperbolic ? Complex<T>{hyper, circular} : Complex<T>{circular, hyper};
        }
    }
    return hyperbolic ? std::tanh(z) : std::tan(z);
}

template<Real T> Complex<T> complex_expm1(Complex<T> z) {
    const auto x=z.real(), y=z.imag();
    if (std::abs(x)>T(.5) || std::abs(y)>T(.5)) return std::exp(z)-T(1);
    const T s=std::sin(y/T(2));
    return {std::expm1(x)*std::cos(y)-T(2)*s*s, std::exp(x)*std::sin(y)};
}

template<Real T> Complex<T> complex_log1p(Complex<T> z) {
    const auto x=z.real(), y=z.imag();
    if (std::abs(x)>T(.5) || std::abs(y)>T(.5)) return std::log(Complex<T>(T(1)+x,y));
    return {std::log1p(x*(T(2)+x)+y*y)/T(2), std::atan2(y,T(1)+x)};
}

template<Real T>
void step(Operation op, VectorView<Complex<T>> x, VectorView<Complex<T>> y, std::span<Complex<T>> z,
          VectorView<Complex<T>> third) {
    // A complex array is a contiguous sequence of interleaved components.
    if (op == Operation::add || op == Operation::subtract) {
        return step<T>(op, {reinterpret_cast<const T*>(x.data()), 2*x.size()},
                       {reinterpret_cast<const T*>(y.data()), 2*y.size()},
                       {reinterpret_cast<T*>(z.data()), 2*z.size()});
    }
    for (std::size_t i = 0; i < z.size(); ++i) {
        const auto a=x[i], b=y[i];
        switch (op) {
            case Operation::multiply: z[i] = x[i]*y[i]; break;
            case Operation::divide: z[i] = complex_divide(a,b); break;
            case Operation::negate: z[i] = -x[i]; break;
            case Operation::sqrt: z[i] = complex_sqrt(a); break;
            case Operation::exp: z[i] = std::exp(x[i]); break;
            case Operation::log: z[i] = std::log(x[i]); break;
            case Operation::sin: z[i] = std::sin(x[i]); break;
            case Operation::cos: z[i] = std::cos(x[i]); break;
            case Operation::conj: z[i] = std::conj(x[i]); break;
            case Operation::exp2: z[i] = std::exp(a*std::numbers::ln2_v<T>); break;
            case Operation::log2: z[i] = std::log(a)/std::numbers::ln2_v<T>; break;
            case Operation::log10: z[i] = std::log10(a); break;
            case Operation::expm1: z[i] = complex_expm1(a); break;
            case Operation::log1p: z[i] = complex_log1p(a); break;
            case Operation::pow: z[i] = b==Complex<T>{} ? Complex<T>{1} : std::pow(a,b); break;
            case Operation::tan: z[i] = complex_tangent(a, false); break;
            case Operation::asin: z[i] = std::asin(a); break;
            case Operation::acos: z[i] = std::acos(a); break;
            case Operation::atan: z[i] = std::atan(a); break;
            case Operation::sinh: z[i] = std::sinh(a); break;
            case Operation::cosh: z[i] = std::cosh(a); break;
            case Operation::tanh: z[i] = complex_tangent(a, true); break;
            case Operation::asinh: z[i] = std::asinh(a); break;
            case Operation::acosh: z[i] = std::acosh(a); break;
            case Operation::atanh: z[i] = std::atanh(a); break;
            case Operation::real: z[i] = a.real(); break;
            case Operation::imag: z[i] = a.imag(); break;
            case Operation::magnitude: z[i] = std::abs(a); break;
            case Operation::angle: z[i] = std::arg(a); break;
            case Operation::isfinite: z[i] = T(arithmetic::isfinite(a)); break;
            case Operation::isnan: z[i] = T(arithmetic::isnan(a)); break;
            case Operation::isinf: z[i] = T(arithmetic::isinf(a)); break;
            case Operation::equal: z[i] = T(a==b); break;
            case Operation::not_equal: z[i] = T(a!=b); break;
            case Operation::where: z[i] = a.real()!=0 ? b : third[i]; break;
            default: throw std::invalid_argument("unsupported complex operation");
        }
    }
}
}  // namespace

template<Scalar T>
void evaluate(const Program& p, std::span<const ArrayView<const T>> src, ArrayView<T> dst) {
    if (src.size() != p.inputs()) throw ShapeError("expression input count mismatch");
    p.validate_domain(!Real<T>);
    std::vector<const Layout*> layouts;
    for (const auto& s : src) {
        layouts.push_back(&s.layout());
        detail::check_overlap(dst, s);
    }
    const IterationPlan plan(layouts, dst.layout());
    if (!plan.blocks()) return;
    const auto& code = p.code();
    if constexpr (Real<T>) {
        if (p.multiply_add()) {
            const auto& a = src[code[0].left];
            const auto& b = src[code[0].right];
            const auto& c = src[code[1].right];
            if (a.contiguous() && b.contiguous() && c.contiguous() && dst.contiguous()
                && a.shape() == dst.shape() && b.shape() == dst.shape() && c.shape() == dst.shape()) {
                const auto n = dst.size();
                const auto ctx = execution::current_context();
                const auto workers = ctx.schedule(n, n, 4*sizeof(T)).workers;
                return execution::parallel_for(workers, workers, [&](std::size_t i) {
                    execution::ScopedContext scope(ctx);
                    const auto size = n/workers, extra = n%workers;
                    const auto start = i*size + std::min(i, extra);
                    const auto length = size + (i < extra);
                    arithmetic::multiply_add_into<T>({a.data()+start, length}, {b.data()+start, length},
                                                      {c.data()+start, length}, {dst.data()+start, length});
                });
            }
            return map_into(dst, arithmetic::multiply_add_into<T>, a, b, c);
        }
    }
    const auto ctx = execution::current_context();
    const auto slots = src.size() + code.size();
    const auto schedule = ctx.schedule(dst.size(), dst.size(), slots * sizeof(T), execution::Work::arithmetic);
    const auto tile = std::min(plan.width(), schedule.tile);
    const auto per_row = 1 + (plan.width() - 1) / tile;
    const auto tasks = per_row * plan.blocks();
    const auto workers = std::min(tasks, schedule.workers);
    execution::parallel_for(workers, workers, [&](std::size_t worker) {
        execution::ScopedContext scope(ctx);
        // Each register holds at most one cache tile, including common
        // subexpressions referred to by multiple later instructions.
        std::pmr::vector<T> temp(slots * tile, &memory::resource());
        std::vector<VectorView<T>> values(slots);
        const auto part = tasks/workers, rest = tasks%workers;
        const auto begin = worker*part + std::min(worker,rest);
        for (auto task = begin; task < begin + part + (worker < rest); ++task) {
            const auto row = task/per_row, start = task%per_row*tile;
            const auto n = std::min(tile, plan.width() - start);
            for (std::size_t i = 0; i < src.size(); ++i) {
                const auto stride = plan.step(i);
                const auto* ptr = src[i].data() + plan.offset(i,row) + std::ptrdiff_t(start)*stride;
                if (stride == 1) values[i] = {ptr,n};
                else {
                    auto* data = temp.data() + i*tile;
                    for (std::size_t j = 0; j < n; ++j) data[j] = ptr[std::ptrdiff_t(j)*stride];
                    values[i] = {data,n};
                }
            }
            auto reg = src.size();
            for (const auto op : code) {
                std::span<T> buf{temp.data() + reg*tile,n};
                step(op.op, values[op.left], values[op.right], buf, values[op.third]);
                values[reg++] = buf;
            }
            auto* out = dst.data() + plan.offset(src.size(), row);
            const auto stride = plan.step(src.size());
            if (stride == 1) std::copy_n(values.back().data(), n, out + start);
            else for (std::size_t j = 0; j < n; ++j) out[std::ptrdiff_t(start+j)*stride] = values.back()[j];
        }
    });
}

#define RADIX_EVAL(T) template void evaluate<T>(const Program&, std::span<const ArrayView<const T>>, ArrayView<T>)
RADIX_EVAL(float);
RADIX_EVAL(double);
RADIX_EVAL(Complex<float>);
RADIX_EVAL(Complex<double>);
#undef RADIX_EVAL
}  // namespace radix::tensor
