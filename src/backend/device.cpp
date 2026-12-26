#include "driver.hpp"
#include "numeric/accumulator.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace radix::gpu {
namespace {

const Drivers& drivers() {
    static const auto list = [] {
        Drivers result;
        [[maybe_unused]] auto probe = [&](auto discover) {
            // A broken or missing vendor installation must not mask the others.
            try { discover(result); } catch (const std::runtime_error&) {}
        };
#ifdef RADIX_USE_OPENCL
        probe(discover_opencl);
#endif
#ifdef RADIX_USE_CUDA
        probe(discover_cuda);
#endif
#ifdef RADIX_USE_HIP
        probe(discover_hip);
#endif
#ifdef RADIX_USE_METAL
        probe(discover_metal);
#endif
        return result;
    }();
    return list;
}

Driver& driver(int device) {
    if (device < 0 || static_cast<std::size_t>(device) >= drivers().size())
        throw std::invalid_argument("GPU index unavailable");
    return *drivers()[device];
}

std::size_t width(DType type) {
    return (wide_type(type) ? 8u : 4u) * (complex_type(type) ? 2u : 1u);
}

template<Real T>
std::vector<T> host_copy(const Array& array) {
    std::vector<T> data(array.bytes()/sizeof(T));
    array.download(std::as_writable_bytes(std::span{data}));
    return data;
}

}  // namespace

struct Access {
    static void* get(const Array& a) { return a.memory_.get(); }
};

std::vector<Device> devices() {
    std::vector<Device> result;
    for (auto& d : drivers()) result.push_back(d->desc);
    return result;
}

void synchronize(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    d.synchronize();
}

Array::Array(int device, DType type, Shape shape)
    : device_(device), type_(type), shape_(std::move(shape)) {
    auto& d = driver(device);
    if (type < DType::float32 || type > DType::complex128 || (wide_type(type) && !d.desc.fp64))
        throw std::invalid_argument("unsupported device dtype");
    bytes_ = memory::checked_product(element_count(shape_), width(type));
    if (!bytes_) return;
    std::lock_guard lock(d.mutex);
    memory_ = d.allocate(bytes_);
}

Array Array::reshape(Shape shape) const {
    if (element_count(shape) != element_count(shape_)) throw ShapeError("cannot change device array size");
    auto result = *this;
    result.shape_ = std::move(shape);
    return result;
}

void Array::upload(std::span<const std::byte> data) {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU upload length");
    if (!bytes_) return;
    auto& d = driver(device_);
    std::lock_guard lock(d.mutex);
    d.write(memory_.get(), data);
}

void Array::download(std::span<std::byte> data) const {
    if (data.size() != bytes_) throw ShapeError("incorrect GPU download length");
    if (!bytes_) return;
    auto& d = driver(device_);
    std::lock_guard lock(d.mutex);
    d.read(memory_.get(), data);
}

Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.empty() || inputs.size() != p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto device = inputs.front().device();
    const auto type = inputs.front().dtype();
    auto& d = driver(device);
    Shape shape;
    std::vector<void*> args;
    for (const auto& a : inputs) {
        if (a.device() != device || a.dtype() != type) throw std::invalid_argument("GPU inputs must match");
        shape = broadcast_shape(shape, a.shape());
        args.push_back(Access::get(a));
    }
    for (auto op : p.code())
        if (op.op == tensor::Operation::divide && type == DType::float32 && !d.desc.accurate_divide)
            throw std::invalid_argument("device cannot guarantee correctly rounded FP32 division");
    Array result(device, type, shape);
    if (!result.bytes()) return result;
    args.push_back(Access::get(result));
    auto src = source::program(d.api_kind, p, inputs, shape);
    std::lock_guard lock(d.mutex);
    d.launch(src, args, element_count(shape), 0);
    return result;
}

namespace {

template<Real T, Real Partial>
void finish_sum(const Array& src, const ReductionPlan& plan, std::size_t groups,
                const std::vector<std::array<Partial,4>>& partials, std::span<std::byte> dst) {
    std::vector<T> host;
    const auto channels = complex_type(src.dtype()) ? 2u : 1u;
    for (std::size_t row = 0; row < plan.rows()*channels; ++row) {
        using Acc = numeric::Accumulator<T>;
        Acc value;
        for (auto i = row*groups; i < (row+1)*groups; ++i) {
            const auto& v = partials[i];
            value.merge(Acc::bounded(v[0], v[1], v[2]));
        }
        const auto result = value.finish(plan.length(), [&](std::size_t i) {
            if (host.empty()) host = host_copy<T>(src);
            const auto index = plan.base(row/channels) + plan.offset(i);
            return std::pair{host[channels*index + row%channels], T{1}};
        });
        std::memcpy(dst.data()+row*sizeof(T), &result, sizeof(T));
    }
}

// The device certifies ordinary cells. Fetch operands only when a cell
// crosses a rounding boundary or needs nonfinite/underflow handling.
template<Real T>
void repair(const Array& left, const Array& right, Array& dst, const Array& flags) {
    const auto k = left.shape()[1], n = right.shape()[1];
    const bool complex = complex_type(left.dtype());
    const auto a = host_copy<T>(left), b = host_copy<T>(right);
    auto c = host_copy<T>(dst);
    std::vector<unsigned> retry(flags.bytes()/sizeof(unsigned));
    flags.download(std::as_writable_bytes(std::span{retry}));
    for (std::size_t i = 0; i < retry.size(); ++i) {
        if (!retry[i]) continue;
        const auto row = i/n, col = i%n;
        if (!complex) {
            c[i] = numeric::products<T>(k, [&](auto j) { return std::pair{a[row*k+j], b[j*n+col]}; });
        } else {
            for (int channel : {0,1}) {
                c[2*i+channel] = numeric::products<T>(2*k, [&](auto term) {
                    const auto j = term/2, imag = term%2;
                    const T x = a[2*(row*k+j)+imag];
                    return std::pair{imag && !channel ? -x : x, b[2*(j*n+col)+(imag^channel)]};
                });
            }
        }
    }
    dst.upload(std::as_bytes(std::span{c}));
}

}  // namespace

void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst) {
    const ReductionPlan plan({src.shape(), contiguous_strides(src.shape())}, axes, keepdims);
    if (dst.size() != memory::checked_product(plan.rows(), width(src.dtype())))
        throw ShapeError("incorrect GPU reduction output size");
    if (!plan.rows()) return;
    if (!plan.length()) { std::fill(dst.begin(), dst.end(), std::byte{}); return; }
    auto& d = driver(src.device());
    const auto block = std::bit_ceil(static_cast<unsigned>(std::min<std::size_t>(128, plan.length())));
    const auto groups = std::min<std::size_t>(512, 1 + (plan.length()-1)/8192);
    const auto count = memory::checked_product(plan.rows(), groups*(complex_type(src.dtype()) ? 2 : 1));
    const auto n = memory::checked_product(count, block);
    Array temp(src.device(), d.desc.fp64 ? DType::float64 : DType::float32, {count,4});
    const auto code = source::reduction(d.api_kind, plan, src.dtype(), block, groups, d.desc.fp64);
    {
        std::lock_guard lock(d.mutex);
        void* args[]{Access::get(src), Access::get(temp)};
        d.launch(code, args, n, block);
    }
    if (!d.desc.fp64) {
        // FP32-only hardware. Merge the two components and their absolute
        // error bounds in binary64 on the host, with the same replay guard.
        std::vector<std::array<float,4>> partials(count);
        temp.download(std::as_writable_bytes(std::span{partials}));
        return finish_sum<float>(src, plan, groups, partials, dst);
    }
    std::vector<std::array<double,4>> partials(count);
    temp.download(std::as_writable_bytes(std::span{partials}));
    if (wide_type(src.dtype())) finish_sum<double>(src, plan, groups, partials, dst);
    else finish_sum<float>(src, plan, groups, partials, dst);
}

Array component(const Array& a, bool phase) {
    if (!complex_type(a.dtype())) throw std::invalid_argument("expected a complex device array");
    Array result(a.device(), wide_type(a.dtype()) ? DType::float64 : DType::float32, a.shape());
    if (!a.bytes()) return result;
    auto& d = driver(a.device());
    const auto n = element_count(a.shape());
    const auto src = source::component(d.api_kind,a.dtype(),phase,n);
    void* args[]{Access::get(a),Access::get(result)};
    std::lock_guard lock(d.mutex);
    d.launch(src,args,n,0);
    return result;
}

Array cast(const Array& a, DType target) {
    if (target == a.dtype()) return a;
    if (!can_cast(a.dtype(), target)) throw std::invalid_argument("lossy GPU conversion");
    Array result(a.device(),target,a.shape());
    if (!a.bytes()) return result;
    auto& d = driver(a.device());
    const auto n = element_count(a.shape());
    const auto src = source::cast(d.api_kind,a.dtype(),target,n);
    void* args[]{Access::get(a),Access::get(result)};
    std::lock_guard lock(d.mutex);
    d.launch(src,args,n,0);
    return result;
}

Array matmul(const Array& a, const Array& b) {
    if (a.device() != b.device() || a.dtype() != b.dtype())
        throw std::invalid_argument("GPU matmul requires one device and one dtype");
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw ShapeError("matmul requires (m,k) and (k,n)");
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    Array result(a.device(), a.dtype(), {m,n});
    if (!result.bytes()) return result;
    if (!k) {
        result.upload(std::vector<std::byte>(result.bytes()));
        return result;
    }
    auto& d = driver(a.device());
    const auto code = source::matmul(d.api_kind, a.dtype(), m, k, n, d.desc.fp64);
    Array flags(a.device(), DType::float32, {m,n});
    Array any(a.device(), DType::float32, {1});
    unsigned pending = 0;
    any.upload(std::as_bytes(std::span{&pending,1}));
    {
        std::lock_guard lock(d.mutex);
        void* args[]{Access::get(a), Access::get(b), Access::get(result), Access::get(flags), Access::get(any)};
        d.launch(code, args, m*n, 0);
    }
    any.download(std::as_writable_bytes(std::span{&pending,1}));
    if (pending) {
        if (wide_type(a.dtype())) repair<double>(a,b,result,flags);
        else repair<float>(a,b,result,flags);
    }
    return result;
}

}  // namespace radix::gpu
