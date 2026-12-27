#include <radix/tensor/host.hpp>
#include "dtypes.hpp"
#include "strided.hpp"
#include <pybind11/stl.h>
#include <memory>
#include <optional>

namespace {
using namespace radix;

tensor::HostView host_input(py::handle a) {
    if (py::array_t<bool, 0>::check_(a)) {
        // NumPy masks have byte storage. HostView reads their representation
        // with memcpy and normalizes nonzero mask bytes on entry.
        auto raw = a.attr("view")(py::dtype::of<std::uint8_t>());
        tensor::HostView view(binding::borrow<const std::uint8_t>(raw));
        view.type = DType::boolean;
        return view;
    }
    if (py::array_t<std::int32_t, 0>::check_(a))
        return tensor::HostView(binding::borrow<const std::int32_t>(a));
    return binding::visit_type(a, [&]<class T>() { return tensor::HostView(binding::borrow<const T>(a)); });
}

template <class Run> auto compute_host(bool small, Run run) {
    if (small) return run();
    py::gil_scoped_release release;
    return run();
}

template <class Run> py::tuple host_results(Run run, bool small = false) {
    auto results = compute_host(small, run);
    py::tuple values(results.size());
    for (std::size_t i = 0; i < results.size(); ++i)
        values[i] = std::visit([](auto& a) { return binding::array_result(std::move(a)); }, results[i]);
    return values;
}

// NumPy owners can be resized, reinterpreted or restrided after planning.
// Check the entire binding with the GIL held before using borrowed storage.
struct BoundArray {
    py::array owner;
    py::dtype type;
    Shape shape;
    Strides strides;
    const void* address;

    explicit BoundArray(py::handle h) : owner(native(h)), type(owner.dtype()), address(owner.data()) {
        if (owner.ndim()) {
            shape.assign(owner.shape(), owner.shape() + owner.ndim());
            strides.assign(owner.strides(), owner.strides() + owner.ndim());
        }
    }

    bool unchanged() const {
        if (address != owner.data() || !(owner.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) ||
            shape.size() != static_cast<std::size_t>(owner.ndim()) ||
            !std::equal(shape.begin(), shape.end(), owner.shape()) ||
            !std::equal(strides.begin(), strides.end(), owner.strides()))
            return false;
        const auto current = owner.dtype();
        return current.is(type) || py::detail::npy_api::get().PyArray_EquivTypes_(current.ptr(), type.ptr());
    }

private:
    static py::array native(py::handle h) {
        if (Py_TYPE(h.ptr()) != py::detail::npy_api::get().PyArray_Type_)
            throw py::type_error("expected a NumPy array");
        return py::reinterpret_borrow<py::array>(h);
    }
};

class BoundArrays {
    struct Output {
        std::size_t index;
        BoundArray array;
    };
    std::vector<BoundArray> inputs_;
    std::vector<Output> outputs_;
    std::optional<DType> dense_;
    bool small_{};
    tensor::HostPlan plan_;

    tensor::HostPlan bind(std::shared_ptr<tensor::Executable> exe, const py::tuple& args,
                          const py::tuple& targets) {
        if (!exe || exe->device() >= 0) throw ShapeError("expected a CPU plan");
        const auto& p = exe->program();
        if (args.size() != p.inputs()) throw ShapeError("incorrect plan input count");
        if (targets.size() != p.outputs().size()) throw ShapeError("incorrect plan output count");
        std::vector<tensor::HostView> views;
        views.reserve(args.size());
        inputs_.reserve(args.size());
        for (auto h : args) views.push_back(host_input(inputs_.emplace_back(h).owner));
        for (std::size_t i = 0; i < targets.size(); ++i) {
            if (targets[i].is_none()) continue;
            BoundArray dst(targets[i]);
            const auto id = p.outputs()[i];
            if (dst.shape != exe->schedule().shapes[id]) throw ShapeError("output shape does not match plan");
            const auto type = binding::dtype(p.types()[id]);
            if (!py::detail::npy_api::get().PyArray_EquivTypes_(dst.type.ptr(), type.ptr()))
                throw py::type_error("output dtype does not match plan");
            if (targets.size() == 1 && (dst.owner.flags() & py::array::c_style) &&
                (p.types()[id] == DType::float32 || p.types()[id] == DType::float64))
                dense_ = p.types()[id];
            outputs_.push_back({i, std::move(dst)});
        }
        // A scalar output may still reduce a large intermediate. Count
        // all scheduled shapes before keeping the GIL for short programs.
        const auto& shapes = exe->schedule().shapes;
        small_ = p.code().size() <= 8 && std::all_of(shapes.begin(), shapes.end(), [](const Shape& shape) {
                     return element_count(shape) <= 512;
                 });
        return tensor::HostPlan(std::move(exe), views);
    }

    template <Real T> py::tuple run_into() const {
        auto out = outputs_.front().array.owner;
        const auto n = static_cast<std::size_t>(out.size());
        std::span<T> dst{static_cast<T*>(out.mutable_data()), n};
        py::tuple values(1);
        values[0] = out;
        compute_host(small_, [&] { plan_.run_into(dst); });
        return values;
    }

    bool destinations_valid() const {
        for (const auto& dst : outputs_)
            if (!dst.array.owner.writeable() || !dst.array.unchanged()) return false;
        return true;
    }

public:
    BoundArrays(std::shared_ptr<tensor::Executable> exe, const py::tuple& args, const py::tuple& targets)
        : plan_(bind(std::move(exe), args, targets)) {}

    py::object run() const {
        // Python has already checked overlap at bind time. Return control
        // to its full validation path whenever that proof might be stale.
        for (const auto& input : inputs_)
            if (!input.unchanged()) return py::none();
        if (!destinations_valid()) return py::none();
        if (dense_) return *dense_ == DType::float32 ? run_into<float>() : run_into<double>();
        auto results = host_results([&] { return plan_.run(); }, small_);
        // The executor releases the GIL. Recheck every destination before
        // committing any writes, including when outputs alias inputs.
        if (!destinations_valid()) return py::none();
        for (const auto& dst : outputs_) {
            const auto& out = dst.array.owner;
            if (py::detail::npy_api::get().PyArray_CopyInto_(out.ptr(), results[dst.index].ptr()) < 0)
                throw py::error_already_set();
            results[dst.index] = out;
        }
        return results;
    }
};
} // namespace

void bind_host_plan(py::module_ m) {
    using namespace radix;
    py::class_<BoundArrays>(m, "HostPlan")
        .def(py::init<std::shared_ptr<tensor::Executable>, py::tuple, py::tuple>())
        .def("run", &BoundArrays::run);
    m.def("run_cpu", [](const tensor::Executable& exe, const std::vector<py::array>& args) {
        if (exe.device() >= 0) throw ShapeError("expected a CPU plan");
        std::vector<tensor::HostView> inputs;
        inputs.reserve(args.size());
        for (const auto& a : args) inputs.push_back(host_input(a));
        return host_results([&] { return tensor::execute(exe, inputs); });
    });
}
