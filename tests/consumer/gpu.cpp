#include <radix/gpu.hpp>

int main() {
    using namespace radix;
    tensor::Program p(1,{{tensor::Operation::negate,0,0}});
    if (p.inputs() != 1) return 1;
    try { gpu::synchronize(-1); }
    catch (const std::invalid_argument&) { return 0; }
    return 1;
}
