#pragma once

#include "tile.hpp"

namespace radix::tensor::host {

inline bool direct(const Executable& exe) {
    const auto& blocks = exe.schedule().blocks;
    return blocks.size() == 1 && blocks.front().outputs == exe.program().outputs();
}

struct Prepared {
    StoragePlan storage;
    std::vector<std::optional<TilePlan>> tiles;
    std::vector<HostView> direct_inputs;
};

void check_inputs(const Executable&, std::span<const HostView>);
StoragePlan storage(const ExecutionPlan&, std::span<const HostView>);
std::vector<HostArray> run(const Executable&, std::span<const HostView>, execution::Context, const Prepared*);

} // namespace radix::tensor::host
