#pragma once
#include "backend/library.hpp"
#include <vector>

namespace radix::gpu {

class HipCompiler {
    Library lib_;
public:
    HipCompiler();
    std::vector<char> compile(const std::string& arch, const std::string& source) const;
};

}  // namespace radix::gpu
