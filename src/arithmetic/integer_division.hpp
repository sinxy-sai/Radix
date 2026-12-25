#pragma once

#include <radix/arithmetic/big_int.hpp>

namespace radix::arithmetic::detail {

// Python floor division can adjust the two unshared output buffers in
// place. The public C++ divmod keeps its truncation-toward-zero contract.
struct IntegerDivision {
    static std::pair<BigInt, BigInt> floor(const BigInt& a, const BigInt& b,
                                           bool keep_quotient, bool keep_remainder);
};

}  // namespace radix::arithmetic::detail
