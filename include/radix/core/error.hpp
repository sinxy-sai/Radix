#pragma once

#include <stdexcept>

namespace radix {

class DivisionByZero : public std::domain_error {
public:
    using std::domain_error::domain_error;
};

// Callers can distinguish invalid dimensions from an unrepresentable allocation.
// Allocation failure itself is reported by std::bad_alloc.
class ShapeError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

class SizeOverflowError : public std::length_error {
public:
    using std::length_error::length_error;
};

}  // namespace radix
