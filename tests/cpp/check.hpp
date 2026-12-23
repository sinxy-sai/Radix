#pragma once

#include <cstdlib>
#include <iostream>

// Unlike assert, tests must also run in Release builds.
inline void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "Failed: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class E, class Fn>
void expect_error(Fn fn, const char* message) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    check(false, message);
}
