#include <radix/elementary.hpp>

int main() {
    const float x[]{1, 2};
    const auto y = radix::elementary::log<float>(x);
    return y[0] == 0 && y[1] > 0 && radix::elementary::pow(2., 3.) == 8 ? 0 : 1;
}
