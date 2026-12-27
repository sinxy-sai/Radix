#pragma once

#include <array>
#include <cstdint>

namespace radix::numeric {

// Little-endian words of RN((2*ln(2)/pi)*2^1280) shared by the host
// and generated device kernels. Verified by accuracy/test_check.py.
inline constexpr std::array<std::uint32_t, 40> ln2_quadrants{
    0xdc77be31u, 0xa333a25fu, 0xfc78b439u, 0xcfedb1b6u, 0xeac0d479u, 0xea5ffdabu, 0x53e62918u, 0xb1a563a2u,
    0x2d0628e8u, 0x759f345eu, 0x5c5527bbu, 0xead0c243u, 0x7502282au, 0x7309c45au, 0x2a8c8f67u, 0xfe0bb062u,
    0x71f05fedu, 0xbff15cbcu, 0x5e8f9c23u, 0x682402afu, 0xd91a29f5u, 0x490d15bdu, 0x67c0db3cu, 0x51358cedu,
    0x90cbc735u, 0x30ffa9aeu, 0x20d6eb52u, 0x0394db30u, 0xd8bee211u, 0x15f5cb6fu, 0x9b48be48u, 0x76e866fcu,
    0xea9f8fcau, 0x1d72013au, 0x1d495c36u, 0x8e13becdu, 0x55fef3ddu, 0xb608582eu, 0xfa5a6eecu, 0x70f7263du,
};

} // namespace radix::numeric
