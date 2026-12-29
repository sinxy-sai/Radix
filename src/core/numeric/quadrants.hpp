#pragma once

#include <array>
#include <cstdint>

namespace radix::numeric {

// Little-endian 32-bit limbs of RN(2^1280 * 2/pi). Even the largest
// binary64 input leaves over 250 fractional bits after multiplication.
// The MPFR test suite regenerates and checks the table independently.
inline constexpr std::array<std::uint32_t, 40> two_over_pi{
    0x9af4361eu, 0xf0cfbc20u, 0xfc7b6babu, 0x56033046u, 0x1f8d5d08u,
    0x6bfb5fb1u, 0x8a5292eau, 0x3d0739f7u, 0xebe5f17bu, 0x7527bac7u,
    0x9e5fea2du, 0x4f463f66u, 0x27cb09b7u, 0x6d367ecfu, 0x5a0a6d1fu,
    0xef2f118bu, 0xde05980fu, 0x1ff897ffu, 0xbdf9283bu, 0x9c845f8bu,
    0x835339f4u, 0x3991d639u, 0xb45f7e41u, 0xe99c7026u, 0x2ebb4484u,
    0xe88235f5u, 0xb129a73eu, 0xfe1deb1cu, 0x09d1921cu, 0x06492eeau,
    0x424dd2e0u, 0xb7246e3au, 0xdebbc561u, 0xfe5163abu, 0x3c439041u,
    0xdb629599u, 0xf534ddc0u, 0xfc2757d1u, 0x4e441529u, 0xa2f9836eu,
};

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
