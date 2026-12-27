"""Verify binary32 cube roots and first hypot rounding boundaries using integer arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.compare import evaluate


ONE = 1 << 23
BASE = 127 << 23
MASK = (1 << 32) - 1


def cube_high(t):
    """Return floor(t**3 / 2**32) for positive integers t < 2**26."""
    square = t * t
    return (square >> 32) * t + (((square & MASK) * t) >> 32)


def verify_cbrt(native):
    # x = m * 2**(e-23), e in {0,1,2}, so 1 <= cbrt(x) < 2.
    # If y = s/2**23 then both adjacent midpoints are (2s +- 1)/2**24.
    # The endpoints y=1 and y=2 need only the gap inside [1,2].
    # No midpoint can be exact since its numerator is odd while the
    # scaled input m*2**(e+49) has at least 49 trailing zero bits.
    count = 0
    errors = {"scalar": 0, "std": 0, "array": 0}
    block = 1 << 19
    for e in range(3):
        for start in range(0, ONE, block):
            f = np.arange(start, start+block, dtype=np.uint32)
            x = (f + np.uint32(BASE + (e << 23))).view(np.float32)
            actual = evaluate(native, {(32, "cbrt"): (x,)})[32, "cbrt"]
            # Discard the bottom 32 bits on both sides. The input has
            # all those bits zero, the cubed midpoint has its last bit set.
            target = (f.astype(np.uint64) + ONE) << (e+17)
            for name, y in zip(errors, actual, strict=True):
                raw = y.view(np.uint32)
                bad_range = (raw < BASE) | (raw > BASE + ONE)
                s = np.clip(raw, BASE, BASE + ONE).astype(np.uint64) - (BASE - ONE)
                bad = bad_range | (cube_high(2*s-1) >= target) | (cube_high(2*s+1) < target)
                errors[name] += int(np.count_nonzero(bad))
                if name != "std" and np.any(bad):
                    i = int(np.argmax(bad))
                    raise ArithmeticError(f"{name} cbrt({x[i]!r}) = {y[i]!r} outside rounding cell")
            count += len(x)
    return {"normalized_inputs": count, "inexact": errors}


def verify_hypot(native):
    # x = X * 2^-23 in [1,2). Aim for the midpoint m = (2X+1) * 2^-24
    # above x. In units of 2^-35 the other leg is between 2^23 and
    # 2^24, and (m^2 - x^2) * 2^70 = (4X+1) * 2^22 exactly.
    errors = {"scalar": 0, "std": 0, "array": 0, "double_rounding": 0}
    count = ties = 0
    block = 1 << 18
    for start in range(0, ONE, block):
        f = np.arange(start, start+block, dtype=np.uint32)
        x = (f + np.uint32(BASE)).view(np.float32)
        threshold = (4 * (f.astype(np.int64) + ONE) + 1) << 22
        center = np.sqrt(threshold).astype(np.float32)
        # Include both neighbors. At 2^24 the upper gap doubles.
        units = np.stack((np.nextafter(center, np.float32(0)), center,
                          np.nextafter(center, np.float32(np.inf))))
        y = np.ldexp(units, -35).ravel()
        delta = units.astype(np.int64)**2 - threshold
        # The maximum change is far less than the gap to the next
        # midpoint, so the only possible results are x and nextafter(x).
        up = (delta > 0) | ((delta == 0) & (f % 2 == 1))
        expected = (np.uint32(BASE) + f + up).ravel().view(np.float32)
        a = np.tile(x, len(units))
        actual = evaluate(native, {(32, "hypot"): (a, y)})[32, "hypot"]
        naive = np.sqrt(a.astype(np.float64)**2 + y.astype(np.float64)**2).astype(np.float32)
        for name, values in zip(errors, (*actual, naive), strict=True):
            bad = values != expected
            errors[name] += int(np.count_nonzero(bad))
            if name in ("scalar", "array") and np.any(bad):
                i = int(np.argmax(bad))
                raise ArithmeticError(f"{name} hypot({a[i]!r}, {y[i]!r}) = {values[i]!r}, expected {expected[i]!r}")
        count += len(y)
        ties += int(np.count_nonzero(delta == 0))
    return {"pairs": count, "ties": ties, "inexact": errors}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", required=True, type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    result = {"cbrt": verify_cbrt(args.native), "hypot": verify_hypot(args.native)}
    print(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
