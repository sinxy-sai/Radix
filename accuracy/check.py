"""Independent MPFR validation for the compiled Radix Python extension."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import struct

import gmpy2 as g
import numpy as np

import radix
from radix import core, elementary, linalg, signal


def ulps(a: float, b: float, bits: int) -> int:
    """Count representable steps. Treat signed zeros as one point."""
    def ordered(x):
        magnitude = int.from_bytes(struct.pack(">f" if bits == 32 else ">d", abs(x)), "big")
        return -magnitude if x < 0 else magnitude

    return abs(ordered(a) - ordered(b))


@dataclass
class Errors:
    name: str
    bits: int
    count: int = 0
    failures: int = 0
    max_ulp: int = 0
    max_abs: float = 0.0
    mean_abs: float = 0.0
    max_rel: float = 0.0
    worst_ulp_case: str = ""
    first_failure: str = ""

    def observe(self, actual, ref, case, *, scale=None, steps=1):
        """ULPs use the rounded target. Absolute/relative errors use the MPFR reference."""
        x = float(actual)
        with g.ieee(self.bits):
            target = float(+ref)
        self.count += 1
        if not math.isfinite(x) or not math.isfinite(target):
            self.failures += 1
            self.first_failure = self.first_failure or f"{case}: unexpected nonfinite {x} vs {target}"
            return

        diff = abs(g.mpfr(x) - ref)
        distance = ulps(x, target, self.bits)
        if distance > self.max_ulp or not self.worst_ulp_case:
            self.max_ulp, self.worst_ulp_case = distance, case
        absolute = float(diff)
        self.max_abs = max(self.max_abs, absolute)
        self.mean_abs += (absolute - self.mean_abs) / self.count
        if ref:
            self.max_rel = max(self.max_rel, float(diff / abs(ref)))

        if self.name in ("constants", "sqrt"):
            passed = distance == 0
        elif self.name == "norm":
            passed = distance <= 4
        else:
            info = np.finfo(np.float32 if self.bits == 32 else np.float64)
            # Bound by the scale of the operands, including near-cancellation.
            limit = 8 * steps * float(info.eps) * scale + float(info.smallest_subnormal)
            passed = diff <= limit
            # Retain a second, tight guard for the bounded real reduction cases.
            # A scale-only check is too permissive under severe cancellation.
            if self.name not in ("fft", "ifft"):
                passed = passed and distance <= 2
        if not passed:
            self.failures += 1
            self.first_failure = self.first_failure or f"{case}: got {x}, target {target}, ULP={distance}"


def reference_dot(a, b):
    products = [g.mpfr(float(x)) * g.mpfr(float(y)) for x, y in zip(a, b, strict=True)]
    return g.fsum(products), g.fsum([abs(p) for p in products])


def constants(stats, dtype):
    values = core.constants(dtype)
    refs = dict(pi=g.const_pi(), tau=2 * g.const_pi(), e=g.exp(1), ln2=g.log(2), sqrt2=g.sqrt(2))
    for name, ref in refs.items():
        stats.observe(getattr(values, name), ref, name)


def roots(stats, dtype, rng, samples):
    bits = stats.bits
    high = 0x7F800000 if bits == 32 else 0x7FF0000000000000
    uint = np.uint32 if bits == 32 else np.uint64
    random = rng.integers(0, high, size=samples, dtype=uint).view(dtype)
    info = np.finfo(dtype)
    powers = np.ldexp(dtype(1), np.arange(info.minexp, info.maxexp)).astype(dtype)
    values = np.concatenate([
        np.array([0, info.smallest_subnormal, info.max], dtype=dtype),
        np.nextafter(powers, dtype(0)), powers, np.nextafter(powers, dtype(np.inf)), random,
    ])
    result = elementary.sqrt(values)
    for x, y in zip(values, result, strict=True):
        stats.observe(y, g.sqrt(g.mpfr(float(x))), float(x).hex())

    special = elementary.sqrt(np.array([-0.0, 0.0, -1.0, -np.inf, np.inf, np.nan], dtype=dtype))
    if not (np.array_equal(special[:2], [0, 0]) and np.signbit(special[0])
            and not np.signbit(special[1]) and np.isnan(special[[2, 3, 5]]).all()
            and np.isposinf(special[4])):
        raise ArithmeticError("sqrt special-value contract failed")


def reductions(stats, dtype, rng):
    # Deliberately mix scales and keep cancellation cases reproducible.
    big = 2 ** (np.finfo(dtype).nmant + 3)
    cases = [(np.array([big, 1, -big], dtype=dtype), np.ones(3, dtype=dtype))]
    for n in (1, 3, 17, 33, 129):
        for _ in range(6):
            cases.append(tuple(np.ldexp(rng.uniform(-1, 1, n), rng.integers(-16, 17, n))
                               .astype(dtype) for _ in range(2)))
    for index, (x, y) in enumerate(cases):
        case = f"vector {index}, n={x.size}"
        ref, scale = reference_dot(x, np.ones_like(x))
        stats["sum"].observe(linalg.sum(x), ref, case, scale=scale)
        ref, scale = reference_dot(x, y)
        stats["dot"].observe(linalg.dot(x, y), ref, case, scale=scale)
        stats["matmul"].observe(linalg.matmul(x[None, :], y[:, None])[0, 0], ref, case, scale=scale)
        stats["norm"].observe(linalg.norm(x), g.sqrt(reference_dot(x, x)[0]), case)
    for magnitude in (np.finfo(dtype).tiny, np.finfo(dtype).max / dtype(8)):
        x = np.array([magnitude, magnitude], dtype=dtype)
        stats["norm"].observe(linalg.norm(x), g.sqrt(reference_dot(x, x)[0]), f"norm {magnitude}")

    a = rng.normal(size=(5, 13)).astype(dtype)
    b = rng.normal(size=(13, 37)).astype(dtype)
    out = linalg.matmul(a, b)
    for i, j in np.ndindex(out.shape):
        ref, scale = reference_dot(a[i], b[:, j])
        stats["matmul"].observe(out[i, j], ref, f"matrix {i},{j}", scale=scale)

    kernel = rng.normal(size=(3, 5)).astype(dtype)
    out = signal.correlate2d(a, kernel)
    padded = np.pad(a, ((1, 1), (2, 2)), mode="edge")
    for i, j in np.ndindex(out.shape):
        ref, scale = reference_dot(padded[i:i + 3, j:j + 5].flat, kernel.flat)
        stats["correlate2d"].observe(out[i, j], ref, f"pixel {i},{j}", scale=scale)


def transforms(stats, bits, rng):
    # Direct O(N^2) DFT, independent of the library's bit reversal and butterflies.
    dtype = np.complex64 if bits == 32 else np.complex128
    for n in (1, 2, 4, 8, 16, 32, 64):
        x = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(dtype)
        inputs = [(g.mpfr(float(z.real)), g.mpfr(float(z.imag))) for z in x]
        scale = g.fsum([abs(r) + abs(i) for r, i in inputs])
        roots = [g.sin_cos(2 * g.const_pi() * j / n) for j in range(n)]
        for name, op, sign, divisor in (("fft", signal.fft, -1, 1), ("ifft", signal.ifft, 1, n)):
            result = op(x)
            for k, value in enumerate(result):
                real, imag = [], []
                for j, (a, b) in enumerate(inputs):
                    sine, cosine = roots[(k * j) % n]
                    real.append(a * cosine - sign * b * sine)
                    imag.append(b * cosine + sign * a * sine)
                for part, terms in (("real", real), ("imag", imag)):
                    stats[name].observe(getattr(value, part), g.fsum(terms) / divisor,
                                        f"n={n}, k={k}, {part}", scale=scale / divisor,
                                        steps=2 * max(1, n.bit_length() - 1))


def validate(samples: int, seed: int):
    rows = []
    with g.context(precision=256, round=g.RoundToNearest):
        for bits, dtype in [(32, np.float32), (64, np.float64)]:
            names = ("constants", "sqrt", "sum", "dot", "norm", "matmul", "correlate2d", "fft", "ifft")
            stats = {name: Errors(name, bits) for name in names}
            streams = np.random.SeedSequence([seed, bits]).spawn(3)
            constants(stats["constants"], dtype)
            roots(stats["sqrt"], dtype, np.random.default_rng(streams[0]), samples)
            reductions(stats, dtype, np.random.default_rng(streams[1]))
            transforms(stats, bits, np.random.default_rng(streams[2]))
            rows.extend(stats.values())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096, help="extra random sqrt inputs per dtype")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", type=Path, help="also write a machine-readable report")
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0:
        parser.error("samples must be positive and seed non-negative")
    rows = validate(args.samples, args.seed)
    print(f"Radix {radix.__version__} | {g.mpfr_version()} | precision=256 | seed={args.seed}")
    print("bits function       count   max ULP    max abs    mean abs    max rel    failed")
    for row in rows:
        print(f"{row.bits:>4} {row.name:12} {row.count:7} {row.max_ulp:9} "
              f"{row.max_abs:10.3g} {row.mean_abs:11.3g} {row.max_rel:10.3g} {row.failures:8}")
        if row.first_failure:
            print("  " + row.first_failure)
    if args.json:
        report = dict(radix=radix.__version__, mpfr=g.mpfr_version(), precision=256,
                      numpy=np.__version__, seed=args.seed, samples=args.samples,
                      results=[asdict(r) for r in rows])
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(any(r.failures or not r.count for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
