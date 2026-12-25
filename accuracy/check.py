"""Independent MPFR validation for the compiled Radix Python extension."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import operator
from pathlib import Path
import struct

import gmpy2 as g
import numpy as np


def ulps(a: float, b: float, bits: int) -> int:
    """Count representable steps. Treat signed zeros as one point."""
    def ordered(x):
        magnitude = int.from_bytes(struct.pack(">f" if bits == 32 else ">d", abs(x)), "big")
        return -magnitude if x < 0 else magnitude

    return abs(ordered(a) - ordered(b))


# Sample acceptance limits in representable steps, not global error bounds.
LIMITS = {
    "constants": 0, "abs": 0, "trunc": 0, "floor": 0, "ceil": 0, "round": 0,
    "add": 0, "subtract": 0, "multiply": 0, "multiply_add": 0, "divide": 0, "fmod": 0, "sqrt": 0,
    "exp": 1, "expm1": 1, "exp2": 1, "log": 1, "log1p": 1, "log2": 1, "log10": 1,
    "pow": 1, "sin": 1, "cos": 1, "tan": 1, "asin": 1, "acos": 1, "atan": 1, "atan2": 1,
}


@dataclass
class Errors:
    name: str
    bits: int
    count: int = 0
    finite: int = 0
    failures: int = 0
    max_ulp: int = 0
    max_abs: float = 0.0
    mean_abs: float = 0.0
    max_rel: float = 0.0
    worst_ulp_case: str = ""
    first_failure: str = ""

    def observe(self, actual, ref, case):
        """Compare signs and classes first, then measure finite results."""
        x = float(actual)
        with g.ieee(self.bits):
            target = float(+ref)
        self.count += 1
        if not math.isfinite(x) or not math.isfinite(target):
            passed = x == target or (math.isnan(x) and math.isnan(target))
        else:
            self.finite += 1
            distance = ulps(x, target, self.bits)
            if distance > self.max_ulp or not self.worst_ulp_case:
                self.max_ulp, self.worst_ulp_case = distance, case
            diff = abs(g.mpfr(x) - ref)
            absolute = float(diff)
            self.max_abs = max(self.max_abs, absolute)
            self.mean_abs += (absolute - self.mean_abs) / self.finite
            if ref:
                self.max_rel = max(self.max_rel, float(diff / abs(ref)))
            passed = distance <= LIMITS[self.name]
            if target == 0:
                passed = x == 0 and math.copysign(1, x) == math.copysign(1, target)
        if not passed:
            self.failures += 1
            self.first_failure = self.first_failure or f"{case}: got {x}, target {target}"


def constants(stats, dtype):
    from radix import core

    values = core.constants(dtype)
    refs = dict(pi=g.const_pi(), tau=2 * g.const_pi(), e=g.exp(1), ln2=g.log(2), sqrt2=g.sqrt(2))
    for name, ref in refs.items():
        stats.observe(getattr(values, name), ref, name)


def integral(fn, x):
    # gmpy2 returns an integer here, so restore the sign of a zero result.
    if not g.is_finite(x):
        return x
    return g.copy_sign(g.mpfr(fn(x)), x)


def multiply_add(x, y, z, *, bits):
    # The fused traversal preserves *two* roundings, including at underflow.
    with g.ieee(bits):
        return g.add(g.mul(x, y), z)


REFERENCES = {
    "multiply_add": multiply_add,
    "abs": abs, "floor": lambda x: integral(g.floor, x), "ceil": lambda x: integral(g.ceil, x),
    "trunc": lambda x: integral(g.trunc, x), "round": g.round_away,
    "add": g.add, "subtract": g.sub, "multiply": g.mul, "divide": g.div, "fmod": g.fmod,
    "sqrt": g.sqrt, "exp": g.exp, "expm1": g.expm1, "exp2": g.exp2,
    "log": g.log, "log1p": g.log1p, "log2": g.log2, "log10": g.log10, "pow": operator.pow,
    "sin": g.sin, "cos": g.cos, "tan": g.tan, "asin": g.asin, "acos": g.acos,
    "atan": g.atan, "atan2": g.atan2,
}


def check_case(stats, *args):
    # Native benchmarks reuse the sample and reference generators without
    # requiring the matching Python extension to be installed.
    from radix import arithmetic, elementary

    module = arithmetic if stats.name in arithmetic.__all__ else elementary
    out = getattr(module, stats.name)(*args)
    ref = REFERENCES[stats.name]
    precision = {"bits": stats.bits} if stats.name == "multiply_add" else {}
    for actual, *values in zip(out, *args, strict=True):
        inputs = [float(x) for x in values]
        expected = ref(*(g.mpfr(x) for x in inputs), **precision)
        stats.observe(actual, expected, ", ".join(x.hex() for x in inputs))


def neighbors(values, dtype):
    a = np.asarray(values, dtype=dtype)
    return np.concatenate([np.nextafter(a, dtype(-np.inf)), a, np.nextafter(a, dtype(np.inf))])


def cases(dtype, rng, samples):
    """Mix broad exponent coverage with deterministic neighborhoods of difficult inputs."""
    info = np.finfo(dtype)
    high, uint = (0x7F800000, np.uint32) if dtype == np.float32 else (0x7FF0000000000000, np.uint64)

    def random_bits():
        values = rng.integers(0, high, size=samples, dtype=uint).view(dtype)
        return np.copysign(values, rng.standard_normal(samples).astype(dtype))

    x, y = random_bits(), random_bits()
    edge = np.array([-np.inf, -info.max, -2, -1, -info.smallest_subnormal, -0., 0.,
                     info.smallest_subnormal, info.tiny, .5, 1, 2, info.max, np.inf, np.nan], dtype)
    nearby = neighbors([-2.5, -1.5, -1, -.5, 0, .5, 1, 1.5, 2.5, 2**info.nmant], dtype)
    for name in ("abs", "floor", "ceil", "round", "trunc"):
        yield name, np.concatenate([edge, nearby, x])
    a, b = np.repeat(edge, len(edge)), np.tile(edge, len(edge))
    for name in ("add", "subtract", "multiply", "divide", "fmod", "atan2"):
        yield name, np.concatenate([a, x]), np.concatenate([b, y])

    # Reuse existing draws so the other reference sets keep their seeds.
    yield "multiply_add", np.concatenate([a, x]), np.concatenate([b, y]), np.concatenate([np.roll(a, 1), x[::-1]])

    powers = np.ldexp(dtype(1), np.arange(info.minexp, info.maxexp))
    for name in ("sqrt", "log", "log2", "log10"):
        yield name, np.concatenate([edge, nearby, neighbors(powers, dtype), np.abs(x)])
    yield "log1p", np.concatenate([edge, nearby, x, rng.uniform(-1, 1, samples).astype(dtype)])
    low, high_exp = info.minexp - info.nmant - 1, info.maxexp
    for name in ("exp", "expm1", "exp2"):
        scale = 1 if name == "exp2" else math.log(2)
        bounds = neighbors([low * scale, info.minexp * scale, high_exp * scale], dtype)
        values = rng.uniform(low * scale, high_exp * scale, samples).astype(dtype)
        yield name, np.concatenate([edge, nearby, bounds, values])

    # Sensitive powers, including odd/even transitions and cancellation in log(x).
    bases = neighbors([1], dtype)
    exponents = np.array([1 / info.eps, -1 / info.eps, 128 / info.eps,
                          2**(info.nmant + 1) - 1, 2**(info.nmant + 1)], dtype)
    bases = np.concatenate([bases, -bases])
    yield ("pow", np.concatenate([a, np.repeat(bases, len(exponents)),
                                  rng.uniform(.01, 10, samples).astype(dtype)]),
           np.concatenate([b, np.tile(exponents, len(bases)),
                           rng.uniform(-high_exp / 2, high_exp / 2, samples).astype(dtype)]))

    angles = neighbors([k * math.pi / 2 for k in range(-32, 33)] + [2**20, -(2**20)], dtype)
    for name in ("sin", "cos", "tan", "atan"):
        yield name, np.concatenate([edge, x, nearby, angles, rng.uniform(-100, 100, samples).astype(dtype)])
    for name in ("asin", "acos"):
        yield name, np.concatenate([edge, nearby, rng.uniform(-1, 1, samples).astype(dtype)])


def stress_cases(rng, samples):
    """Target double-precision reductions separately from the stable comparison set."""
    x = 1 + np.ldexp(rng.uniform(-1, 1, samples), rng.integers(-52, 0, samples))
    # Approximate exponents only select inputs. All targets still come from MPFR.
    log2_x = np.log2(x)
    powers = [rng.uniform(-1075, 1024, samples) / log2_x]
    for limit in (-1075., 1024.):
        boundary = limit / log2_x
        powers.extend([boundary, np.nextafter(boundary, np.inf), np.nextafter(boundary, -np.inf)])
    other = np.ldexp(rng.uniform(.5, 1, samples), rng.integers(-1022, 1023, samples))
    yield ("pow", np.concatenate([np.tile(x, len(powers)), other]),
           np.concatenate([*powers, rng.uniform(-1, 1, samples)]))
    yield "log", x

    normal = rng.uniform(-(2**20), 2**20, samples)
    large = np.ldexp(rng.uniform(-1, 1, samples), rng.integers(20, 1024, samples))
    poles = rng.integers(0, 2**19, samples) * np.pi / 2
    angles = np.concatenate([normal, large, poles, np.nextafter(poles, -np.inf),
                             np.nextafter(poles, np.inf)])
    for name in ("sin", "cos", "tan"):
        yield name, angles
    for name in ("asin", "acos"):
        yield name, rng.uniform(-1, 1, samples)
    yield "atan", rng.uniform(-2, 2, samples)
    yield "atan2", rng.uniform(-2, 2, samples), rng.uniform(-2, 2, samples)

    # Straddle changes of table index and exponent. Also exercise tiny
    # inputs and regions where the final result loses precision or saturates.
    for name in ("exp", "exp2", "expm1"):
        scale = 1. if name == "exp2" else math.log(2)
        low = -55 if name == "expm1" else -1075
        n = rng.integers(low * 32, 1024 * 32, samples)
        cuts = (n + .5) * (scale / 32)
        tiny = np.ldexp(rng.uniform(-1., 1., samples), rng.integers(-1074, -4, samples))
        edge = rng.uniform(low, low + (3 if name == "expm1" else 53), samples) * scale
        wide = rng.uniform(low, 1024, samples) * scale
        yield name, np.concatenate([neighbors(cuts, np.float64), tiny, edge, wide])


def validate(samples: int, seed: int, stress: bool = False):
    rows = []
    with g.context(precision=256, round=g.RoundToNearest), np.errstate(all="ignore"):
        if stress:
            for name, *args in stress_cases(np.random.default_rng(seed), samples):
                stats = Errors(name, 64)
                check_case(stats, *args)
                rows.append(stats)
            return rows
        for bits, dtype in [(32, np.float32), (64, np.float64)]:
            stats = Errors("constants", bits)
            constants(stats, dtype)
            rows.append(stats)
            rng = np.random.default_rng([seed, bits])
            for name, *args in cases(dtype, rng, samples):
                stats = Errors(name, bits)
                check_case(stats, *args)
                rows.append(stats)
    return rows


def main():
    import radix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096, help="random inputs per sample group and dtype")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--stress", action="store_true",
                        help="run targeted binary64 exponential, log, power and trigonometric checks")
    parser.add_argument("--json", type=Path, help="also write a machine-readable report")
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0:
        parser.error("samples must be positive and seed non-negative")
    rows = validate(args.samples, args.seed, args.stress)
    print(f"Radix {radix.__version__} | {g.mpfr_version()} | precision=256 | seed={args.seed}")
    print("bits function       count   max ULP    max abs    mean abs    max rel    failed")
    for row in rows:
        print(f"{row.bits:>4} {row.name:12} {row.count:7} {row.max_ulp:9} "
              f"{row.max_abs:10.3g} {row.mean_abs:11.3g} {row.max_rel:10.3g} {row.failures:8}")
        if row.first_failure:
            print("  " + row.first_failure)
    if args.json:
        report = dict(radix=radix.__version__, backend=radix.core.backend, fma=radix.core.fma_enabled,
                      mpfr=g.mpfr_version(), precision=256,
                      numpy=np.__version__, seed=args.seed, samples=args.samples, stress=args.stress,
                      limits_ulp=LIMITS, results=[asdict(r) for r in rows])
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(any(r.failures or not r.finite for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
