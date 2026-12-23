"""Compare equal-degree approximations with python -m accuracy.compare_polynomials."""

import math

import gmpy2 as g

from .generate_tables import approximations
from .quantize import quantize
from .remez import evaluate, remez


def taylor(name, count):
    """Coefficients for the same remainders used by the native kernels."""
    one = g.mpfr(1)
    term = {
        "sin_tail": lambda k: (-1)**k * one / math.factorial(2*k + 1),
        "cos_tail": lambda k: (-1)**k * one / math.factorial(2*k),
        "atan_tail": lambda k: (-1)**k * one / (2*k + 1),
        "asin_tail": lambda k: one * math.comb(2*k, k) / (4**k * (2*k + 1)),
        "exp_tail": lambda k: one / math.factorial(k),
        "log_tail": lambda k: (-1)**(k + 1) * one / k,
    }[name]
    return [term(k) for k in range(3, count + 3)]


def compare(name, fn, lo, hi, count, intervals=4096):
    # Measure the approximation and coefficient quantization separately.
    # Evaluate both sets of coefficients before and after binary64 conversion.
    # Polynomial arithmetic stays at MPFR precision throughout.
    poly, _ = remez(fn, lo, hi, count)
    series = taylor(name, count)
    rounded = list(map(float, poly))
    refined = quantize(fn, lo, hi, poly)
    candidates = (series, poly, list(map(float, series)), rounded)
    peaks = [g.mpfr(0)] * len(candidates)
    plain_peak = tuned_peak = g.mpfr(0)
    for i in range(intervals + 1):
        x = lo + (hi - lo) * i / intervals
        target = fn(x)
        errors = [abs(evaluate(c, x) - target) for c in candidates]
        peaks = list(map(max, peaks, errors))
        weight = abs(x)**3
        plain_peak = max(plain_peak, weight * errors[-1])
        tuned_peak = max(tuned_peak, weight * abs(evaluate(refined, x) - target))
    return [*peaks, plain_peak, tuned_peak]


def main():
    print("Absolute tail errors on 4097 grid points (MPFR, 256 bits)")
    print("Last two columns include the x^3 factor before and after binary64 refinement.")
    print("tail        degree   Taylor256    Remez256    Taylor64     Remez64     x^3 plain   x^3 tuned")
    with g.context(precision=256, round=g.RoundToNearest):
        for spec in approximations():
            errors = compare(*spec)
            print(f"{spec[0]:12}{spec[-1]-1:5d}", *(f"{float(e):11.3e}" for e in errors))


if __name__ == "__main__":
    main()
