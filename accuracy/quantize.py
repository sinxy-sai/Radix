"""Discrete refinement of Remez tails on the binary64 coefficient grid."""

import math

import gmpy2 as g

if __package__:
    from .remez import evaluate
else:
    from remez import evaluate


def _coordinate(residual, column):
    """Find the real shift minimizing max |residual - shift*column|.

    Flip negative rows so each signed error decreases with the shift. The
    upper and negated lower envelopes intersect at the minimizer. Intersect
    the two active lines, then check for a new active constraint.
    """
    rows = [(abs(a), e if a > 0 else -e) for a, e in zip(column, residual) if a]
    shift = g.mpfr(0)
    for _ in range(32):
        errors = [b - a * shift for a, b in rows]
        upper = max(range(len(rows)), key=errors.__getitem__)
        lower = min(range(len(rows)), key=errors.__getitem__)
        a, b = rows[upper]
        c, d = rows[lower]
        candidate = (b + d) / (a + c)
        if candidate == shift:
            return shift
        shift = candidate
    raise ArithmeticError("coefficient refinement did not converge")


def quantize(fn, lo, hi, poly, intervals=256):
    """Reduce the peak error of x^3 P(x) after storing P in binary64.

    Coordinate descent on a Chebyshev grid is a local search, not a
    certificate of optimality. Validate on a separate uniform grid.
    """
    if intervals < 2 or not lo < hi:
        raise ValueError("invalid grid size or interval")
    nodes = [lo + (hi - lo) * (1 - g.cos(g.const_pi() * i / intervals)) / 2
             for i in range(intervals + 1)]
    if intervals % 2 == 0:
        nodes[intervals // 2] = (lo + hi) / 2
    coefficients = list(map(float, poly))
    columns = [[x**(k + 3) for x in nodes] for k in range(len(poly))]
    residual = [x**3 * (fn(x) - evaluate(coefficients, x)) for x in nodes]
    peak = max(map(abs, residual))
    for _ in range(4):
        previous = peak
        for k, column in enumerate(columns):
            old = g.mpfr(coefficients[k])
            best = old + _coordinate(residual, column)
            nearest = float(best)
            other = math.nextafter(nearest, math.inf if nearest < best else -math.inf)
            for value in (nearest, other):
                change = g.mpfr(value) - old
                if not change:
                    continue
                errors = [e - a * change for e, a in zip(residual, column)]
                size = max(map(abs, errors))
                if size < peak:
                    peak, residual, coefficients[k] = size, errors, value
                    old = g.mpfr(value)
        if peak == previous:
            break
    return coefficients
