"""Offline MPFR Remez exchange for smooth one-variable remainders."""

import gmpy2 as g


def evaluate(coefficients, x):
    value = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        value = c + x * value
    return value


def _differences(nodes, values):
    d = list(values)
    for k in range(1, len(nodes)):
        for i in reversed(range(k, len(nodes))):
            d[i] = (d[i] - d[i-1]) / (nodes[i] - nodes[i-k])
    return d


def _alternant(fn, nodes):
    # Choose E so the highest divided difference of f(x_i) - (-1)^i E
    # vanishes. The remaining interpolant has degree len(nodes) - 2.
    values = _differences(nodes, map(fn, nodes))
    signs = _differences(nodes, (g.mpfr((-1)**i) for i in range(len(nodes))))
    error = values[-1] / signs[-1]
    coeff = [v - error * s for v, s in zip(values[:-1], signs[:-1])]
    poly = [coeff[-1]]
    for i in reversed(range(len(coeff) - 1)):
        poly = [a - nodes[i] * b for a, b in zip([coeff[i], *poly], [*poly, 0])]
    return poly


def _peak(fn, left, right, sign):
    """Locate one signed error extremum by golden section search."""
    ratio = (g.sqrt(5) - 1) / 2
    a, b = right - ratio * (right - left), left + ratio * (right - left)
    fa, fb = sign * fn(a), sign * fn(b)
    for _ in range(64):
        if fa < fb:
            left, a, fa = a, b, fb
            b = left + ratio * (right - left)
            fb = sign * fn(b)
        else:
            right, b, fb = b, a, fa
            a = right - ratio * (right - left)
            fa = sign * fn(a)
    return a if fa > fb else b


def remez(fn, lower, upper, count):
    """Return ascending coefficients and alternating extrema in the active MPFR context.

    These remainders have one error extremum per lobe and include the endpoints.
    Check the exchange independently on a dense grid before using a new function.
    """
    if count < 2 or not lower < upper:
        raise ValueError("invalid coefficient count or interval")
    nodes = [lower + (upper - lower) * (1 - g.cos(g.const_pi() * i / count)) / 2
             for i in range(count + 1)]
    # Avoid a tiny nonzero cos(pi/2) in remainders with a removable singularity.
    if count % 2 == 0:
        nodes[count // 2] = (lower + upper) / 2
    for _ in range(12):
        poly = _alternant(fn, nodes)

        def error(x):
            return fn(x) - evaluate(poly, x)

        sign = g.sign(error(nodes[0]))
        extrema = [nodes[0]]
        for i in range(1, count):
            left = (nodes[i-1] + nodes[i]) / 2
            right = (nodes[i] + nodes[i+1]) / 2
            extrema.append(_peak(error, left, right, sign * (-1)**i))
        extrema.append(nodes[-1])
        peaks = [sign * (-1)**i * error(x) for i, x in enumerate(extrema)]
        if min(peaks) <= 0:
            raise ArithmeticError("Remez error lost alternation")
        if max(peaks) - min(peaks) <= max(peaks) * g.exp2(-44):
            return poly, extrema
        nodes = extrema
    raise ArithmeticError("Remez exchange did not converge")
