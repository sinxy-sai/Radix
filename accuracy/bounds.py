"""Analytic error budgets for the binary64 kernels (docs/rounding-bounds.md).

MPFR encloses the transcendental constants. All subsequent inequalities use
exact rationals. No point sampling or native execution enters these bounds.
"""

from math import factorial
from pathlib import Path
import re

import gmpy2 as g

Q = g.mpq
U = Q(1, 2**53)
HALF = Q(1, 2)
SRC = Path(__file__).resolve().parents[1] / "src"
HEX = r"-?0x[0-9a-f.]+p[+-]?\d+"


def require(condition, what):
    if not condition:
        raise ValueError(f"unproved bound: {what}")


def gamma(n):
    return n * U / (1 - n * U)


def words(text):
    return [Q(float.fromhex(token)) for token in re.findall(HEX, text)]


def constant(text, name):
    return words(text.split(f" {name} = ", 1)[1].split(";", 1)[0])[0]


def array(text, name):
    return words(text.split(f" {name}[] {{", 1)[1].split("}", 1)[0])


def enclose(fn):
    bounds = []
    for mode in (g.RoundDown, g.RoundUp):
        with g.context(precision=256, round=mode):
            bounds.append(Q(fn()))
    return bounds


def distance(pair, value):
    return max(abs(x - value) for x in pair)


def log_cells(header):
    packed, low = array(header, "log_packed"), array(header, "log_lo")
    h2, l2 = constant(header, "ln2_hi"), constant(header, "ln2_lo")
    require(len(packed) == len(low) == 256, "log table size")
    require(packed[-2] == packed[-1] and low[-2] == low[-1], "direct interval")
    require((h2, l2) == (packed[-1] - 128, low[-1]) and HALF < h2 < 1, "ln2 split")
    # For |k| >= 2, lower bound |base| by (|k|-1)*h2. The worst
    # residual/base and (|k|+1)/base occur at |k|=2.
    radius = Q(3, 512)
    for i, (entry, tail) in enumerate(zip(packed, low)):
        j = int(entry)
        head = entry - j
        require(128 <= j <= 256 and entry <= 256 and 0 <= head <= h2, f"packing {i}")
        require((head * 2**36).denominator == 1, f"head grid {i}")
        truth = [-x for x in enclose(lambda: g.log(g.mpfr(j) / 256))]
        require(distance(truth, head) <= Q(1, 2**37) and abs(tail) <= Q(1, 2**37), f"head {i}")
        require(distance(truth, head + tail) <= U / 2**37, f"tail {i}")
        edges = 256+i, 257+i
        r = max(abs(Q(j * m, 256**2) - 1) for m in edges)
        require(r <= radius < Q(1, 128), f"exact remainder {i}")
        for k in (-1, 0, 1, 2):
            base = abs(k * h2 + head) if k != 2 else h2
            if not base:
                require(k * l2 + tail == 0 and (k, j) in ((0, 256), (-1, 128)), "unit center")
                continue
            extra = Q(abs(k)+1, 2**37)
            lower = base - r / (1-r) - extra * (1+U)
            require(base >= r and 5*lower >= base and 4*lower >= r, f"dominance {i}, {k}")
            require(lower >= 2**25 * extra, f"table correction {i}, {k}")
    return radius


def log_bounds(src=SRC):
    backend = src / "backend"
    r = log_cells((backend / "log_tables.hpp").read_text(encoding="utf-8"))
    coeffs = array((backend / "minimax.hpp").read_text(encoding="utf-8"), "log_tail")
    require(len(coeffs) == 8, "log degree")
    # Bound the quantized polynomial against the convergent Taylor series.
    a = sum(abs(c) * r**i for i, c in enumerate(coeffs))
    d = sum(abs(c - Q((-1)**i, i+3)) * r**i for i, c in enumerate(coeffs))
    d += r**8 / (11*(1-r))
    extra = Q(1, 2**25)
    require(extra*(1+U) + 2*r/(1-r) + 9*U < Q(1, 50), "first sum near log")
    require(Q(98, 100) - 2*r*(1+U) - 10*U > Q(96, 100), "second sum near log")
    low = 4*r*r*a*(1+gamma(16)) + extra*(1+gamma(2)) + 2*r*U + 19*U
    require(low*(1+gamma(6)) < Q(1, 100), "last FastTwoSum")
    beta = (4*r*r*(d + gamma(16)*a) + (U + gamma(2))*extra + gamma(6)*low)
    # Change of base. Read each binary64 word from the actual kernels.
    kernel = (backend / "log_kernel.hpp").read_text(encoding="utf-8")
    inv2 = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    inv10, low2, low10 = words(kernel.split("const V hi{two ?", 1)[1].split("if constexpr", 1)[0])
    for n, hi, lo in ((2, inv2, low2), (10, inv10, low10)):
        truth = [1/x for x in enclose(lambda: g.log(g.mpfr(n)))]
        require(abs(lo) <= 2*U*hi and distance(truth, hi+lo) <= 2*U**2*hi, f"1/log({n})")
    converted = beta + 100*U**2
    # |log(1+x)| >= 2^-9 outside the direct interval. Account for
    # subnormal corrections as well as relative rounding errors.
    shifted = (beta + 4*U**2)*(1 + 1024*U) + 512*(32*U**2 + Q(1, 2**1074))
    errors = {"log": beta, "log2/log10": converted, "log1p": shifted}
    for name, value in errors.items():
        require(value < U/100, name)
    return {name: HALF + value/U for name, value in errors.items()}


def series_coefficients(source):
    # Check the rational literals before allowing one rounding per coefficient.
    sin = [Q((-1)**i, factorial(2*i+1)) for i in range(5)]
    cos = [Q((-1)**i, factorial(2*i)) for i in range(5)]
    tan = [Q(1)]
    for i in range(1, 5):
        tan.append(sin[i] - sum(tan[j]*cos[i-j] for j in range(i)))
    series = {"sin": sin, "cos": cos, "tan": tan,
              "atan": [Q((-1)**i, 2*i+1) for i in range(5)]}
    for name, coefficients in series.items():
        row = source.split(f"Op::{name}) return {{", 1)[1].split("}", 1)[0]
        values = []
        for literal in row.split(","):
            parts = literal.replace(" ", "").split("/")
            values.append(Q(parts[0].rstrip(".")) / int(parts[1]) if len(parts) == 2 else Q(float(literal)))
        require(values == coefficients[1:], f"{name} coefficients")
    return series


def small_bound(series):
    tiny = Q(1, 2**27)
    require(max(tiny**2/2, tiny**2/(3*(1-tiny**2/2)**2)) < U/2, "tiny identity")
    x = Q(1, 128)
    # sin(x)/x - P(x)*cos(x) has its first five coefficients zero.
    tan_tail = Q(1, factorial(11)) + sum(abs(c)/factorial(10-2*i)
                                          for i, c in enumerate(series["tan"]))
    tail = max(Q(1, 11), tan_tail/(1-x*x/2))
    terms = max(sum(abs(c)*x**(2*i) for i, c in enumerate(row) if i)
                for row in series.values())
    require(terms*(1+gamma(16)) < Q(1, 200), "small FastTwoSum")
    return (x**10*tail + gamma(16)*terms) / Q(99, 100)


def angle_reduction(kernel):
    pi = enclose(g.const_pi)
    inv = constant(kernel, "two_over_pi")
    require(distance([2/x for x in pi], inv) <= U*inv, "2/pi")
    a, minus_b, c = words(kernel.split("const V first = x -", 1)[1].split("}", 1)[0])
    b = -minus_b
    require(1 < a < 2 and 0 < b < Q(1, 2**33) and 0 < c < Q(1, 2**68), "angle split")
    require(a.numerator.bit_length() <= 31 and b.numerator.bit_length() <= 32,
            "exact products")
    split_error = distance([x/2 for x in pi], a+b+c)
    step = HALF + U*2**21
    nmax = 4096 * 512 / pi[0] + step
    require(nmax < 667545 and 667544 < 2**20, "index range")
    bound = pi[1]/1024 + Q(1, 2**38)
    require(pi[1]*step/512 + 4096*(b+c+split_error) < Q(1, 256), "Sterbenz")
    last = 4096*c
    require((pi[1]*step/512 + 4096*(c+split_error))*(1+U) < bound, "middle sum")
    # For accepted remainders the middle sum dominates the last term.
    error = 4096*split_error + U*last + U*(2*U*bound + last*(1+U))
    require((pi[1]*step/512 + error)*(1+U) < bound, "angle radius")
    require(error*2**27 < Q(1, 2**79), "angle residual")
    return bound


def rotation_table(header, radius):
    table = words(header)
    require(len(table) == 4*512, "rotation size")
    for i in range(512):
        sh, sl, ch, cl = table[4*i:4*i+4]
        k = min(i, 512-i)
        if k in (0, 256):
            s, c = (0, 1) if k == 0 else (1, 0)
            require((sh, sl, ch, cl) == (s, 0, c, 0), f"axis {i}")
            continue
        angles = enclose(lambda: g.const_pi()*k/512)
        # sin increases and cos decreases in the first quadrant.
        s = [enclose(lambda: g.sin(g.mpfr(x)))[j] for j, x in enumerate(angles)]
        c = [enclose(lambda: g.cos(g.mpfr(x)))[1-j] for j, x in enumerate(angles)]
        if i > 256:
            c = [-v for v in c]
        for truth, h, l, other in ((s, sh, sl, ch), (c, ch, cl, sh)):
            require(abs(l) <= 2*U*abs(h), f"low word {i}")
            require(distance(truth, h+l) <= 2*U**2*abs(h), f"angle table {i}")
            require(2*abs(other)*radius < abs(h), f"rotation dominance {i}")


def trig_bounds(src=SRC):
    source = (src / "elementary/scalar_trig.hpp").read_text(encoding="utf-8")
    series = series_coefficients(source)
    radius = angle_reduction((src / "backend/trig_kernel.hpp").read_text(encoding="utf-8"))
    rotation_table((src / "backend/circular_table.hpp").read_text(encoding="utf-8"), radius)
    t = Q(1, 320)
    require(radius < t, "Taylor radius")
    # ds is measured relative to |t|, dc in absolute units.
    a = sum(abs(c)*t**(2*i) for i, c in enumerate(series["sin"][:4]) if i) + 2*U
    b = sum(abs(c)*t**(2*i) for i, c in enumerate(series["cos"]) if i)
    s = t**8/factorial(9) + U*(Q(101, 100)*t)**2 + gamma(14)*a
    c = t**10/factorial(10) + Q(202, 100)*U*t*t + gamma(14)*b
    error = max(s, c) + Q(1, 2**79)
    mag = max(a, b)*(1+gamma(14))
    require(mag < Q(1, 10000), "correction size")
    # B = |Sh| + |Ch*t|. The linear part has magnitude >= B/3.
    correction = (mag + 6*U)*(1+gamma(6))
    require((Q(1, 3) - 4*U - correction)*(1-U) >= Q(32, 100), "rotation FastTwoSum")
    rotation = (error + 2*U*mag + 16*U**2 + gamma(6)*(mag + 6*U)) / Q(32, 100)
    tangent = 2*rotation*(1+10*U)/(1-2*rotation) + 300*U**2
    bounds = {"small": small_bound(series), "rotation": rotation, "tangent": tangent}
    return check_margins(source, bounds)


def check_margins(source, bounds):
    margins = {}
    for name, value in bounds.items():
        margin = HALF - constant(source, name + "_limit")*2**52
        require(0 < value < margin*U and margin < HALF, f"{name} midpoint margin")
        margins[name] = margin
    return {name: (value/U, margins[name]) for name, value in bounds.items()}


def upper(value):
    # Also round the printed decimal bounds outwards.
    return f"0.{int(-((-value * 10**12) // 1)):012d}"


if __name__ == "__main__":
    for name, bound in log_bounds().items():
        print(f"{name:12} final error <= {upper(bound)} ULP")
    for name, (error, margin) in trig_bounds().items():
        print(f"{name:12} pre-rounding error / (u*|hi|) <= {upper(error)} < {margin}")
