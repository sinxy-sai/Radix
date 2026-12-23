"""Analytic error budgets for the binary64 kernels (docs/rounding-bounds.md).

MPFR encloses the transcendental constants. All subsequent inequalities use
exact rationals. No point sampling or native execution enters these bounds.
"""

from math import factorial
from pathlib import Path
import re

import gmpy2 as g

if __package__:
    from .generate_tables import refinement_polynomials
else:
    from generate_tables import refinement_polynomials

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
    omitted = max(x**10*tail, x**8/factorial(8))  # shorter sine and cosine series
    return (omitted + gamma(16)*terms) / Q(99, 100)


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


def inverse_bounds(header):
    """Enclose the actual table with directed constants and rational derivatives."""
    worst = Q(0)
    pi = enclose(g.const_pi)
    shifted = words(header.split("acos_values[] {", 1)[1].split("};", 1)[0])
    require(len(shifted) == 4*257, "acos cell count")
    for arc, name, count in ((True, "asin", 257), (False, "atan", 129)):
        table = words(header.split(name + "_cells[] {", 1)[1].split("};", 1)[0])
        require(len(table) == count*13, f"{name} cell count")
        for i in range(count):
            level, cell = divmod(i, 64) if arc else (0, i)
            h = 1 - (1-Q(2*cell+1, 256))/2**level if i else Q(0)
            center, lo, hi, slope, slope_low = table[13*i:13*i+5]
            require(center == h, f"{name} center {i}")
            truth = enclose(lambda: (g.asin if arc else g.atan)(g.mpfr(h)))
            # Every coefficient from degree one on is a rational times f'(h).
            if arc:
                d = [1/x for x in enclose(lambda: g.sqrt(g.mpfr(1-h*h)))]
                for j, sign in enumerate((-1, 1)):
                    a, b = shifted[4*i+2*j:4*i+2*j+2]
                    target = [v + sign*w/2 for v in truth for w in pi]
                    require(abs(b) <= 2*U*abs(a) and distance(target, a+b) <= 2*U**2*abs(a),
                            f"acos split {i}")
                    require(abs(a) > Q(1, 3) and abs(a) > 4*slope/128, "acos linear dominance")
            else:
                d = [1/(1+h*h)]
            for target, a, b in ((truth, lo, hi), (d, slope, slope_low)):
                require(abs(b) <= 2*U*abs(a) and distance(target, a+b) <= 2*U**2*abs(a),
                        f"{name} split {i}")
            require(0 <= lo <= 2*h and 0 < slope <= 3, "inverse magnitude")
            if i:
                require(2*slope/(256*2**level) < lo*(1-Q(1, 2**40)), f"{name} linear dominance {i}")
            c = [Q(0), Q(1)]
            for k in range(19):
                if arc:
                    c.append(((k+1)*(2*k+1)*h*c[-1] + k*k*c[-2])/((1-h*h)*(k+1)*(k+2)))
                else:
                    c.append(-((2*k+2)*h*c[-1] + k*c[-2])/((1+h*h)*(k+2)))
            for j in range(2, 10):
                coeff = table[13*i+j+3]
                require(distance([b*c[j] for b in d], coeff) <= 2*U*abs(coeff), f"{name} c{j} cell {i}")
            # Normalize by q, the input high word. In cell zero |t| = q.
            stretch = 1 + Q(1, 2**40)
            t = stretch / (256*2**level if i else 128)
            ratio = t/(h-Q(1,256*2**level)) * stretch if i else stretch
            terms = max(d)*ratio*sum(abs(c[j])*t**(j-1) for j in range(2, 10))
            growth = 1/(1-h) if arc else Q(3)
            tail = sum(abs(c[j])*t**(j-1) for j in range(10, 21)) + (growth*t)**20/(1-growth*t)
            error = max(d)*ratio*tail + gamma(25)*terms + 2000*U**2
            require(terms < Q(1, 1000), "inverse final FastTwoSum")
            # In the shifted acos cells the center can be much larger than q.
            # Charge its residual and the final low-word sum to the output.
            worst = max(worst, error * ((3 if level else 2) if arc else Q(7, 5)) + 2000*U**2)
    return worst


def fused_reduction(source, radius):
    """For the FMA pass, the residual is deliberately left unnormalized."""
    part = source.split("Pair table_remainder(", 1)[1].split("} else", 1)[0]
    a, b, c = words(part)
    n = 667544
    pi = enclose(g.const_pi)
    err = distance([v/512 for v in pi], a+b+c)
    require(a.numerator.bit_length() + n.bit_length() <= 53, "leading product")
    require(0 < n*b < Q(1, 2**22) and 0 < c, "first-t exact subtraction")
    require(pi[1]*(HALF+2**21*U)/512 + n*(b+c+err) < Q(1, 256), "first subtraction")
    require((pi[1]*(HALF+2**21*U)/512 + n*(c+err))*(1+U) < radius, "FMA radius")
    require(n*c*2**21 < U/4, "FMA low word")
    # One rounding of the error-free product difference and one for the
    # correction, relative to |t| >= 2^-21. Both sums stay normal.
    require(n*err*2**21 + 5*U**2 < Q(1, 2**79), "FMA residual")
    # For the second reduction n can be 0 or +/-1. In the latter case
    # the first subtraction is exact even at the cell edge.
    require(pi[0]*(HALF-4*U)/512 > a/2, "small first subtraction")
    require((pi[1]*(HALF + 512*U)/512 + 4*U)*(1+U) < radius, "large angle radius")


def refinement_bound(src):
    """Relative error budget after recomputing with double-word Taylor series."""
    kernel = (src / "backend/trig_kernel.hpp").read_text(encoding="utf-8")
    a, b, c = map(abs, words(kernel.split("const V first = x -", 1)[1].split("}", 1)[0]))
    pi = enclose(g.const_pi)
    split = distance([x/2 for x in pi], a+b+c)
    require(distance([x/2 for x in pi], Q(float.fromhex("0x1.921fb54442d18p0"))
                     + constant(kernel, "half_pi_low")) < 2*U**2, "half pi")
    # At most 20 significant bits in the multiple. For smaller remainders
    # the fixed-point reducer is used instead, except when n = 0.
    n = 2**20
    reduction = (n*split + U*n*c + U*(2*U + n*c*(1+U))) * 2**12
    require(reduction < Q(1, 2**87), "quadrant subtraction")
    require(reduction/2**12 < Q(1, 2**94), "large angle absolute error")
    fixed = (src / "elementary/reduction.cpp").read_text(encoding="utf-8")
    table = fixed.split("two_over_pi{", 1)[1].split("}", 1)[0]
    limbs = [int(word, 16) for word in re.findall(r"0x[0-9a-f]+", table)]
    integer = sum(word << (32*i) for i, word in enumerate(limbs))
    with g.context(precision=1536, round=g.RoundDown):
        lower = Q(g.const_pi())
    with g.context(precision=1536, round=g.RoundUp):
        upper = Q(g.const_pi())
    require(len(limbs) == 40 and distance([2**1281/upper, 2**1281/lower], integer) < HALF,
            "fixed-point 2/pi")
    # Check the variable window for every possible exponent. Retaining 12
    # words keeps bits point and point+1. The 53-bit multiplier may amplify
    # the discarded tail. For skip=0 there is no truncation.
    kept = int(fixed.split("int retained = ", 1)[1].split(";", 1)[0])
    for exponent in range(1, 1025):
        original = 1280 + 53 - exponent
        skip = max(0, original-kept)//32
        point = original-32*skip
        require(0 <= skip < 40 and 0 < point+1 < (kept//32+2)*32, "quadrant bits")
        require(not skip or 53-point <= -267, "discarded fraction")
    require(Q(1, 2**257)+Q(1, 2**267) < Q(1, 2**256), "total fixed-point error")
    require(4*Q(1, 2**(256-150)) + Q(1, 2**96) + 256*U**2 < Q(1, 2**94),
            "fixed-point reduction")
    require((Q(1, 2**94)+8*U**2)*2**17 + Q(1, 2**78) < Q(1, 2**70),
            "large angle rotation residual")
    table = (src / "backend/refinement.hpp").read_text(encoding="utf-8")
    tails = []
    for name, values in refinement_polynomials():
        pairs = words(table.split(f" {name}_extended[] {{", 1)[1].split("};", 1)[0])
        require(len(pairs) == 2*len(values), name + " Taylor degree")
        for j, value in enumerate(values):
            h, l = pairs[2*j:2*j+2]
            require(abs(l) <= 2*U*abs(h) and abs(value-h-l) <= 2*U**2*abs(h),
                    name + " Taylor coefficient")
        k = len(values) + 1
        if name in ("sin", "cos"):
            tails.append(Q(4, 5)**(2*k) / factorial(2*k + (name == "sin")))
        else:
            # The quotient can be slightly over 1/2 due to a rounded threshold.
            t = Q(501, 1000)
            tails.append(t**(2*k) / ((2*k+1)*(1-t*t)))
    require(max(tails) < Q(1, 2**93), "Taylor remainders")
    # See docs/adaptive-rounding.md for the Horner step, reconstruction
    # and conditioning constants. All comparisons precede the final rounding.
    require(64*U**2 * 2048 < Q(1, 2**87), "accumulated step error")
    return 128*(Q(1, 2**87) + 2**20*U**2 + max(tails))


def trig_bounds(src=SRC):
    source = (src / "elementary/scalar_trig.hpp").read_text(encoding="utf-8")
    series = series_coefficients(source)
    radius = angle_reduction((src / "backend/trig_kernel.hpp").read_text(encoding="utf-8"))
    fused_reduction(source, radius)
    rotation_table((src / "backend/circular_table.hpp").read_text(encoding="utf-8"), radius)
    t = Q(1, 320)
    require(radius < t, "Taylor radius")
    # ds is measured relative to |t|, dc in absolute units.
    a = sum(abs(c)*t**(2*i) for i, c in enumerate(series["sin"][:4]) if i) + 2*U
    b = sum(abs(c)*t**(2*i) for i, c in enumerate(series["cos"][:4]) if i)
    s = t**8/factorial(9) + U*(Q(101, 100)*t)**2 + gamma(14)*a
    c = t**8/factorial(8) + Q(202, 100)*U*t*t + gamma(14)*b
    error = max(s, c) + Q(1, 2**70)
    mag = max(a, b)*(1+gamma(14))
    require(mag < Q(1, 10000), "correction size")
    # B = |Sh| + |Ch*t|. The linear part has magnitude >= B/3.
    correction = (mag + 6*U)*(1+gamma(6))
    require((Q(1, 3) - 4*U - correction)*(1-U) >= Q(32, 100), "rotation FastTwoSum")
    rotation = (error + 2*U*mag + 16*U**2 + gamma(6)*(mag + 6*U)) / Q(32, 100)
    tangent = 2*rotation*(1+10*U)/(1-2*rotation) + 300*U**2
    bounds = {"small": small_bound(series), "rotation": rotation, "tangent": tangent}
    bounds["inverse"] = inverse_bounds((src / "backend/inverse_table.hpp").read_text(encoding="utf-8"))
    bounds["refined"] = refinement_bound(src)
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
