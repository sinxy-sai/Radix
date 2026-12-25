"""Analytic error budgets for the floating-point kernels (docs/rounding-bounds.md).

MPFR encloses the transcendental constants. All subsequent inequalities use
exact rationals. No point sampling or native execution enters these bounds.
"""

from math import comb, factorial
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


def log_bounds(src=SRC, far=False):
    backend = src / "elementary/kernels"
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
    # A far high word >= 1/8 implies |ln x| >= 0.124. The
    # unconverted natural logarithm selects the guard for both bases.
    cubic = r**3 / Q(124, 1000) if far else 4*r*r
    low = cubic*a*(1+gamma(16)) + extra*(1+gamma(2)) + 2*r*U + 19*U
    require(low*(1+gamma(6)) < Q(1, 100), "last FastTwoSum")
    beta = (cubic*(d + gamma(16)*a) + (U + gamma(2))*extra + gamma(6)*low)
    # Change of base. Read each binary64 word from the actual kernels.
    kernel = (backend / "log_kernel.hpp").read_text(encoding="utf-8")
    inv2 = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    inv10, low2, low10 = words(kernel.split("const V hi{two ?", 1)[1].split("const V p =", 1)[0])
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
    require(len(shifted) == 4*385, "acos cell count")
    quadrants = words(header.split("atan_values[] {", 1)[1].split("};", 1)[0])
    require(len(quadrants) == 8*129, "atan cell count")
    for arc, name, count in ((True, "asin", 385), (False, "atan", 129)):
        table = words(header.split(name + "_cells[] {", 1)[1].split("};", 1)[0])
        require(len(table) == count*13, f"{name} cell count")
        for i in range(count):
            level, cell = divmod(i, 64) if arc else (0, i)
            # Keep the original bounds for the first 257 cells. Only the
            # additional short-acos range needs a larger slope and scale.
            scale = 6 if i > 256 else 3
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
                    require(Q(1, scale if level else 2) < abs(a) < 4 and abs(a) > 4*slope/(128*2**level),
                            "acos linear dominance")
            else:
                d = [1/(1+h*h)]
                for j, units in enumerate((0, -1, -2, 1)):
                    a, b = quadrants[8*i+2*j:8*i+2*j+2]
                    target = [v + units*w/2 for v in truth for w in pi]
                    require(abs(b) <= 2*U*abs(a) and distance(target, a+b) <= 2*U**2*abs(a),
                            f"atan shifted split {i},{j}")
                    if j:
                        require(abs(a) > Q(3,4), "atan shifted dominance")
            for target, a, b in ((truth, lo, hi), (d, slope, slope_low)):
                require(abs(b) <= 2*U*abs(a) and distance(target, a+b) <= 2*U**2*abs(a),
                        f"{name} split {i}")
            require(0 <= lo <= 2*h and 0 < slope <= scale, "inverse magnitude")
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
            factor = (scale if level else 2) if arc else Q(7, 5)
            worst = max(worst, error * factor + 2000*U**2)
    return worst


def fused_reduction(source, radius):
    """For the FMA pass, the residual is deliberately left unnormalized."""
    part = source.split("Pair table_remainder(", 1)[1].split("} else", 1)[0]
    a, b = words(part)
    pi = enclose(g.const_pi)
    err = distance([v/512 for v in pi], a+b)
    require((a*2**57).denominator == 1, "FMA cell grid")
    for xmax, minimum in ((4096, 27), (2**20, 18)):
        step = HALF + 2**29*U
        n = xmax*512/pi[0] + step
        require(n*b*2**minimum < HALF, "first-t exact subtraction")
        require(pi[1]*step/512 + n*(b+err) < Q(1, 256), "FMA first difference")
        require((pi[1]*step/512 + n*err)*(1+U) < radius, "FMA radius")
        require(n*err*2**minimum + 5*U**2 < Q(1, 2**70), "FMA residual")
    # A nonzero rounded index implies x >= 2^-9 even at the cell edge.
    require(pi[0]*(HALF-4*U)/512 > Q(1, 512), "small first subtraction")



def refinement_bound(src):
    """Relative error budget after recomputing with double-word Taylor series."""
    kernel = (src / "elementary/kernels/trig_kernel.hpp").read_text(encoding="utf-8")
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
    for exponent in range(21, 1025):
        original = 1280+53-exponent-8
        skip = (original-176)//64
        point = original-64*skip
        require(0 <= skip <= 17 and 176 <= point <= 239, "64-bit window")
        require(0 <= point-128 and point+10 <= 256, "table fraction bits")
    frac = Q(1, 2**123)+Q(1, 2**249)+Q(1, 2**96)+128*U**2
    require((frac*pi[1]/512+128*U**2)*2**27 < Q(1, 2**70), "table fraction error")
    table = (src / "elementary/kernels/refinement.hpp").read_text(encoding="utf-8")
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
    for k, x in ((7, Q(1,128)), (23, Q(1,4))):
        t = x*(1+16*U)
        tails.append(t**(2*k)/((2*k+1)*(1-t*t)))
    require(max(tails) < Q(1, 2**93), "Taylor remainders")
    # See docs/adaptive-rounding.md for the Horner step, reconstruction
    # and conditioning constants. All comparisons precede the final rounding.
    require(64*U**2 * 2048 < Q(1, 2**87), "accumulated step error")
    return 128*(Q(1, 2**87) + 2**20*U**2 + max(tails))


def short_acos_edges(native):
    """Bound the small half-angle correction in units of the output high word."""
    radius = (1 - constant(native, "short_acos_limit")) / 2
    coefficients = array(native, "edge_coeff")
    require(len(coefficients) == 8, "short acos series degree")
    for k, c in enumerate(coefficients, 1):
        exact = Q(comb(2*k, k), (2*k+1)*4**k)
        require(abs(c-exact) <= U*exact, f"short acos series coefficient {k}")
    # The exact positive series coefficients decrease. Factor out one z.
    tail = Q(comb(18, 9), 19*4**9) * radius**8/(1-radius)
    # Charge the signed-root perturbation, Estrin evaluation, y*z, final
    # residual FMA and endpoint rounding together. The constant term pays
    # for the root correction, split pi and low-word accumulation.
    linear = tail + gamma(16)/(6*(1-radius))
    require(linear < (1-gamma(4))*constant(native, "edge_guard"), "short acos series error")
    require(128*U**2 < (1-gamma(4))*constant(native, "edge_floor"), "short acos low words")


def trig_bounds(src=SRC):
    source = (src / "elementary/scalar_trig.hpp").read_text(encoding="utf-8")
    series = series_coefficients(source)
    radius = angle_reduction((src / "elementary/kernels/trig_kernel.hpp").read_text(encoding="utf-8"))
    radius += Q(1, 2**30)
    fused_reduction(source, radius)
    rotation_table((src / "elementary/kernels/circular_table.hpp").read_text(encoding="utf-8"), radius)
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
    bounds["inverse"] = inverse_bounds((src / "elementary/kernels/inverse_table.hpp").read_text(encoding="utf-8"))
    # The short FMA kernel encloses the unnormalized correction before
    # adding it to the high word. The same polynomial has |terms| < 1/1000.
    native = (src / "elementary/native.cpp").read_text(encoding="utf-8")
    guard = constant(native, "short_acos_guard")
    require(constant(native, "short_acos_limit") == Q(63, 64), "short acos table range")
    require((1+gamma(25))/1000 + 64*U < Q(1, 512), "short acos correction")
    require(4*bounds["inverse"] + gamma(1)*(Q(1, 512)+guard) < guard, "short acos endpoints")
    short_acos_edges(native)
    bounds["refined"] = refinement_bound(src)
    limits = (src / "elementary/kernels/rounding.hpp").read_text(encoding="utf-8")
    return check_margins(source+limits, bounds)


def power_bounds(src=SRC):
    """Unscaled exp reconstruction and error amplification in y*ln(x)."""
    backend = src / "elementary/kernels"
    tables = (backend / "log_tables.hpp").read_text(encoding="utf-8")
    extra = (backend / "power_refinement.hpp").read_text(encoding="utf-8")
    limits = (backend / "rounding.hpp").read_text(encoding="utf-8")
    r = log_cells(tables)
    residual = array(extra, "log_residual")
    require(len(residual) == 256, "log residuals")
    for i, (p, l, e) in enumerate(zip(array(tables, "log_packed"), array(tables, "log_lo"), residual)):
        truth = [-x for x in enclose(lambda: g.log(g.mpfr(int(p))/256))]
        require(distance(truth, p-int(p)+l+e) < Q(1, 2**140), f"log cell residual {i}")
    hi, lo = array(tables, "exp_hi"), array(tables, "exp_lo")
    require(len(hi) == len(lo) == 32, "exp table")
    for j, (h,l) in enumerate(zip(hi,lo)):
        truth = enclose(lambda: g.exp2(g.mpfr(j)/32))
        require(abs(l) <= U*h and distance(truth, h+l) <= 2*U**2*h, f"exp cell {j}")
    ln = enclose(lambda: g.log(g.mpfr(2)))
    inv = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    require(distance([1/x for x in ln], inv) <= U*inv, "exp multiplier")
    t = Q(11, 1000)
    require(ln[1]*(HALF+2**20*U)/32 < t, "exp radius")
    require(ln[0]/64-2**15*U > Q(1,94), "expm1 first nonzero cell")
    # exp tail in absolute units. Use the coefficients actually stored.
    c = array((backend / "minimax.hpp").read_text(encoding="utf-8"), "exp_tail")
    require(len(c) == 6, "exp degree")
    mag = sum(abs(x)*t**(j+3) for j,x in enumerate(c))
    diff = sum(abs(x-Q(1,factorial(j+3)))*t**(j+3) for j,x in enumerate(c))
    diff += t**9/(factorial(9)*(1-t))
    reduction = 4096*U/2**37
    exp = (diff + gamma(24)*mag + 2*U*t**3 + reduction + 2048*U**2)/(1-t)
    # Conditioning for subtracting 1 outside the zero cell. Inside
    # that cell every term has a factor |x|, so substitute t for |x|
    # after removing the factor.
    expm1 = 100*exp + 2048*U**2
    # The cubic is compensated. Higher terms begin at degree four.
    higher = sum(r**(j-4)/j for j in range(4,12))
    power_log = (4*r**3*gamma(28)*higher + 4*r**11/(12*(1-r))
                 + 12*U/2**25 + 2048*U**2)
    for name, degree, radius in (("log",14,r), ("exp",12,t)):
        coeff = words(extra.split(f" {name}_extended[] {{",1)[1].split("};",1)[0])
        require(len(coeff) == 2*(degree-1), f"refined {name} degree")
        for j in range(2,degree+1):
            h,l = coeff[2*j-4:2*j-2]
            value = Q((-1)**(j+1),j) if name == "log" else Q(1,factorial(j))
            require(abs(h+l-value) <= 2*U**2*abs(h), f"refined {name} coefficient {j}")
        divisor = degree+1 if name == "log" else factorial(degree+1)
        require(radius**degree/(divisor*(1-radius)) < 4*U**2, f"refined {name} remainder")
    bounds = {"log": (max(log_bounds(src).values())-HALF)*U*(1+8*U),
              "far_log": (max(log_bounds(src, far=True).values())-HALF)*U*(1+8*U),
              "exp": exp, "expm1": expm1,
              "power": exp + 9*power_log, "large_power": exp + 750*power_log,
              "refined": (750+100)*2**16*U**2}
    return check_margins(limits, bounds)


def atan_grid_bound(backend):
    """FMA atan, in units of the high word before the endpoint test."""
    table = array((backend / "atan_grid.hpp").read_text(encoding="utf-8"), "atan_grid")
    kernel = (backend / "avx2_math.hpp").read_text(encoding="utf-8")
    body = kernel.split("unsigned grid_atan(", 1)[1].split("\n}", 1)[0]
    coeffs = [Q(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\./(\d+)", body)]
    require(coeffs == [Q(1, 5), Q(-1, 3), Q(1, 9), Q(-1, 7)], "atan polynomial")
    require(len(table) == 2*1025, "atan grid length")
    for i in range(1025):
        head, tail = table[2*i:2*i+2]
        if i == 1024:
            truth = enclose(lambda: g.const_pi()/2)
            # For a >= 2^54, pi/2 - 1/a <= atan(a) <= pi/2.
            require(1 < head < 2 and head-U < truth[0]-Q(1, 2**54)
                    and truth[1] < head+U, "atan saturation")
            r = Q(1, 255)
        else:
            level, cell = divmod(i, 128)
            step = Q(2**level, 128)
            c = (128+cell)*step - 1
            truth = enclose(lambda: g.atan(g.mpfr(c)))
            # The next cell boundary is representable. Allow rounding down
            # or up when selecting by the high bits of fl(1+a).
            lo, hi = max(0, (1+c)/(1+U)-1), c+step
            require(lo >= c/2 and (not c or hi <= 2*c), f"atan exact a-c {i}")
            require(1+hi*c < 2**16, f"atan exact 1-d.hi {i}")
            r = max(abs((a-c)/(1+a*c)) for a in (lo, hi))
        require(abs(tail) <= U*head and distance(truth, head+tail) <= 2*U**2*head,
                f"atan split {i}")
        require(r <= Q(1, 128), f"atan remainder {i}")
        if i:  # For the zero cell the sum is exact in either order.
            require(r*(1+gamma(4)) <= head, f"atan FastTwoSum {i}")

    # For tiny arguments (< 2^-27) the rounded result is the input.
    # Otherwise the quotient correction and errors in adding the low
    # words cost O(U^2). In the nonlinear part allow for a gamma(3)
    # perturbation of q in each power up to q^9 and the evaluation FMAs.
    radius = (1+gamma(4))/128
    error = 256*U**2 + gamma(36)*radius**2/(3*(1-radius**2)) + radius**10/11
    return error, constant(kernel, "atan_grid_guard")


def acos_grid_bounds(backend):
    """Enclose the remainder of asin(sqrt(z))/sqrt(z) after z^2."""
    kernel = (backend / "avx2_math.hpp").read_text(encoding="utf-8")
    body = kernel.split("unsigned fused_acos(", 1)[1].split("\n}", 1)[0]
    coeffs = [Q(int(a), int(b)) for a, b in re.findall(r"(\d+)\./(\d+)", body)]
    require(coeffs == [Q(1, 6), Q(3, 40), Q(3, 40)], "acos leading coefficients")
    tails = [Q(float(c-Q(float(c)))) for c in coeffs[:2]]
    require(words(body) == tails, "acos coefficient tails")
    coeff = array((backend / "minimax.hpp").read_text(encoding="utf-8"), "asin_tail")
    require(len(coeff) == 16, "acos polynomial length")
    # Compare with a longer Taylor expansion using Bernstein coefficients
    # on 0 <= 4z <= 1. All omitted Taylor coefficients are at most one.
    degree = 38
    diff = []
    for i in range(degree+1):
        k = i+3
        c = Q(comb(2*k, k), 4**k * (2*k+1))
        diff.append((c-(coeff[i] if i < len(coeff) else 0))/4**i)
    bernstein = [sum(c*Q(comb(i, k), comb(degree, k)) for k, c in enumerate(diff[:i+1]))
                 for i in range(degree+1)]
    approximation = max(map(abs, bernstein)) + Q(1, 3*4**degree)
    # The term z^(i+3) sees the error in z at most i+3 times. Include
    # powers, the Estrin tree, signed argument and final low-word FMAs.
    evaluation = sum(abs(c)*gamma(2*i+16)/4**i for i, c in enumerate(coeff))
    floor = constant(kernel, "acos_grid_floor")
    require(floor > 0, "acos error floor")
    grid = max(approximation+evaluation, 256*U**2/floor), constant(kernel, "acos_grid_guard")

    # For binary32 inputs both x*x and the half-angle argument are exact.
    # Bound the coefficient sum and at most 64 roundings per monomial,
    # including the sqrt, offset and final FMA. See docs/fused-rounding.md.
    short = (backend / "avx2_fma.cpp").read_text(encoding="utf-8")
    body = short.split("unsigned float_acos(", 1)[1].split("\n}", 1)[0]
    require([Q(int(a), int(b)) for a, b in re.findall(r"(\d+)\./(\d+)", body)] == [Q(3, 40), Q(1, 6)]
            and "tables::asin_tail" in body, "float acos coefficients")
    cutoff = constant(short, "float_acos_floor")
    require(cutoff == Q(1, 2**52), "float acos cutoff")
    norm = 1 + Q(1, 24) + Q(3, 640) + sum(abs(c)/4**(i+3) for i, c in enumerate(coeff))
    require(norm < 2, "float acos norm")
    # The multiplier of P and the offset are each at most twice the
    # exact answer. Convert the relative bound to one about the estimate.
    error = 2*(approximation/64 + cutoff/(1-cutoff) + (norm+1)*gamma(64))
    single = error/(1-error), constant(short, "float_acos_guard")
    return {"grid_acos": grid, "float_acos": single}


def float_log_bounds(backend, radius, direct):
    """The reduction is exact for normalized binary32 significands. See fused_bounds."""
    kernel = (backend / "avx2_math.hpp").read_text(encoding="utf-8")
    body = kernel.split("V float_log_value(", 1)[1].split("\n}", 1)[0]
    coeffs = [Q(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\./(\d+)", body)]
    require(coeffs == [Q(1, 3), -HALF, Q(1, 5), Q(-1, 4)], "float log polynomial")
    tail = (backend / "avx2_fma.cpp").read_text(encoding="utf-8")
    # Group, pair and scalar tail must use the same series and guard.
    def body_of(source, name):
        return source.split(f" {name}(", 1)[1].split("\n}", 1)[0]

    for source, name in ((kernel, "round_float_log"), (tail, "store_log_pair")):
        path = body_of(source, name)
        require("double guard = float_log_guard" in path
                and all(f"1. {op} guard" in path for op in "+-"), name)
    last = body_of(tail, "float_log_tail")
    require("float_log_value<Ops>(r, base, tail)" in last
            and all(f"1. {op} float_log_guard" in last for op in "+-"), "float log tail")
    require("float_log_value<Ops>(r, base, tail)" in body_of(kernel, "float_log_table"),
            "float log table series")
    for name in ("float_log", "mixed_float_log"):
        require("round_float_log(float_log_table<Ops>(" in body_of(kernel, name), name)
    near = body_of(kernel, "direct_float_log")
    require("round_float_log(float_log_value<Ops>(" in near and "float_log_direct_guard" in near,
            "float log direct series")
    pair = body_of(tail, "float_log_pair")
    require(pair.count("store_log_pair(float_log_value<LogPair, LogPair>") == 2
            and "0., 0.), out, float_log_direct_guard)" in pair, "float log pair series")
    # |r| <= 4|base+r|, and the remaining terms perturb the sum by
    # less than 1/2. Allow for binary64 rounding before narrowing.
    error = 8*(gamma(16)/(1-radius) + radius**5/(6*(1-radius))) + gamma(4)
    # For d=x-1 the input to the series is exact and no table terms
    # are present. |log(1+d)| >= |d|/2 throughout the direct interval.
    direct_error = 2*(gamma(16)/(1-direct) + direct**5/(6*(1-direct))) + gamma(4)
    guard = constant(kernel, "float_log_guard")
    direct_guard = constant(kernel, "float_log_direct_guard")
    return {"float_log": (error, guard), "float_log_direct": (direct_error, direct_guard)}


def fused_bounds(src=SRC):
    """Bounds for the FMA endpoint test. See docs/fused-rounding.md."""
    backend = src / "elementary/kernels"
    table = (backend / "fused_tables.hpp").read_text(encoding="utf-8")
    kernel = (backend / "fused_power.hpp").read_text(encoding="utf-8")
    packed, tails = array(table, "packed"), array(table, "tails")
    require(len(packed) == len(tails) == 1024 and int(packed[-1]) == 512, "FMA log table")
    h, l = packed[-1]-512, tails[-1]
    floor = constant(kernel, "relative_floor")
    radius = Q(12, 10000)
    require(radius < Q(1, 512) and floor >= Q(1, 2**28), "FMA remainder grid")
    for name, expected in (("c", [Q((-1)**(i+1), i) for i in range(2, 8)]),
                           ("log_c", [Q((-1)**(i+1), i) for i in range(3, 9)]),
                           ("exp_c", [Q(1, factorial(i)) for i in range(3, 9)])):
        row = kernel.split(f"double {name}[]", 1)[1].split("}", 1)[0]
        require([Q(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\./(\d+)", row)] == expected,
                f"FMA coefficients {name}")
    # log_bounds checks the portable conversion words against MPFR.
    legacy = (backend / "log_kernel.hpp").read_text(encoding="utf-8")
    require(words(kernel.split("const V h{two ?", 1)[1].split("const V p =", 1)[0])
            == words(legacy.split("const V hi{two ?", 1)[1].split("const V p =", 1)[0]),
            "FMA base conversion")
    for i, (p, t) in enumerate(zip(packed, tails)):
        j, head = int(p), p-int(p)
        require(512 <= j <= 1024 and 0 <= head <= h and (head*2**40).denominator == 1,
                f"FMA log packing {i}")
        truth = enclose(lambda: g.log(g.mpfr(1024)/j))
        require(abs(t) <= Q(1, 2**41) and distance(truth, head+t) <= U/2**41, f"FMA tail {i}")
        for m in (1024+i, 1025+i):
            r = Q(j*m, 1024**2)-1
            require(abs(r) <= radius, f"FMA remainder {i}")
            # |k| >= 2 is bounded by the smaller base at k = -2.
            for k in (-2, -1, 0, 1, 2):
                base = k*h + head
                if not base:
                    require(k*l+t == 0 and (k, j) in ((0, 1024), (-1, 512)), "exact unit")
                    continue
                require(abs(base) >= abs(r), f"FMA FastTwoSum {i}")
                require(abs(r) <= 4*abs(base+r), f"float log cancellation {i}")
                require(Q(abs(k)+1, 2**41) < floor*abs(base+r)/2, f"FMA table correction {i}")

    # Bound the z coefficient, where z is the squared log remainder.
    # The other component includes table terms and the 1+x correction.
    a = sum(radius**(j-2)/j for j in range(2, 8))
    z_error = gamma(14)*a + radius**6/(8*(1-radius))
    h_error = gamma(10)/2 + (64*2**12)*U**2/floor
    require(max(z_error, h_error) < 8*U, "FMA log before conversion")
    log_error = Q(145, 100)*max(z_error, h_error) + 128*U**2/floor
    direct = constant(kernel, "direct_limit")
    require(direct == Q(1, 2**8), "FMA direct interval")
    # The absolute Taylor coefficients of expm1 are dominated by
    # log1p at each degree. The quadratic FMA leaves cubic errors.
    direct_error = Q(145, 100)*(gamma(16)*direct**2 / (3*(1-direct))
                                 + direct**8/(9*(1-direct))) + 128*U**2

    powers, errors = array(table, "powers"), array(table, "errors")
    require(len(powers) == len(errors) == 512, "FMA power table")
    for i, (head, tail) in enumerate(zip(powers, errors)):
        truth = enclose(lambda: g.exp2(g.mpfr(i)/512))
        require(1 <= head < 2 and abs(tail) <= U*head and distance(truth, head+tail) <= 4*U**2,
                f"FMA exp cell {i}")
    high, low = constant(table, "step_hi"), constant(table, "step_lo")
    step = [x/512 for x in enclose(lambda: g.log(g.mpfr(2)))]
    require((high*2**41).denominator == 1 and high < Q(1, 512)
            and abs(low) <= Q(1, 2**42) and distance(step, high+low) <= U/2**42, "FMA exp step")
    # n has at most 19 bits, so n*high is exact. The two steps of
    # ordinary range reduction cover both fused and separate indexing.
    small = Q(68, 100000)
    large = Q(15, 10000)
    require(step[1]*(HALF+2**23*U) + Q(1, 2**22) < small, "FMA exp radius")
    # With D = z*|y|, |y| <= 1024, the unnormalized correction to
    # y*log(x) increases the radius by at most .51*D plus the floor.
    slope = Q(51, 100)
    require(a*(1+gamma(14)) < slope and small+slope*radius**2*1024 < large, "FMA pow radius")
    require(2**19*abs(low)+Q(4096, 2**41)+700*gamma(4) < Q(1, 2**22), "FMA low terms")
    # Separate the fixed cost from the coefficient of D using the
    # maximal derivative on the larger interval, including the tail.
    fixed = 2*(gamma(18)*small**2 + gamma(6)/2**22 + gamma(6)/2**28
               + small**6/(factorial(6)*(1-small)) + 2048*U**2) + 32*2**26*U**2
    linear = 2*(8*U + slope*(gamma(6) + 2*gamma(18)*large
                             + large**5/(factorial(5)*(1-large))))
    pow_guard = constant(kernel, "pow_guard")
    checks = {**acos_grid_bounds(backend),
              **float_log_bounds(backend, radius, direct),
              "grid_atan": atan_grid_bound(backend),
              "grid_log": (log_error, constant(kernel, "log_guard")),
              "grid_direct": (direct_error, constant(kernel, "direct_guard")),
              "grid_exp": (fixed, constant(kernel, "exp_guard")),
              "grid_pow": (linear, pow_guard),
              "grid_floor": (fixed, pow_guard*constant(kernel, "pow_floor"))}
    for name, (error, guard) in checks.items():
        require(error < (1-gamma(4))*guard, name)
    return checks


def scaled_exp_bound(table, backend):
    """Absolute error in the argument to the last, scaled FMA."""
    kernel = (backend / "scaled_exp.hpp").read_text(encoding="utf-8")
    step, low = constant(table, "step"), constant(table, "step_low")
    true_step = [v/1024 for v in enclose(lambda: g.log(g.mpfr(2)))]
    require((step*2**63).denominator == 1 and abs(low) < Q(1, 2**65)
            and distance(true_step, step+low) <= U/2**65, "scalar exp step")
    inv = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    limit = 700*1024*inv + HALF
    radius = Q(34, 100000)
    # If n != 0 then |x| >= 2^-12. Both terms of the FMA are on a
    # 2^-64 grid and their difference fits in 53 bits, even for large n.
    require(limit < 1011*1024 and 1024*inv/2**12 < HALF and
            700*abs(1-1024*inv*step) + step/2 < radius < Q(1, 2048), "scalar exp radius")
    cubic = Q(1, 6) + radius**2/160
    require(abs(constant(table, "cubic") - cubic) <= U*cubic, "scalar exp cubic")
    cells = re.findall(r"\{(0x[0-9a-f]+)ULL, (" + HEX + r")\}", table)
    require(len(cells) == 1024, "scalar exp table")
    for i, (bits, tail) in enumerate(cells):
        h = 1 + Q(int(bits, 16) + (i << 42) - (1023 << 52), 2**52)
        t = Q(float.fromhex(tail))
        ref = enclose(lambda: g.exp2(g.mpfr(i)/1024))
        require(1 <= h < 2 and abs(t) <= U and distance(ref, h*(1+t)) <= 4*U**2,
                f"scalar exp cell {i}")
        if i == 0:
            require(h == 1 and t == 0, "scalar exp origin")
    # After adjusting the cubic the fifth-degree residual is bounded by
    # R^5/480, since |y^3*(y^2-3/4)| <= 1/4 on [-1,1].
    b = Q(1, 2**45)
    require(limit*(abs(low)+U/2**65) + U < b, "scalar exp small correction")
    error = (radius**5/480 + radius**6/(720*(1-radius)) + b*radius**2/(2*(1-radius))
             + 4*b*b + limit*U/2**65 + gamma(14)*(radius**2+b) + 16*Q(1, 2**1022))
    guard = constant(kernel, "scaled_exp_guard")
    # For n != 0, a +/- guard is exact and |a*t| <= R*u. For n=0
    # the table residual vanishes and the first addition may round.
    # The final addition costs at most half a spacing below 2^-11.
    require((guard*2**64).denominator == 1 and radius + radius**2 + b + 2*guard < Q(1, 2048),
            "scalar exp endpoint range")
    return error + max(radius*U, Q(1, 2**65)) + Q(1, 2**65), guard


def float_power_bounds(src):
    """Enclosures before conversion of the scalar float results."""
    text = (src / "elementary/single.cpp").read_text(encoding="utf8")
    exp_guard = constant(text, "float_exp_guard")
    log_guard = constant(text, "float_log_guard")
    # For widened binary32 inputs the exponent is between -149 and 127.
    # log1p has |k| <= 128 or falls back. The inverse cells and table
    # splits are checked for all bases below. The direct small-r series
    # uses three terms, including for the two cells adjacent to one.
    r = Q(12, 10000)
    scale = constant(text, "inv_ln2")
    ln2 = enclose(lambda: g.log(g.mpfr(2)))
    require(distance(ln2, constant(text, "ln2")) <= U, "float ln2")
    require(distance([1/x for x in ln2], scale) <= 2*U, "float inv_ln2")
    log_error = scale*r**4/(4*(1-r)) + gamma(24)*151
    # The n/1024 reduction is exact for exp2. For exp, include the
    # rounded step multiplied by n, and the rounding of the index FMA.
    radius = constant(text, "float_exp_radius")
    require(ln2[1]*(HALF+2**20*U)/1024 + gamma(8)*128 < radius, "float exp reduction")
    # |u^3 - 3u/4| <= 1/4 on [-1,1]. The scaled head is rounded
    # once, and expm1 also includes subtraction and endpoint rounding.
    exp_error = radius**3/24 + radius**4/(24*(1-radius)) + gamma(12)*128
    # pow applies exp2 to RN(y*log2(x)). Include both product rounding
    # and the propagation of the log enclosure, for every |y| <= 128.
    require((log_error*ln2[1])*(1+Q(1, 2**30)) < log_guard, "float power propagation")
    require(128*log_guard+exp_guard < Q(1, 2**30), "float power exponent error")
    return {"float_quadratic_exp": (exp_error, exp_guard),
            "float_cubic_log": (log_error, log_guard)}


def minus_one_bound(table, kernel):
    """Check the truncated heads and the expm1 reconstruction."""
    r = Q(34, 100000)
    log2 = enclose(lambda: g.log(g.mpfr(2)))
    require(Q(-17, 2)/log2[0] - Q(1, 1024) >= -13 and
            32/log2[0] + Q(1, 1024) < 47, "exact expm1 subtraction range")
    cells = re.findall(r"\{(0x[0-9a-f]+)ULL, (" + HEX + r")\}", table)
    require(len(cells) == 1024, "expm1 table")
    b = Q(1, 2**39)
    step_low = abs(constant(table, "step_low"))
    # The uncut heads and tails were checked against directed MPFR
    # endpoints by scaled_exp_bound. The first subtraction is exact.
    for i, (bits, tail) in enumerate(cells):
        word = int(bits, 16) + (i << 42) - (1023 << 52)
        h = 1 + Q(word, 2**52)
        head = 1 + Q(word & ~4095, 2**52)
        require((head * 2**40).denominator == 1, f"expm1 head {i}")
        rel = (h-head + h*Q(float.fromhex(tail)))/head
        require(abs(rel) + gamma(4)*b + 48000*step_low < b,
                f"expm1 relative correction {i}")
    # (1+c)*exp(t) = exp(t) + c*(1+t) + c*O(t^2). This also
    # covers the product of the two small relative corrections.
    error = (r**5/480 + r**6/(720*(1-r)) + b*r**2/(2*(1-r)) + 4*b*b
             + gamma(20)*(r*r+b) + 48000*U/2**65 + 2*Q(1, 2**65))
    return error, constant(kernel, "scalar_expm1_guard")


def float_rotation_bounds(src):
    """Binary64 enclosures used to decide a scalar binary32 rounding."""
    text = (src / "elementary/single.cpp").read_text(encoding="utf-8")
    body = text.split("float rotate(float x)", 1)[1].split("const double z =", 1)[0]
    inv, neg_step = words(body)
    pi = enclose(g.const_pi)
    require(distance([512/x for x in pi], inv) <= U*inv, "float rotation index")
    step = HALF + 2**21*U
    nmax = 4096*inv + step
    require(nmax < 2**20, "float angle index")
    split = distance([x/512 for x in pi], -neg_step)
    # Include the product rounding even in a build without FMA.
    error = nmax*(split + U*abs(neg_step)) + 2*U
    r = constant(text, "angle_radius")
    require(pi[1]*step/512 + error < r, "float rotation radius")
    # rotation_table checks the high parts to within 2u + 2u^2.
    # Account for the table, coefficients, evaluation and both endpoints.
    # For u = (t/r)^2 in [0,1], u*(u-5/6) lies in [-25/144,1/6].
    rotation = error + Q(25, 144)*r**4/24 + r**5/factorial(5) + 2*gamma(24)
    # P(t) = t + t^3/3 + 2t^5/15. Multiplying by the degree-four
    # cosine cancels the sine series through degree five. The remaining
    # terms, including both Taylor tails, cost less than 2*r^7.
    part = 2*error + 2*r**7/(1-r*r/2) + 2*gamma(28)
    require(part*2**20 < HALF, "float tangent denominator")
    # With |q| >= 2^-20 the exact denominator is at least |q|/2.
    # The exact rotation has length >= 1. Therefore |p|+|q| >= 1-2*part
    # and 1/|q| <= (1+|p/q|)/(1-2*part) before the rounded division.
    tangent = 2*part/(1-2*part) + 2*gamma(12)
    return {"float_rotation": (rotation, constant(text, "float_rotation_guard")),
            "float_tangent": (tangent, constant(text, "float_tangent_guard"))}


def native_rotation_bounds(src):
    """Absolute errors before the final addition or quotient correction."""
    native = (src / "elementary/native.cpp").read_text(encoding="utf-8")
    source = (src / "elementary/scalar_trig.hpp").read_text(encoding="utf-8")
    a, b = words(source.split("Pair table_remainder(", 1)[1].split("} else", 1)[0])
    pi = enclose(g.const_pi)
    n = 667544
    r = Q(31, 10000)
    # trig_bounds checks the index range, exact first FMA and table.
    # Here first-t need not be exact near an axis. Its absolute rounding
    # error is bounded in terms of n*b even if t is very small.
    reduction = n*distance([x/512 for x in pi], a+b) + gamma(4)*(n*b + U*r)
    require(pi[1]*(HALF + 2**21*U)/512 + reduction + U*r < r, "native angle radius")
    low = U*r + reduction
    # Degree-six rotation. The derivative of its nonlinear tail is
    # bounded by 2*r. The linear sum includes its FMA residual.
    sine = (reduction + r**7/factorial(7) + 2*r*low
            + gamma(24)*r**2 + 128*U**2)
    # Multiply the odd tangent polynomial by the Taylor series for
    # cosine. The terms up to degree seven agree with sine.
    p = [Q(1), Q(1, 3), Q(2, 15), Q(17, 315)]
    c = [Q((-1)**j, factorial(2*j)) for j in range(5)]
    product = [sum(v*c[j-i] for i, v in enumerate(p) if 0 <= j-i < len(c)) for j in range(8)]
    require(product[:4] == [Q((-1)**j, factorial(2*j+1)) for j in range(4)],
            "tangent series")
    tail = (sum(abs(v)*r**(2*j+1) for j, v in enumerate(product) if j >= 4)
            + r**9/factorial(9) + 2*r**11/factorial(10))/(1-r*r/2)
    # tan'(t)-1 <= 2*r^2. In units of the numerator, factor out
    # (1+|q|) from both component errors. A second-order interaction
    # with the denominator correction costs at most another 2^16.
    tangent = (tail + 2*reduction + 2*r*r*low + gamma(30)*r**3
               + 1024*U**2*2**16)
    return {"native_rotation": (sine, constant(native, "native_rotation_guard")),
            "native_tangent": (tangent, constant(native, "native_tangent_guard"))}


def direct_atan_bounds(src):
    """Bound atan(h+t) via the power series for Im log(1+i*(h+t))."""
    table = (src / "elementary/kernels/inverse_table.hpp").read_text(encoding="utf-8")
    cells = words(table.split("direct_cells[] {", 1)[1].split("};", 1)[0])
    require(len(cells) == 256*13, "direct atan table")
    radius = Q(16, 1000)
    for i in range(256):
        level, cell = divmod(i, 64)
        h, value, low, slope, tail, *coeff = cells[13*i:13*i+13]
        require(h == ((1 + Q(2*cell+1, 128))*2**level - 1 if i else 0), f"direct atan center {i}")
        truth = enclose(lambda: g.atan(g.mpfr(h)))
        require(abs(low) <= 2*U and distance(truth, value+low) <= 4*U**2, f"direct atan split {i}")
        d = 1/(1+h*h)
        require(abs(tail) <= U and abs(slope+tail-d) <= 2*U**2, f"direct atan slope {i}")
        # Include the rounding of 1+|x| at the edges of a binade.
        t = Q(2**level, 128 if i else 64) + Q(1, 2**48)
        require(t*t*d < radius**2, f"direct atan radius {i}")
        if i:
            require(2*t <= h and 2*t*slope < value*(1-4*U), f"direct atan dominance {i}")
        c = [Q(0), d]
        for k, actual in enumerate(coeff):
            expected = -((2*k+2)*h*c[-1]+k*c[-2])*d/(k+2)
            require(abs(actual-expected) <= U*abs(expected), f"direct atan coefficient {i},{k}")
            c.append(expected)

    # Each Taylor term of degree j is bounded by radius**j/j.
    # The linear part has its own FMA residual; all non-linear terms
    # include coefficient quantization, Estrin evaluation and endpoints.
    double = radius**10/(10*(1-radius)) + gamma(24)*radius**2/(2*(1-radius)) + 300*U**2
    single = radius**6/(6*(1-radius)) + gamma(20)*2
    native = (src / "elementary/native.cpp").read_text(encoding="utf-8")
    short = (src / "elementary/single.cpp").read_text(encoding="utf-8")
    return {"direct_atan": (double, constant(native, "direct_atan_guard")),
            "float_atan": (single, constant(short, "float_atan_guard"))}


def scalar_bounds(src=SRC):
    """Check the independent scalar FMA grids and all three log bases."""
    backend = src / "elementary/kernels"
    table = (backend / "scalar_tables.hpp").read_text(encoding="utf-8")
    kernel = (src / "elementary/scalar_fma.hpp").read_text(encoding="utf-8")
    shared = (backend / "fused_tables.hpp").read_text(encoding="utf-8")
    checks = {"scaled_exp": scaled_exp_bound(table, backend),
              "scalar_expm1": minus_one_bound(table, kernel),
              **float_power_bounds(src), **direct_atan_bounds(src), **float_rotation_bounds(src),
              **native_rotation_bounds(src)}
    inverse = array(table, "inverse")
    radius = Q(12, 10000)
    # exp2 shares the already checked exp table. The dyadic reduction
    # is exact. Account for the rounded ln(2) constant, multiplication,
    # omitted relative cross term, polynomial and both endpoint additions.
    r = Q(34, 100000)
    require(max(enclose(lambda: g.log(g.mpfr(2)))) / 2048 < r, "exp2 remainder")
    for j, c in enumerate(array(kernel, "exp2_terms"), 2):
        ref = enclose(lambda: g.log(g.mpfr(2))**j / factorial(j))
        require(distance(ref, c) <= U*c, f"exp2 coefficient {j}")
    exp2_error = (3*r*U + r**5/(120*(1-r)) + gamma(14)*(r**2+U)
                  + 2*Q(1, 2**65) + 16*Q(1, 2**1022))
    checks["scalar_exp2"] = exp2_error, constant(kernel, "scalar_exp2_guard")
    for name, fn in (("natural", g.log), ("decimal", g.log10), ("binary", g.log2)):
        natural = name == "natural"
        guard = constant(kernel, "binary_log_guard" if name == "binary" else "scalar_log_guard")
        heads = array(table, name)
        tails = array(shared, "tails") if natural else array(table, name + "_low")
        require(len(inverse) == len(heads) == len(tails) == 1024 and inverse[-1] == HALF,
                f"scalar {name} table")
        scaling = "binary_scale" if name == "binary" else "scale"
        scale = Q(1) if natural else constant(table, scaling)
        base = 2 if name == "binary" else 10
        actual = (Q(1),) if natural else [1/v for v in enclose(lambda: g.log(g.mpfr(base)))]
        factor = max(actual)
        for i, (inv, h, t) in enumerate(zip(inverse, heads, tails)):
            require(HALF <= inv <= 1 and (inv*1024).denominator == 1
                    and 0 <= h <= heads[-1] <= 1 and (h*2**40).denominator == 1,
                    f"scalar {name} head {i}")
            ref = enclose(lambda: fn(1/g.mpfr(inv)))
            require(abs(t) <= Q(1, 2**41) and distance(ref, h+t) <= U/2**41,
                    f"scalar {name} tail {i}")
            for m in (1024+i, 1025+i):
                r = inv*m/1024-1
                require(abs(r) <= radius < Q(1, 512), f"scalar {name} remainder {i}")
                # The nearest bases on each side suffice. The excluded
                # cells lie in [1-2^-8, 1+2^-8), handled by grid::direct.
                for k in (-2, -1, 0, 1):
                    if (k == -1 and i >= 1016) or (k == 0 and i < 4):
                        continue
                    require(abs(k*heads[-1]+h) > 2*abs(scale*r), f"scalar {name} residual {i}")
        # The omitted sixth term becomes R^6 * t*(t-3/4)^2 / 6,
        # t=(r/R)^2 in [0,1]. The maximum at t=1/4 or 1 is R^6/96.
        terms = [-HALF+3*radius**4/32, Q(1, 3), -Q(1, 4)-radius**2/4, Q(1, 5)]
        for c, ref in zip(array(table, name + "_terms"), terms, strict=True):
            require(max(abs(c-ref*s) for s in actual) <= U*abs(ref)*factor, f"{name} coefficient")
        truncation = radius**6/96 + radius**7/(7*(1-radius))
        # The two-word leading sum leaves at most a rounded product
        # residual. Include table quantization, both endpoint additions,
        # the rounded linear coefficient and the polynomial arithmetic.
        error = (factor*truncation + radius*distance(actual, scale)
                 + gamma(16)*(radius**2 + Q(1024, 2**41) + guard) + 8192*U**2)
        checks["scalar_log" + ("" if natural else str(base))] = error, guard
    for name, (error, guard) in checks.items():
        require(error < guard, name)
    return checks


def float_small_bounds(src=SRC):
    """Bound the correction before the final binary32 FMA, in units of x, x² or x³."""
    text = (src / "elementary/single_small.hpp").read_text(encoding="utf-8")
    u = Q(1, 2**24)
    r = constant(text, "log_radius")
    z = constant(text, "odd_radius")**2
    require(0 < r <= Q(1, 1024) and 0 < z <= Q(1, 1024), "single series domains")
    tiny = constant(text, "linear_limit")
    identity = constant(text, "odd_limit")
    require(Q(1, 2**32) <= tiny < u and Q(1, 2**24) <= identity, "normal corrections")
    require(tiny/(2*(1-tiny)) < u/2 and identity**2 < u/2, "round to input")
    for base, scale in zip((2, 10), words(text.split("constexpr double scale = ")[1].split(";", 1)[0]),
                           strict=True):
        actual = enclose(lambda: 1/g.log(g.mpfr(base)))
        require(distance(actual, scale) <= U*Q(3, 2) and abs(scale) < Q(3, 2), "linear scale")

    # Split residual, its conversion, two operations on the correction and
    # endpoint addition. Allow four roundings for the guard itself.
    split = Q(3, 2) * (U + 5*u*u/(1-5*u))
    guard = constant(text, "correction_guard")*(1-4*u)
    # Log and expm1 tail from x^5. Bound the polynomial absolute sum by
    # 3/2 * sum(r^i/(i+2)). Include coefficient conversion and endpoint.
    even = Q(3, 2) * (r**3/5 + 9*u/(2*(1-9*u)))/(1-r)
    # sin/atan are alternating. The asin tail starts at 5/112.
    # For tan, bound sin(x) - P5(x)*cos(x) through separate remainders,
    # then divide by cos(x) >= 1-z/2.
    tan = (Q(1, 5040) + Q(1, 720) + Q(1, 72) + Q(1, 15))/(1-z/2)
    tail = max(Q(1, 7), Q(5, 112)/(1-z), tan)
    odd = tail*z*z + (Q(1, 3) + z/5)*9*u/(1-9*u)
    checks = {"small_split": (split, constant(text, "split_guard")*(1-4*u)),
              "small_series": (even, guard), "small_odd": (odd, guard)}
    for name, (error, budget) in checks.items():
        require(error < budget, name)
    return checks


def wide_constants(src=SRC):
    source = (src / "elementary/wide.cpp").read_text(encoding="utf-8")
    for name, fn in (("pi_half", lambda: g.const_pi()/2), ("log2_value", lambda: g.log(g.mpfr(2))),
                     ("log10_value", lambda: g.log(g.mpfr(10)))):
        line = source.split(f"constexpr N {name}{{{{",1)[1].split("};",1)[0]
        digits, exponent = line.split("}, ")
        limbs = [int(x,0) for x in digits.split(", ")]
        value = sum(x << (32*i) for i,x in enumerate(limbs))
        lo, hi = enclose(fn)
        scale = Q(2)**(32*int(exponent))
        require(len(limbs) == 6 and value*scale <= lo <= hi <= (value+1)*scale, name)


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
    wide_constants()
    for name, bound in log_bounds().items():
        print(f"{name:12} final error <= {upper(bound)} ULP")
    for name, (error, margin) in trig_bounds().items():
        print(f"{name:12} pre-rounding error / (u*|hi|) <= {upper(error)} < {margin}")
    for name, (error, margin) in power_bounds().items():
        print(f"{name:12} pre-rounding error / (u*|hi|) <= {upper(error)} < {margin}")
    for name, (error, guard) in {**fused_bounds(), **scalar_bounds(), **float_small_bounds()}.items():
        print(f"{name:12} endpoint budget / guard <= {upper(error/guard)} < 1")
