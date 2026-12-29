"""Analytic error budgets for the floating-point kernels (docs/rounding-bounds.md).

MPFR encloses the transcendental constants. All subsequent inequalities use
exact rationals. No point sampling or native execution enters these bounds.
"""

from math import comb, factorial, nextafter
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


def body_of(source, name):
    return source.split(f" {name}(", 1)[1].split("\n}", 1)[0]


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
    r = log_cells((src / "core/backend/tables/log_tables.hpp").read_text(encoding="utf-8"))
    coeffs = array((backend.parent / "tables/minimax.hpp").read_text(encoding="utf-8"), "log_tail")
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
    short = dict.fromkeys(("acos", "atan2", "single", "polar"), Q(0))
    worst = Q(0)
    pi = enclose(g.const_pi)
    shifted = words(header.split("acos_values[] {", 1)[1].split("};", 1)[0])
    require(len(shifted) == 4*385, "acos cell count")
    quadrants = words(header.split("atan_values[] {", 1)[1].split("};", 1)[0])
    require(len(quadrants) == 8*129, "atan cell count")
    for arc, name, count in ((True, "asin", 385), (False, "atan", 129)):
        table = words(header.split(name + "_cells[] {", 1)[1].split("};", 1)[0])
        stride = 14 if arc else 13
        require(len(table) == count*stride, f"{name} cell count")
        for i in range(count):
            level, cell = divmod(i, 64) if arc else (0, i)
            # Keep the original bounds for the first 257 cells. Only the
            # additional short-acos range needs a larger slope and scale.
            scale = 6 if i > 256 else 3
            h = 1 - (1-Q(2*cell+1, 256))/2**level if i else Q(0)
            center, lo, hi, slope, slope_low = table[stride*i:stride*i+5]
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
                coeff = table[stride*i+j+3]
                require(distance([b*c[j] for b in d], coeff) <= 2*U*abs(coeff), f"{name} c{j} cell {i}")
            # Normalize by q, the input high word. In cell zero |t| = q.
            stretch = 1 + Q(1, 2**40)
            t = stretch / (256*2**level if i else 128)
            ratio = t/(h-Q(1,256*2**level)) * stretch if i else stretch
            terms = max(d)*ratio*sum(abs(c[j])*t**(j-1) for j in range(2, 10))
            growth = 1/(1-h) if arc else Q(3)
            tail = sum(abs(c[j])*t**(j-1) for j in range(10, 21)) + (growth*t)**20/(1-growth*t)
            # The single-precision cells keep terms through t^5. Their
            # precomputed endpoints include a rounded constant, rounding
            # of its guard, the linear FMA, Estrin evaluation and final FMA.
            # Use absolute units also for the shifted acos/atan2 centers.
            tail5 = tail*t + sum(abs(c[j])*t**j for j in range(6, 10))
            require(max(d)*sum(abs(c[j])*t**j for j in range(1, 6)) < 1, "float inverse terms")
            short["single"] = max(short["single"], max(d)*tail5 + 5*gamma(28))
            error = max(d)*ratio*tail + gamma(25)*terms + 2000*U**2
            require(terms < Q(1, 1000), "inverse final FastTwoSum")
            # In the shifted acos cells the center can be much larger than q.
            # Charge its residual and the final low-word sum to the output.
            factor = (scale if level else 2) if arc else Q(7, 5)
            worst = max(worst, error * factor + 2000*U**2)

            # For the direct FMA entries retain the actual cell's
            # nonlinear magnitude instead of the global 1/1000 cap.
            # Two extra roundings cover the subtraction/addition of
            # the guard and evaluation of the FMA input correction.
            radius = max(d)*ratio*tail + gamma(27)*terms
            # Convert from q units to units of the linear high word.
            # In the first unshifted cell the linear part is q itself.
            if not i:
                require(lo == 0 and slope == 1, f"{name} linear origin")
            factor = (h+t)/(lo-slope*t)*(1+4*U) if i else Q(1)
            if arc:
                # acos is shifted, but the absolute nonlinear error is
                # unchanged and q <= 1. Its split base has magnitude < 4.
                short["acos"] = max(short["acos"], radius + 10000*U**2)
                # The one-input FMA path uses an absolute budget for
                # this particular cell. It includes both shifted bases.
                guard = table[stride*i+13]
                nonlinear = max(d)*sum(abs(c[j])*t**j for j in range(2, 10))
                local = max(d)*t*tail + gamma(27)*nonlinear + 10000*U**2
                require(local < guard*(1-gamma(4)), f"inverse endpoint {i}")
            else:
                # A shifted atan2 base has magnitude > 3/4, t <= 1/128
                # and its slope is at most 1. Include the low quotient.
                short["atan2"] = max(short["atan2"], radius*max(Q(3, 2), factor) + 10000*U**2)
                # The widened polar angle uses terms through degree five.
                # In the first cell the odd tail scales with the input q.
                # Elsewhere ratio bounds |t|/q. Every phase has magnitude
                # >= atan(q) >= q/2. The factor on gamma allows for the
                # base and signed linear term even when they partially cancel.
                tail_ratio = max(d)*tail5*ratio/t
                short["polar"] = max(short["polar"], 2*tail_ratio + 8*gamma(32))
    return worst, short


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
    constants = (src / "core/numeric/quadrants.hpp").read_text(encoding="utf-8")
    table = constants.split("two_over_pi{", 1)[1].split("}", 1)[0]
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
    reducer = (src / "elementary/refinement/reduction.cpp").read_text(encoding="utf-8")
    kept = int(reducer.split("int retained = ", 1)[1].split(";", 1)[0])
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
    table = (src / "elementary/tables/refinement.hpp").read_text(encoding="utf-8")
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
    source = (src / "elementary/scalar/trig.hpp").read_text(encoding="utf-8")
    series = series_coefficients(source)
    radius = angle_reduction((src / "elementary/kernels/trig_kernel.hpp").read_text(encoding="utf-8"))
    radius += Q(1, 2**30)
    fused_reduction(source, radius)
    rotation_table((src / "core/backend/tables/circular_table.hpp").read_text(encoding="utf-8"), radius)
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
    bounds["inverse"], short = inverse_bounds((src / "elementary/tables/inverse_table.hpp").read_text(encoding="utf-8"))
    native = (src / "elementary/scalar/native.cpp").read_text(encoding="utf-8")
    require(constant(native, "short_acos_limit") == Q(63, 64), "short acos table range")
    for fn, key in (("acos", "acos"), ("atan2", "angle")):
        guard = constant(native, f"short_{key}_guard")
        require(short[fn] < guard*(1-gamma(4)), f"short {fn} endpoints")
    single = (src / "elementary/scalar/single/angles.cpp").read_text(encoding="utf-8")
    require(short["single"] < constant(single, "float_inverse_guard"), "float inverse endpoints")
    angles = (src / "elementary/kernels/single/angles.hpp").read_text(encoding="utf-8")
    polar = (src / "elementary/kernels/complex_polar.hpp").read_text(encoding="utf-8")
    require("float_arc<S>" in body_of(polar, "widened_angle") and "float_arc<Ops>" in single,
            "shared scalar atan cell")
    require(short["polar"] < constant(angles, "float_angle_guard") / 2, "widened polar angle")
    short_acos_edges(native)
    bounds["refined"] = refinement_bound(src)
    limits = (src / "elementary/kernels/rounding.hpp").read_text(encoding="utf-8")
    return check_margins(source+limits, bounds)


def power_bounds(src=SRC):
    """Unscaled exp reconstruction and error amplification in y*ln(x)."""
    backend = src / "elementary/kernels"
    tables = (src / "core/backend/tables/log_tables.hpp").read_text(encoding="utf-8")
    extra = (backend.parent / "tables/power_refinement.hpp").read_text(encoding="utf-8")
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
    c = array((backend.parent / "tables/minimax.hpp").read_text(encoding="utf-8"), "exp_tail")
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


def atan_grid_bound(src):
    """FMA atan, in units of the high word before the endpoint test."""
    table = array((src / "core/backend/tables/atan_grid.hpp").read_text(encoding="utf-8"), "atan_grid")
    kernel = (src / "elementary/kernels/avx2/angles.hpp").read_text(encoding="utf-8")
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
    kernel = (backend / "avx2/angles.hpp").read_text(encoding="utf-8")
    body = kernel.split("unsigned fused_acos(", 1)[1].split("\n}", 1)[0]
    coeffs = [Q(int(a), int(b)) for a, b in re.findall(r"(\d+)\./(\d+)", body)]
    require(coeffs == [Q(1, 6), Q(3, 40), Q(3, 40)], "acos leading coefficients")
    tails = [Q(float(c-Q(float(c)))) for c in coeffs[:2]]
    require(words(body) == tails, "acos coefficient tails")
    coeff = array((backend.parent / "tables/minimax.hpp").read_text(encoding="utf-8"), "asin_tail")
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
    short = (backend / "single/angles.hpp").read_text(encoding="utf-8")
    body = body_of(short, "float_inverse")
    require([Q(int(a), int(b)) for a, b in re.findall(r"(\d+)\.\s*/\s*(\d+)", body)] == [Q(3, 40), Q(1, 6)]
            and "tables::asin_tail" in body, "float acos coefficients")
    cutoff = constant(short, "float_acos_floor")
    require(cutoff == Q(1, 2**52), "float acos cutoff")
    norm = 1 + Q(1, 24) + Q(3, 640) + sum(abs(c)/4**(i+3) for i, c in enumerate(coeff))
    require(norm < 2, "float acos norm")
    # The half-angle offset pi/2 for asin is at most three times
    # the exact answer. Allow four times for both reconstructions.
    error = 4*(approximation/64 + cutoff/(1-cutoff) + (norm+1)*gamma(64))
    single = error/(1-error), constant(short, "float_acos_guard")
    # For atan, atan2 subtract pi/4 only after forming the ratio with
    # (n-d)/(n+d). With binary32 operands even n/d as small as 2^-277
    # is normal in binary64. Restore the sign before narrowing the interval.
    atan = array((backend.parent / "tables/minimax.hpp").read_text(encoding="utf-8"), "atan_tail")
    radius = Q(43, 250)
    tangent = Q(float(2**.5)-1)
    require((tangent + gamma(16))**2 < radius and len(atan) == 12, "vector atan radius")
    caller = re.sub(r"\s+", "", body_of(short, "float_angle"))
    require("float_argument<binary,Ops>(n,d,Ops::less(b,a),x)" in caller
            and "Ops::with_sign(v,y),float_angle_guard" in caller, "vector atan dispatch")
    path = re.sub(r"\s+", "", body_of(short, "float_argument"))
    require("tables::atan_tail" in path and "V{1./5},V{-1./3}" in path
            and "constants::sqrt2<double>-1." in path, "vector atan polynomial")
    diff = [(Q((-1)**(k+3), 2*k+7)-(atan[k] if k < len(atan) else 0))*radius**k
            for k in range(degree+1)]
    bernstein = [sum(c*Q(comb(i, k), comb(degree, k)) for k, c in enumerate(diff[:i+1]))
                 for i in range(degree+1)]
    approximation = max(map(abs, bernstein)) + radius**(degree+1)/(1-radius)
    # The origin has no offset. Other reduced angles have an offset of
    # pi/4 or larger with the final magnitude at least pi/8 (to roundoff).
    # Charge the argument, z powers, coefficient errors and Estrin chain.
    norm = 1 + radius/3 + radius**2/5 + sum(abs(c)*radius**(k+3) for k,c in enumerate(atan))
    require(norm < 2, "vector atan coefficient sum")
    angle_error = 8*(approximation*radius**3 + cutoff + (norm+1)*gamma(80))
    angle = angle_error/(1-angle_error), constant(short, "float_angle_guard")
    return {"grid_acos": grid, "float_acos": single, "float_angle": angle}


def float_log_bounds(backend, radius, direct):
    """The reduction is exact for normalized binary32 significands. See fused_bounds."""
    kernel = (backend / "single/log256.hpp").read_text(encoding="utf-8")
    shared = (backend / "single/power.hpp").read_text(encoding="utf-8")
    polar = (backend / "complex_polar.hpp").read_text(encoding="utf-8")
    require("using math::float_log_value;" in kernel and
            "float_log_value<S>(r, base, extra)" in body_of(polar, "widened_log"),
            "shared widened log series")
    body = shared.split("V float_log_value(", 1)[1].split("\n}", 1)[0]
    coeffs = [Q(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\./(\d+)", body)]
    require(coeffs == [Q(1, 3), -HALF, Q(1, 5), Q(-1, 4)], "float log polynomial")
    tail = (backend / "avx2/fma.cpp").read_text(encoding="utf-8")
    # Group, pair and scalar tail must use the same series and guard.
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


def vector_circle_bounds(backend):
    """Widened binary32 angles. Cover both FMA and split pi reductions."""
    text = (backend / "single/circle.hpp").read_text(encoding="utf-8")
    kernel = (backend / "trig_kernel.hpp").read_text(encoding="utf-8")
    pi = enclose(g.const_pi)
    limit = constant(text, "vector_circle_limit")
    inv = constant(kernel, "two_over_pi")/2
    r = Q(1571, 1000)
    require(limit == 2**20 and limit*inv+1 < 2**19 and
            max(abs(1-inv*v) for v in pi) < 2*U and pi[1]/2 + limit*gamma(8) < r,
            "vector trig reduction")
    h = Q(float.fromhex("0x1.921fb54442d18p+1"))
    low = 2*constant(kernel, "half_pi_low")
    split = words(body_of(kernel, "subtract_quadrants"))
    require(len(split) == 3 and distance(pi, h+low) < 8*U**2
            and distance(pi, 2*sum(map(abs, split))) < 8*U**2, "vector pi constants")
    # Allow rounding of the reduced angle in either implementation,
    # high powers below the normal range and both endpoint operations.
    common = gamma(16)*r + limit*8*U**2 + Q(64, 2**1022)
    errors = []
    for odd, fn in enumerate(("float_cosine", "float_sine")):
        body = re.sub(r"\s+", "", body_of(text, fn))
        terms = body.split("terms[]{", 1)[1].split("}", 1)[0].split(",")
        def quotient(term):
            a, _, b = term.partition("/")
            return Q(float(a))/int(b.rstrip(".") or 1)
        coefs = [Q(-1)**k/factorial(2*k+odd) for k in range(10)]
        require(list(map(quotient, terms)) == coefs, fn)
        norm = sum(abs(c)*r**(2*i+odd) for i,c in enumerate(coefs))
        errors.append(common + gamma(48)*norm + r**(20+odd)/factorial(20+odd))
    # On [-pi/2, pi/2], |sin(t)| >= 2|t|/pi. Remove the leading
    # factor by dividing the sine norm and remainder by r. Exact zeros
    # have a separate prescribed sign on the half-turn grid.
    relative = 2*errors[1]/r
    absolute = max(errors)
    # Tangent shares the eleventh convergent with tanh, evaluated at
    # -r^2 here. Bound P*cos - Q*sinc with the same coefficient sums.
    fraction = (backend/"single/hyperbolic.hpp").read_text(encoding="utf-8")
    def normalized(name):
        row = fraction.split(f" {name}[]", 1)[1].split("{", 1)[1].split("}", 1)[0]
        values = [Q(float(c)) for c in row.split(",")]
        return [c/values[0] for c in values]
    n, d = map(normalized, ("numerator", "denominator"))
    require(len(n) == len(d) == 6 and "0x1p-20" in text, "vector tangent fraction")
    residual = Q(0)
    for k in range(25):
        a = sum(n[i]/factorial(2*(k-i)) for i in range(min(k+1, 6)))
        b = sum(d[i]/factorial(2*(k-i)+1) for i in range(min(k+1, 6)))
        residual += r**(2*k) * (abs(a-b) if k < 24 else 2*(a+b))
    pnorm = sum(value*r**(2*i) for i,value in enumerate(n))
    qnorm = sum(value*r**(2*i) for i,value in enumerate(d))
    # For |r|<=1 use |Q|, otherwise use |r*P|. In both cases the
    # computed (|Q| + |v*Q|) is bounded below by .45 after rounding.
    require(min(2-sum(d), 2-pnorm) > Q(46, 100), "vector tangent magnitude")
    # sinc >= 1-r^2/6. For an accepted denominator |Q| >= 2^-20,
    # |Q| <= 3 |cos(x)| even after reduction and evaluation error.
    sinc = 1-r*r/6
    gap = residual/sinc + qnorm*gamma(30) + common*pnorm/sinc
    require(pnorm/sinc < 3*(1-2**20*gap), "vector tangent denominator")
    # Account for coefficient evaluation, reciprocal, multiplication
    # and reduction in |v*Q*cos(x) - Q*sin(x)| before dividing.
    defect = r*residual + (pnorm*r+qnorm)*(gamma(30)+common)
    tangent = 3*defect/Q(45,100)
    return {"vector_circle": (absolute, constant(text, "vector_circle_guard")),
            "vector_turn": (relative, constant(text, "vector_turn_guard")),
            "vector_tangent": (tangent, constant(text, "vector_tangent_guard"))}


def vector_exp_bounds(backend):
    """Binary32 via a 1/8 grid, in both fused and separate arithmetic."""
    text = (backend / "single/power.hpp").read_text(encoding="utf-8")
    inv = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    h = constant(text, "float_exp_ln2")
    ln2 = enclose(lambda: g.log(g.mpfr(2)))
    limit = Q(150)
    require("float_exp_limit = 150." in text and constant(text, "float_exp_bias") == 3*2**48
            and "grid::powers[i * 64]" in text, "vector exponential reduction")
    require(distance(ln2, h) < U*h and abs(inv*h - 1) < 2*U, "vector exponential step")
    # Rounding a scaled input onto the grid changes it by at most 1/16.
    # The separate multiply may introduce an additional one-unit error.
    r = Q(11, 250)
    require(inv*limit*(1+U) + Q(1, 16) < 217 and h/16 + gamma(8)*limit < r, "eighth residue")
    body = re.sub(r"\s+", "", body_of(text, "float_exponential"))
    require("tail[]{.5,1./6,1./24,1./120,1./720,1./5040}" in body
            and "polynomial<Ops>(tail,r)" in body and "factor-V{1.}" in body, "vector exp series")
    # For both separate and fused evaluation charge 26 operations along
    # each polynomial path, including head, products and reconstruction.
    # Converting from absolute to relative uses exp(|r|) <= 1/(1-r).
    truncation = r**8 / (factorial(8)*(1-r))
    local = (gamma(26) + truncation)/(1-r)**2
    def relative(bound):
        return local + 2*gamma(3)*(bound + 2*r)
    # expm1: k=0 has no cancellation. Otherwise |x|>1/25 and the
    # factor exp(x)/|exp(x)-1| is <= 26, or <= 2 for |x| >= 1.
    require(inv*(1+U)/25 < Q(1, 16), "vector expm1 center")
    err = max(2*relative(limit), 26*relative(1),
              (gamma(26)+truncation/r)/(1-r)**2) + gamma(4)
    guard = constant(text, "float_exp_guard")
    return {"vector_exp": (relative(limit), guard), "vector_expm1": (err, guard)}


def vector_log_bounds(backend):
    """atanh reduction for binary32 logarithms and powers."""
    text = (backend / "single/power.hpp").read_text(encoding="utf-8")
    body = re.sub(r"\s+", "", body_of(text, "float_logarithm"))
    terms = "scale," + ",".join(f"scale/{i}" for i in range(3, 20, 2))
    require(f"terms[]{{{terms}}}" in body and "d/(V{2.}+d)" in body, "vector log series")
    h = constant(text, "float_exp_ln2")
    lg = constant(text, "log10_e")
    step = constant(text, "log10_2")
    inv = constant((backend / "exp_coefficients.hpp").read_text(encoding="utf-8"), "inv_ln2")
    log10 = enclose(lambda: g.log(g.mpfr(10)))
    require(distance(enclose(lambda: g.log10(g.mpfr(2))), step) < step*U
            and max(abs(1-lg*x) for x in log10) < U and abs(1-h*inv) < 2*U,
            "vector log constants")
    # In the middle binade log1p uses d=x exactly. Other binades are
    # separated from 1, so rounding the argument costs at most 5u in
    # relative log error. On [3/4,3/2) the atanh variable is <= 1/5.
    # Charge 96 roundings per monomial (including propagation through
    # the odd powers) and a bound for underflow of high powers.
    r = (1+gamma(4))/5
    require(h < Q(7,10) and Q(7,10)/Q(1,4) < 3, "vector log cancellation")
    local = (gamma(96) + r**20/21)/(1-r*r) + Q(64, 2**1022)
    # For e != 0, |log(m)|/|log(x)| <= 2 and |e ln(2)|/|log(x)| <= 3.
    # For e == 0, reconstruction adds zero. Include base and endpoint
    # rounding and conversion of a bound on truth to one on the center.
    err = 2*local + gamma(22)
    # Emitted exponents are bounded by 150. Propagate the relative
    # error of the logarithm through y*log2(x) and 2^p.
    p = 151*(err + gamma(3))*h
    exp_error = vector_exp_bounds(backend)["vector_exp"][0]
    power = (p + exp_error)/(1-p) + gamma(6)
    # AVX-512 selects two 8-lane vectors rather than gathering. The
    # extreme cells straddle 1 and have exactly cancelling constants.
    kernel = (backend / "single/avx512.hpp").read_text(encoding="utf-8")
    table = (backend.parent / "tables/scalar_tables.hpp").read_text(encoding="utf-8")
    inverse = array(table, "inverse")
    head, low = array(table, "binary"), array(table, "binary_low")
    compact = re.sub(r"\s+", "", kernel)
    require("j==0?0:j==15?1023:64*j+32" in compact and "bounded(x,0x1p-5)" in compact,
            "vector log cells")
    require("scale*(1./9+0x1p-8/11),-scale*(1./10+0x1p-8/12)" in compact,
            "vector log projected tail")
    radius = Q(1, 16)
    for j in range(16):
        i = 0 if j == 0 else 1023 if j == 15 else 64*j+32
        a = inverse[i]
        v = Q(float(head[i]+low[i]))
        bound = max(abs(a*(1+k*radius)-1) for k in (j, j+1))
        require(bound <= radius, f"vector log radius {j}")
        truth = enclose(lambda: g.log2(g.mpfr(a)))
        require(distance(truth, -v) <= 2*U, f"vector log base {j}")
        if j in (0, 15):
            require((a, v) == ((1, 0) if j == 0 else (HALF, 1)), "vector log exact centers")
    # The two modified coefficients leave a factor
    # t^8 (R^2-t^2), at most R^10 * (4/5)^4/5 for |t| <= R.
    tail = radius**10 * Q(4**4, 5**5) * (Q(1, 11)+radius/12) + radius**12/(13*(1-radius))
    # Outside the central cells |ln(y)| >= 1/17. Charge less than 2
    # times the local relative error, 34u for table rounding, and an
    # additional 51u for input rounding, scale and reconstruction.
    require(17*radius/(1-radius) < 2, "vector log relative scale")
    wide_err = 2*(gamma(36) + tail)/(1-radius)**2 + gamma(85)
    wide_p = 151*(wide_err + gamma(3))*h
    wide_power = (wide_p + exp_error)/(1-wide_p) + gamma(6)
    return {"vector_log_wide": (wide_err, constant(text, "vector_log_guard")),
            "vector_power_wide": (wide_power, constant(text, "vector_pow_guard")),
            "vector_log": (err, constant(text, "vector_log_guard")),
            "vector_power": (power, constant(text, "vector_pow_guard"))}


def fused_bounds(src=SRC):
    """Bounds for the FMA endpoint test. See docs/fused-rounding.md."""
    backend = src / "elementary/kernels"
    table = (src / "core/backend/tables/fused_tables.hpp").read_text(encoding="utf-8")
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
    checks = {**acos_grid_bounds(backend), **vector_circle_bounds(backend),
              **float_log_bounds(backend, radius, direct), **vector_exp_bounds(backend), **vector_log_bounds(backend),
              "grid_atan": atan_grid_bound(src),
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


def scalar_pow_bound(src, kernel):
    """Split the FMA pow error into an absolute part and a multiple of D."""
    # fused_bounds verifies the log error <= 8u*(r^2+|head|/2^28)
    # and the nonlinear magnitude < .51*r^2, before changing base.
    # scaled_exp_bound verifies exact subtraction of n*step, all
    # scaled heads and their relative errors on the 1024-cell grid.
    power = (src / "elementary/scalar/log.hpp").read_text(encoding="utf-8")
    require("ay <= 1024." in power and "std::abs(t.hi) < 700." in power, "pow product domain")
    source = kernel.split("scalar_power(", 1)[1].split("\n}", 1)[0]
    require([int(q) for q in re.findall(r"1\.\s*/\s*(\d+)", source)] == [6, 120, 24]
            and re.search(r"madd\(d,\s*1\.\s*/\s*6,\s*\.5\)", source),
            "scalar pow polynomial")
    radius = Q(34, 100000)
    slope = Q(51, 100)
    dmax = Q(12, 10000)**2 * 1024
    # D = |y|*r^2. For |RN(head*y)| < 700, |k*y| <= (701 +
    # (.7+.0012)*1024)/.69. Thus (|k|+1)*|y| < 4096.
    require((701+Q(702, 1000)*1024)*100/69 + 1024 < 4096, "scalar pow table tails")
    b = Q(1, 2**28)
    require((Q(4096, 2**41) + 701*gamma(4) + Q(2**20, 2**65))*(1+gamma(8)) < b,
            "scalar pow low part")
    # |e| <= b + .51*D covers the log correction, product residual
    # and low reduction step. All nonlinear terms use RN(a+e).
    large = Q(11, 10000)
    require((radius + b + slope*dmax)*(1+gamma(12)) < large, "scalar pow displacement")
    stretch = Q(1002, 1000)
    require((1+gamma(32))/(1-large) < stretch, "scalar pow derivative")
    # Include the error of the high/low log product and reduction,
    # Taylor tail and evaluation. Omitting the product of the table
    # residual and expm1 costs at most u*stretch*(radius+b+.51D).
    fixed = stretch*(8*U*701/2**28 + gamma(8)*b + Q(2**20, 2**65)*U
                     + 4096*U**2 + large**6/(720*(1-large))
                     + gamma(24)*large**2 + U*(radius+b))
    linear = stretch*(8*U + slope*(gamma(8)+U))
    # Both rounded additions preceding the final scaled FMA cost
    # at most u times the corresponding magnitude. The coefficient
    # also pays for rounding z, z*|y| and the guard itself.
    fixed += gamma(2)*(radius+b+large**2+U)
    linear += gamma(2)*slope
    return {"scalar_pow_constant": (fixed, constant(kernel, "scalar_pow_floor")*(1-gamma(4))),
            "scalar_pow_variable": (linear, constant(kernel, "scalar_pow_guard")*(1-gamma(4)))}


def float_power_bounds(src):
    """Enclosures before conversion of the scalar float results."""
    text = (src / "elementary/scalar/single/power.cpp").read_text(encoding="utf-8")
    exp_guard = constant(text, "float_exp_guard")
    log_guard = constant(text, "float_log_guard")
    # log1p widens the input before reduction. The inverse cells and
    # table splits are checked for all bases below. The direct small-r
    # series includes the two cells adjacent to one.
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
    # The packed single-precision log, log2 and log10 use the second
    # reciprocal of each pair of cells. The reduced mantissa is exact:
    # the reciprocal has denominator 1024 and the fraction has 23 bits.
    # Bound both endpoints of each interval, including the last endpoint 2.
    normal_radius = constant(text, "log_normal_radius")
    entries = array((src / "elementary/tables/scalar_tables.hpp").read_text(encoding="utf-8"), "inverse")
    require(len(entries) == 1024 and all((v*1024).denominator == 1 for v in entries),
            "float normal reciprocal grid")
    for i in range(512):
        require(max(abs((1+Q(j,512))*entries[2*i+1]-1) for j in (i,i+1)) <= normal_radius,
                f"float normal cell {i}")
    # With z = (r/R)^2, |z*(z-5/6)| <= 25/144. Charge exponent
    # rebiasing, base conversion, coefficients, cubic evaluation and
    # the two prebiased endpoints on the largest raw exponent scale.
    projection = text.split("log_quadratic =", 1)[1].split(";", 1)[0]
    require("5./24" in "".join(projection.split()), "normal log projection")
    tail = Q(25,144)*normal_radius**4/4 + normal_radius**5/(5*(1-normal_radius))
    normal_error = scale*tail + gamma(32)*255
    # pow uses the wide result of the same 512-cell log2 kernel.
    # Propagate the log error through exp2, including the curvature.
    # The radius above includes rounding of the product with y even
    # when reduction does not use FMA. |n| < 126 keeps results normal.
    require(128*log_guard+exp_guard < Q(1, 2**30), "float power exponent error")
    require(normal_error*ln2[1]*(1+Q(1, 2**30)) < log_guard, "float power propagation")
    require("log_normal<Base::binary, true>" in text and "std::abs(n) >= 126" in text,
            "float power reduction")
    # Both bounds are affine in |y|. Reserve one unit for truncation.
    require("exponent_unit = float_log_guard * 0x1p53" in text
            and "margin += static_cast<unsigned>(std::abs(factor) * exponent_unit)" in text,
            "float power midpoint window")
    margin = 1 << int(re.search(r"exp_margin = 1u << (\d+)", text)[1])
    for y in (0, 128):
        required = (exp_guard + y*log_guard) * Q(257,256) * 2**53
        require(required + 1 < margin + y*log_guard*2**53, "float power midpoint slack")
    return {"float_quadratic_exp": (exp_error, exp_guard),
            "float_cubic_log": (log_error, log_guard),
            "float_normal_log": (normal_error, log_guard)}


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
    text = (src / "elementary/scalar/single/angles.cpp").read_text(encoding="utf-8")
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
    # For the direct binary32 tangent, every other positive cell is
    # mirrored by odd symmetry. tangent_cell_bounds checks all stored
    # coefficients. Here the degree-five series uses just their heads.
    require(words(body_of(text, "tangent")) == [inv, neg_step], "float tangent reduction")
    reduction_guard = constant(text, "tangent_reduction_guard")
    series_guard = constant(text, "tangent_series_guard")
    entries = words((src / "elementary/tables/tangent_table.hpp").read_text(encoding="utf-8"))
    require(len(entries) == 483*13, "float tangent cell count")
    ratio = Q(0)
    for center in [Q(0), *entries[1::26]]:
        # p^(i+1) bounds coefficient i as in the degree-nine check.
        # Its derivative majorant at r is p^2/(1-p*r)^2. Include the
        # rounded input displacement and both prebiased endpoints.
        p = 1 + center*(1+2*U)
        u = p*r
        require(u < Q(1, 16), "float tangent displacement")
        budget = error*(p/(1-u))**2 + p*u**6/(1-u) + gamma(24)*p/(1-u)
        margin = (reduction_guard*p**2 + series_guard*p**7 if center else reduction_guard)
        # This also covers evaluation of the radius with a rounded p.
        margin *= 1 - gamma(32)
        require(budget < margin, "float tangent midpoint margin")
        ratio = max(ratio, budget/margin)
    return {"float_rotation": (rotation, constant(text, "float_rotation_guard")),
            "float_tangent": (tangent, constant(text, "float_tangent_guard")),
            "float_tangent_cell_ratio": (ratio, Q(1))}


def verify_origin_steps(text):
    """Certify the first change from x, 1 or the nearest binary64 pi/2."""
    def check(name, operation, sign, step, base=None, negative=False):
        limit, cut = words(text.split(f"Transition {name}", 1)[1].split(";", 1)[0])
        if negative:
            cut = -constant(text, "arccosine_negative")

        def change(a):
            value = -a if negative else a
            target = a if base is None else base
            bounds = enclose(lambda: getattr(g, operation)(g.mpfr(value)))
            return sorted(sign*(v-target) for v in bounds)

        # The signed displacement of each odd function is convex and
        # increasing on [0,limit]. Hence change(a)/a is nondecreasing.
        # Below limit/2 the relative downward half-gap is at least U/2,
        # even at a power of two or in the subnormal range.
        if base is None:
            require(limit/2 < cut < limit and step == limit*U, f"{name} last binade")
            require(change(limit/2)[1] < limit*U/4, f"{name} identity interval")
        else:
            require(0 < cut < limit and change(Q(0))[0] > -step/2, f"{name} starting cell")
        # From here on the gap is constant. Monotonicity reduces the
        # whole interval to the values on either side of the transition
        # and the far endpoint. All inequalities are strict.
        before = Q(nextafter(float(cut), 0.))
        require(change(before)[1] < step/2 < change(cut)[0], f"{name} transition")
        require(change(limit)[1] < 3*step/2, f"{name} single step")

    for name, operation, sign, exponent in (("sine", "sin", -1, 25), ("arcsine", "asin", 1, 25),
                                            ("tangent", "tan", 1, 26), ("arctangent", "atan", -1, 26)):
        check(name, operation, sign, U/2**exponent)
    check("cosine", "cos", -1, U, Q(1))
    for negative in (False, True):
        check("arccosine", "acos", 1 if negative else -1, 2*U, Q(float.fromhex("0x1.921fb54442d18p+0")),
              negative)


def origin_bound(src):
    """Small corrections whose midpoint must be tested before renormalizing."""
    text = (src / "elementary/refinement/origin.hpp").read_text(encoding="utf-8")
    verify_origin_steps(text)
    radius, cutoff, margin = (constant(text, name) for name in ("radius", "acos_radius", "guard"))
    require(0 < radius <= Q(1, 2**21) and 0 < cutoff <= Q(1, 2**42), "origin intervals")
    z = radius**2

    def coefficients(name):
        block = text.split(f"double {name} = ", 1)[1].split(";", 1)[0]
        return [Q(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\.\s*/\s*(\d+)", block)]

    c3, c5 = coefficients("c3"), coefficients("c5")
    require(c3 == [Q(-1, 6), Q(1, 6), Q(1, 3), Q(-1, 3)] and
            c5 == [Q(1, 120), Q(3, 40), Q(2, 15), Q(1, 5)], "origin odd coefficients")
    require(all(Q(float(c)) == c*(1-U/2) for c in c3), "origin third residual")
    # The sine and arctangent series alternate. The remaining arcsine
    # coefficients have magnitude < 1. For tangent, multiply the degree
    # five approximation by cos and enclose the residual divided by cos.
    tangent_tail = (Q(1, 5040) + Q(1, 720) + Q(1, 72) + Q(1, 15))/(1-z/2)
    tail = z**3 * max(tangent_tail, 1/(1-z))
    # Normalize errors by the base. A square plus its product residual
    # is exact. The low word of the cube uses at most 3 rounding steps.
    cube_error = gamma(3)*3*U*z
    coefficient_error = U**2 + gamma(4)*(U+z)
    # The final raw product drops low*low. Bound its two cross terms,
    # the exact high-product residual, and the additions of all three.
    cross = 2*z*2*(U+z) + 3*U*z
    odd = tail + cube_error + 2*z*coefficient_error + 3*U*z*2*(U+z) + gamma(5)*(cross + 2*U*z)
    cosine = z**3/720 + gamma(5)*(z**2/24 + U*z/2)
    kernel = (src / "elementary/kernels/trig_kernel.hpp").read_text(encoding="utf-8")
    lo, extra = constant(kernel, "half_pi_low"), constant(text, "half_pi_tail")
    pi = enclose(g.const_pi)
    split = distance([x/2 for x in pi], Q(float(pi[0]/2)) + lo + extra)
    acos = cutoff**3/(1-cutoff**2) + split + U*(U*(cutoff+lo) + abs(extra))

    # Smaller adjacent half-spacing >= 0.49*u*base. Only near that
    # boundary can the low term change the result. The subtraction
    # there is exact by Sterbenz, leaving one rounding on the gap.
    low = max((cross + 2*U*z)*(1+gamma(5)), U*(cutoff+lo) + abs(extra))
    bound = max(odd, cosine, acos)
    require(low + bound < U/8 and bound < margin*(1-U), "origin correction margin")
    return bound, margin


def window_error(step):
    """Absolute angular error of the 192-bit fixed-point first pass."""
    # Windows span eight exponents, so the shifted significand fits in
    # 60 bits. The binary point is at bit 180 for pi/512 and bit 179
    # for pi/1024. Dropped whole periods do not affect the rotation.
    require(step in (512, 1024), "angle grid")
    half = int(step == 1024)
    point = 180 - half
    retained = point - 76
    fraction = Q(1, 2**retained) + Q(1, 2**(point-60)) + Q(1, 2**(248-half))
    # |l| <= 4u, |h| <= 1/2, both exactly representable. Charge the
    # missing l*step_low, the rounded low products and additions, and
    # the final renormalization even when |h| is only one grid unit.
    width = enclose(g.const_pi)[1] / step
    error = (fraction + 64*U**2)*width
    require(error * 2**27 < Q(1, 2**70), "rotation window")
    return error


def native_rotation_bounds(src):
    """Absolute errors before the final addition or quotient correction."""
    native = (src / "elementary/scalar/native.cpp").read_text(encoding="utf-8")
    source = (src / "elementary/scalar/trig.hpp").read_text(encoding="utf-8")
    a, b = words(source.split("Pair table_remainder(", 1)[1].split("} else", 1)[0])
    pi = enclose(g.const_pi)
    n = 2**28
    require(2**20*512/pi[0] + 1 < n, "full-step index")
    r = Q(31, 10000)
    # trig_bounds checks the index range, exact first FMA and table.
    # Here first-t need not be exact near an axis. Its absolute rounding
    # error is bounded in terms of n*b even if t is very small.
    reduction = max(window_error(512), n*distance([x/512 for x in pi], a+b) + gamma(4)*(n*b + U*r))
    require(pi[1]*(HALF + 2**31*U)/512 + reduction + U*r < r, "native angle radius")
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


def tangent_cell_bounds(src):
    """Bound each degree-nine tangent cell, including both rounded endpoints."""
    cells = words((src / "elementary/tables/tangent_table.hpp").read_text(encoding="utf-8"))
    require(len(cells) == 483*13, "tangent table size")
    source = (src / "elementary/scalar/trig.hpp").read_text(encoding="utf-8")
    a, b = words(source.split("Pair table_remainder(", 1)[1].split("} else", 1)[0])
    pi = enclose(g.const_pi)
    # The absolute index is below 2^29. For a nonzero index the
    # smallest input grid is 2^-62 and the first residue is <2^-9.
    # k*a/2 is a multiple of 2^-58, so this FMA subtraction is exact.
    n = 2**28
    r = Q(13, 8192)
    half = HALF + 2**32*U
    angle = pi[1] * half / 1024
    require(2**20*512/pi[0]+1 < n and (a*2**57).denominator == 1, "half-step index")
    require(pi[0]*(1-half)/1024 > Q(1, 1024) and angle + n*b*2 < Q(1,512),
            "half-step first FMA")
    reduction = max(window_error(1024), n*distance([x/512 for x in pi], a+b) + gamma(4)*(n*b + U*r))
    low = U*r + reduction
    require(angle + low < r, "tangent displacement")
    largest = Q(0)
    for i in range(483):
        margin, y, yl, d, dl, *coeffs = cells[13*i:13*(i+1)]
        # All coefficients are positive. The lower and upper endpoint
        # recurrences enclose the true Taylor series without sampling.
        c = [enclose(lambda: g.tan(g.const_pi()*(i+2)/1024))]
        for k in range(9):
            c.append([(int(k == 0) + sum(c[j][side]*c[k-j][side] for j in range(k+1)))/(k+1)
                      for side in (0, 1)])
        for interval, hi, lo in ((c[0], y, yl), (c[1], d, dl)):
            require(distance(interval, hi+lo) <= 3*U**2*hi and abs(lo) <= U*hi, "tangent split")
        for interval, actual in zip(c[2:], coeffs, strict=True):
            require(distance(interval, actual) < 2*U*actual, "tangent coefficient")
        require(2*d*r < y*(1-4*U), "tangent linear Sterbenz subtraction")
        # p^(j+1) majorizes coefficient j by induction in f'=1+f^2.
        # z can contribute four rounding errors on the longest Estrin
        # path. Allow another ten for coefficients, multiply-adds, the
        # correction and the endpoint. The slope times the low residue
        # is included, leaving only the derivative of the nonlinear tail.
        p = 1 + c[0][1]
        t = p*r
        require(t < Q(1,32), "tangent Taylor domain")
        tail = p*t**10/(1-t)
        derivative = p**2*(1/(1-t)**2 - 1)
        rounding = gamma(14)*p*t**2/(1-t) + 128*U**2*p**2
        budget = tail + derivative*low + reduction*p**2 + rounding
        require(budget < margin*(1-U), f"tangent cell {i+2}")
        largest = max(largest, budget/margin)
    return {"tangent_cell_ratio": (largest, Q(1))}


def origin_interval_bounds(src):
    # Before the last FMA, each exact monomial has a product of rounding
    # factors. The final FMA only rounds the two enclosing values.
    native = (src / "elementary/scalar/native.cpp").read_text(encoding="utf-8")
    series = series_coefficients((src / "elementary/scalar/trig.hpp").read_text(encoding="utf-8"))
    method = body_of(native, "origin_interval")
    atan_guard, common_guard = words(method.split("constexpr double guard = ", 1)[1].split(";", 1)[0])
    x = Q(1, 128)
    tan_tail = Q(1, factorial(11)) + sum(abs(c)/factorial(10-2*i)
                                        for i, c in enumerate(series["tan"]))
    bounds = {}
    for name, row in series.items():
        # Cell zero (floor(64 * RN(1 + |x|)) == 64) implies
        # |x| < 1/64 since 1 + 1/64 is exactly representable.
        z = 4*x*x if name == "atan" else x*x
        guard = atan_guard if name == "atan" else common_guard
        tail = {"sin": z**3/factorial(9), "cos": z**3/factorial(8),
                "tan": z**4*tan_tail/(1-z/2), "atan": z**4/11}[name]
        # Normalize by x^2 for cos and x^3 otherwise. The leading term
        # has 1 or 2 product roundings, an exact cos coefficient or one
        # coefficient rounding, and one FMA. Guard offsets are exact.
        n = 2 if name == "cos" else 4
        a = Q(float(row[1]))
        for b in (a-guard, a+guard):
            require(Q(float(b)) == b, f"{name} exact guard offset")
        # Higher terms have at most three more rounded z factors and
        # three additional rounded Horner steps.
        higher = sum(abs(c)*z**i for i, c in enumerate(row[2:], 1))
        error = abs(row[1])*gamma(n) + higher*gamma(10) + tail
        bounds[f"origin_{name}"] = error, guard*(1-gamma(3))
    return bounds


def phase_bounds(src):
    """Small sine/cosine on the exact n/64 grid, with a Ziv interval."""
    header = (src / "elementary/tables/phase_table.hpp").read_text(encoding="utf-8")
    native = (src / "elementary/scalar/native.cpp").read_text(encoding="utf-8")
    r = Q(1, 128)
    terms = words(header)
    require(len(terms) == 4*1025, "phase grid length")
    for i in range(1025):
        for j, fn in enumerate((g.sin, g.cos)):
            p = 4*i+2*j
            h, l = terms[p:p+2]
            truth = enclose(lambda: fn(g.mpfr(i)/64))
            require(abs(h) <= 1 and abs(l) <= U, f"phase words {i},{j}")
            require(distance(truth, h+l) <= 2*U**2, f"phase table {i},{j}")
    # The rounded center has spacing 1/64. Its subtraction is exact
    # (Sterbenz, or center zero). Away from a small base, |slope*t|
    # is at most half the leading term. The FMA residual then needs
    # only a second-order allowance, including both endpoint additions.
    body = body_of(native, "phase_rotation")
    require(constant(body, "bias") == Q(3*2**45) and ">= 0x1p-6" in body,
            "phase reduction and dominance")
    # Charge coefficient and table rounding, formation of z, both
    # polynomial chains, projection, low-word accumulation and rounding
    # rest +/- margin. The Taylor remainder after degree 7 is <= t^8/8!.
    tail = sum(r**(k-2)/factorial(k) for k in range(2, 8))
    require(tail < Q(51, 100), "phase tail")
    guard = constant(native, "phase_guard")
    floor = constant(native, "phase_floor")
    return {"phase_quadratic": (gamma(32)*tail + r**6/factorial(8), guard*(1-gamma(4))),
            "phase_floor": (128*U**2, floor*(1-gamma(4)))}


def direct_atan_bounds(src):
    """Bound atan(h+t) via the power series for Im log(1+i*(h+t))."""
    table = (src / "elementary/tables/inverse_table.hpp").read_text(encoding="utf-8")
    cells = words(table.split("direct_cells[] {", 1)[1].split("};", 1)[0])
    require(len(cells) == 256*14, "direct atan table")
    worst = Q(0)
    radius = Q(16, 1000)
    for i in range(256):
        level, cell = divmod(i, 64)
        h, value, low, slope, tail, *coeff, guard = cells[14*i:14*i+14]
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
        # Continue the rational recurrence independently of the table.
        # Each subsequent term is bounded by radius**j/j. Use the cell's
        # nonlinear magnitude to charge for coefficients and rounding.
        for k in range(8, 19):
            c.append(-((2*k+2)*h*c[-1]+k*c[-2])*d/(k+2))
        nonlinear = sum(abs(c[j])*t**j for j in range(2, 10))
        omitted = sum(abs(c[j])*t**j for j in range(10, 21)) + radius**21/(21*(1-radius))
        error = omitted + gamma(27)*nonlinear + 10000*U**2
        require(error < guard*(1-gamma(4)), f"direct atan endpoint {i}")
        worst = max(worst, error/guard)

    single = radius**6/(6*(1-radius)) + gamma(20)*2
    short = (src / "elementary/scalar/single/angles.cpp").read_text(encoding="utf-8")
    return {"direct_atan": (worst, Q(1)),
            "float_atan": (single, constant(short, "float_atan_guard"))}


def scalar_bounds(src=SRC):
    """Check the independent scalar FMA grids and all three log bases."""
    backend = src / "elementary/kernels"
    table = (backend.parent / "tables/scalar_tables.hpp").read_text(encoding="utf-8")
    kernel = (src / "elementary/scalar/fma.hpp").read_text(encoding="utf-8")
    shared = (src / "core/backend/tables/fused_tables.hpp").read_text(encoding="utf-8")
    checks = {"origin": origin_bound(src),
              "scaled_exp": scaled_exp_bound(table, backend),
              "scalar_expm1": minus_one_bound(table, kernel),
              **scalar_pow_bound(src, kernel),
              **float_power_bounds(src), **direct_atan_bounds(src), **float_rotation_bounds(src),
              **native_rotation_bounds(src), **origin_interval_bounds(src),
              **phase_bounds(src), **tangent_cell_bounds(src)}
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
        if natural:
            require([1024*u + h for u, h in zip(inverse, heads)] == array(shared, "packed"),
                    "scalar and vector log reductions agree")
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
    """Relative error before narrowing a small-argument binary64 polynomial."""
    text = (src / "elementary/scalar/single/small.hpp").read_text(encoding="utf-8")
    u = Q(1, 2**24)
    r = constant(text, "log_radius")
    z = constant(text, "odd_radius")**2
    require(0 < r <= Q(1, 1024) and 0 < z <= Q(1, 1024), "single series domains")
    tiny = constant(text, "linear_limit")
    identity = constant(text, "odd_limit")
    require(Q(1, 2**32) <= tiny < u and Q(1, 2**24) <= identity, "normal corrections")
    require(tiny/(2*(1-tiny)) < u/2 and identity**2 < u/2, "round to input")
    for base, scale in zip((2, 10), words(text.split("constexpr double scale =")[1].split(";", 1)[0]),
                           strict=True):
        actual = enclose(lambda: 1/g.log(g.mpfr(base)))
        require(distance(actual, scale) <= U*Q(3, 2) and abs(scale) < Q(3, 2), "linear scale")

    # At least 2^-24 separates one from any distinct binary32 input.
    # For the other arguments the identity branches keep the remaining
    # polynomials away from zero. Their outputs are normal in binary32.
    require(tiny < Q(1, 2**24) and identity <= Q(1, 2**12), "single series outputs")
    guard = constant(text, "series_guard")
    margin = re.search(r"series_margin\s*=\s*1u\s*<<\s*(\d+)", text)
    require(margin is not None, "single series margin")
    limit = 2**int(margin[1])
    # The two-precision gap is 29 bits. A relative uncertainty times
    # 2^53 bounds the distance in binary64 spacings of the candidate.
    require(guard * 2**53 / (1 - guard) < limit < 2**28, "single midpoint distance")

    # Factor out x and the exact log-base conversion. Each coefficient
    # of the log or expm1 polynomial is <= 1 in magnitude. The positive
    # series majorant is <= 1/(1-r) and the exact quotient is >= 1-r.
    # Charge the stored scale, coefficient divisions and separate multiply
    # and add operations. A fused operation only shortens the longest path.
    even = (r**4/5 + gamma(20)) / (1-r)**2

    # sin and atan alternate. The positive asin tail starts at 35/1152.
    # For tan multiply P7 by cos. The terms through x^7 cancel against
    # sin, leaving its x^9 remainder and four cosine remainders.
    tan = (Q(1, factorial(9)) + Q(1, factorial(8)) + Q(1, 3*factorial(6)) +
           Q(2, 15*factorial(4)) + Q(17, 315*factorial(2))) / (1-z/2)
    tail = max(Q(1, 9), Q(35, 1152)/(1-z), tan)
    # After factoring out x the exact function is >= 1-z. Include the
    # repeated squarings in the bound on the longest non-fused path.
    odd = (tail*z**4 + gamma(24)/(1-z))/(1-z)
    checks = {"small_series": (even, guard), "small_odd": (odd, guard)}
    for name, (error, budget) in checks.items():
        require(error < budget, name)
    return checks


def tangent_hyperbolic_bound(src=SRC):
    """Use f' = 1 - f^2 to bound the Taylor remainder at all 257 centres."""
    text = (src / "elementary/tables/hyperbolic_series.hpp").read_text(encoding="utf-8")
    cells = words(text.split("tanh_cells[] {", 1)[1].split("};", 1)[0])
    require(len(cells) == 257*13, "tanh table length")
    radius = Q(1, 64)
    largest = Q(0)
    for i in range(257):
        h, y, yl, d, dl, *tail = cells[13*i:13*(i+1)]
        require(h == Q(i, 32), "tanh center")
        if i:
            require(2*d*radius < y*(1-2*U), "tanh leading subtraction")
        # Each coefficient is bounded by 1, by induction in the
        # recurrence. Propagate the centre enclosure exactly through
        # degree 13 and sum the remaining geometric majorant.
        c = [enclose(lambda: g.tanh(g.mpfr(h)))]
        for k in range(13):
            left = right = Q(k == 0)
            for j in range(k+1):
                p = [a*b for a in c[j] for b in c[k-j]]
                left, right = left-max(p), right-min(p)
            c.append((left/(k+1), right/(k+1)))
        for enclosure, hi, lo in ((c[0], y, yl), (c[1], d, dl)):
            require(distance(enclosure, hi+lo) <= 3*U**2*abs(hi) and abs(lo) <= U*abs(hi),
                    "tanh split")
        for enclosure, value in zip(c[2:10], tail, strict=True):
            require(distance(enclosure, value) <= 2*U*abs(value), "tanh coefficient")
        omitted = sum(max(map(abs, c[k]))*radius**k for k in range(10,14))
        omitted += radius**14/(1-radius)
        lower = (y-d*radius)*(1-U) if i else radius
        computed = sum(abs(v)*radius**k for k, v in enumerate(tail, 2))
        largest = max(largest, (omitted+gamma(14)*computed)/lower + 256*U**2)
    return largest


def inverse_hyperbolic_bound(src=SRC):
    """Check the constant, slope, every Taylor coefficient and the whole cell radius."""
    text = (src / "elementary/tables/hyperbolic_series.hpp").read_text(encoding="utf-8")
    largest = Q(0)
    for name, count in (("asinh", 256), ("acosh", 512), ("atanh", 385)):
        cells = words(text.split(name + "_cells[] {", 1)[1].split("};", 1)[0])
        require(len(cells) == 13*count, name + " table length")
        for i in range(count):
            h, y, yl, d, dl, *tail = cells[13*i:13*(i+1)]
            level, cell = divmod(i, 64)
            if name == "atanh":
                width = Q(1, 256 * 2**level)
                center = 1 - (255-2*cell)*width
                a, b, c, alpha = 1-h*h, -2*h, -1, Q(1)
                nearest = 1-h
            else:
                cos = name == "acosh"
                width = Q(2**level, 2048 if cos else 128)
                center = (1 if cos else -1) + (129+2*cell)*width
                a, b, c, alpha = h*h + (1 if not cos else -1), 2*h, 1, HALF
                nearest = h-1 if cos else 1 / ((d+dl)*(1+8*U**2))
            if not i and name != "acosh":
                center, width = 0, 2*width
            require(h == center, name + " dyadic center")
            # Rounding 1 +/- x can move an endpoint by one spacing.
            radius = width*(1+512*U)
            require(not h or (2*radius < h and 2*d*radius < y*(1-2*U)), name + " exact subtraction")
            exact = enclose(lambda: getattr(g, name)(g.mpfr(h)))
            require(distance(exact, y+yl) <= 3*U**2*y and abs(yl) <= U*y, name + " value")
            slope = d+dl
            check = a*slope if name == "atanh" else a*slope**2
            require(abs(check-1) < 6*U**2 and abs(dl) <= U*d, name + " slope")
            # The differential equation determines each nonconstant
            # coefficient divided by f'(h) as a rational number.
            p, q = Q(0), Q(1)
            for k, v in enumerate(tail):
                t = -(b*(k+alpha)*(k+1)*q + c*k*(k-1+2*alpha)*p) / (a*(k+1)*(k+2))
                require(abs(v-slope*t) <= 2*U*abs(slope*t), name + " coefficient")
                p, q = q, t
            # Factor the derivative into two inverse square roots or
            # two simple poles. For atanh, the two positive distances
            # are 1-h and 1+h. Partial fractions bound each coefficient
            # of f' by slope / nearest**k in all three cases.
            rho = radius / nearest
            require(0 < rho < Q(1, 32), name + " Taylor radius")
            degree = 10 if h else 11  # odd at the origin
            omitted = slope*(1+8*U**2)*radius*rho**(degree-1)/(degree*(1-rho))
            computed = sum(abs(v)*radius**k for k, v in enumerate(tail, 2))
            # At zero divide the series by t before taking the maximum.
            # Otherwise lower-bound the leading FMA on the entire cell.
            lower = (y-d*radius)*(1-U) if h else radius
            error = (omitted + computed*gamma(14))/lower + 256*U**2
            largest = max(largest,error)
    return largest


def complex_pair_bounds(src=SRC):
    """Four binary64 directions used in scalar complex rotations."""
    kernel = src / "elementary/kernels"
    pair = (kernel / "avx2/complex_pair.hpp").read_text(encoding="utf-8")
    # trig_bounds and hyperbolic_bounds verify all the table pairs.
    # Relative to the final value, control |f| and |r*g| separately.
    # For non-axis circular cells the nearest nonzero centre is pi/512.
    t = angle_reduction((kernel / "trig_kernel.hpp").read_text(encoding="utf-8"))
    r = Q(1, 64)
    pi = enclose(g.const_pi)
    first = enclose(lambda: g.sin(g.mpfr(pi[0])/512))[0]
    require(t < Q(1, 320) and first - t > Q(1, 350), "circular cell minimum")
    # On nonzero sinh cells |r*g|/|sinh(x)| is largest at x=1/64.
    # On the first cell f=0, and at all other centres |f|<=2.01|value|.
    ratio = r*enclose(lambda: g.cosh(2*g.mpfr(r)))[1]/enclose(lambda: g.sinh(g.mpfr(r)))[0]
    require(ratio < Q(1001, 1000) and 2*enclose(lambda: g.cosh(g.mpfr(r)))[1] < Q(201, 100),
            "hyperbolic rotation weights")

    def tail(x, f, rg):
        # The first and second powers have explicit product residuals.
        # The first uncorrected terms are g*r^3/6 and f*r^4/24.
        # At most 32 roundings through the powers, Taylor FMAs, table
        # factors, low-word accumulation and renormalization.
        mass = (rg*x*x/6 + f*x**4/24)/(1-x*x)
        truncation = (rg/factorial(11) + f/factorial(10))*x**10/(1-x*x)
        return gamma(32)*mass + truncation + 512*U**2

    # For a non-axis cell include the small first subtraction even
    # if its result does not dominate the middle pi/2 limb. For a
    # retained axis component |sin(t)|>=2^-14 the usual reduction bound
    # applies. A tiny cosine in the tangent denominator only needs an
    # absolute bound. At centre zero the reduction is exact.
    small = gamma(3)*Q(667544, 256)*Q(1, 2**33)
    reduction = max(350*small, Q(2**15, 2**106))
    circle = tail(t, Q(21, 10), Q(11, 10)) + 8*U*t*t + reduction
    sh = tail(r, Q(201, 100), Q(1001, 1000))
    ch = tail(r, 1/(1-r), r/(1-r))
    # d=cosh+cos >= 1/16. Divide the error budget by 1+1/d, since
    # cosh/d <= 1+1/d and the absolute cosine error is at most circle.
    # This also bounds the two-word quotient correction near a pole.
    quotient = (max(sh, circle) + ch + circle)*(1+gamma(128)) + 8192*U**2
    product = (circle + max(sh, ch))*(1+gamma(64)) + 512*U**2
    return {"complex_rotation": (product, constant(pair, "rotation_guard")),
            "complex_tangent": (quotient, constant(pair, "tangent_guard"))}


def hyperbolic_bounds(src=SRC):
    """Relative errors. The log argument may be as close to one as 2^-28."""
    kernel = src / "elementary/kernels"
    header = (kernel / "hyperbolic.hpp").read_text(encoding="utf-8")
    scalar = (src / "elementary/scalar/extended.hpp").read_text(encoding="utf-8")
    native = (src / "elementary/scalar/native_extended.cpp").read_text(encoding="utf-8")
    narrow = (kernel / "single/hyperbolic.hpp").read_text(encoding="utf-8")
    single = constant(narrow, "float_hyperbolic_guard")
    direct = constant(header, "hyperbolic_guard")
    refined = constant(header, "hyperbolic_refined")
    absolute = constant(header, "hyperbolic_floor")
    # The first neglected Taylor terms dominate the rest by a factor
    # greater than 100. Positive coefficients avoid cancellation.
    def coefficients(name):
        text = narrow.split(f" {name}[]", 1)[1].split("{", 1)[1].split("}", 1)[0]
        values = []
        for expression in text.split(","):
            # Check the actual binary64 value, including any edited numerator.
            p, slash, q = expression.partition("/")
            values.append(Q(float(p)/float(q) if slash else float(p)))
        return values

    for name, offset in (("odd", 1), ("even", 0)):
        coeffs = coefficients(name)
        require(len(coeffs) == 10, "hyperbolic Taylor degree")
        for i, value in enumerate(coeffs):
            require(abs(value*factorial(2*i+offset)-1) <= U, "hyperbolic Taylor coefficient")
    series = Q(2**20, factorial(20))*Q(101, 100) + gamma(32)
    # Bound N(z)*cosh(x) - D(z)*sinh(x)/x with z=x^2 in [0,4].
    # D(z)*sinh(x)/x >= D(0). Beyond term 23, majorize each
    # positive series by twice its first omitted term.
    n, d = map(coefficients, ("numerator", "denominator"))
    require(len(n) == len(d) == 6 and min(n+d) > 0, "tanh rational coefficients")
    error = Q(0)
    for k in range(25):
        a = sum(n[i]/factorial(2*(k-i)) for i in range(min(k+1, 6)))
        b = sum(d[i]/factorial(2*(k-i)+1) for i in range(min(k+1, 6)))
        if k < 11:
            require(a == b, "tanh convergent order")
        error += 4**k * (abs(a-b) if k < 24 else 2*(a+b))
    rational = error/d[0] + gamma(64)
    # Exact n/32 reduction. The leading two terms and the quadratic
    # term for sinh/cosh are compensated. Uncompensated terms start
    # at r^3. |r|/tanh(n/32+r) <= 1.001 for all nonnegative inputs.
    grid = (kernel / "hyperbolic_grid.hpp").read_text(encoding="utf-8")
    table = (kernel.parent / "tables/hyperbolic_table.hpp").read_text(encoding="utf-8")
    r = Q(1, 64)
    require(r/enclose(lambda: g.tanh(g.mpfr(r)))[0] < Q(1001, 1000), "shifted condition number")
    for name, functions in (("sinh_cosh_grid", (g.sinh, g.cosh)), ("tanh_grid", (g.tanh,))):
        words_ = array(table, name)
        size = len(functions)
        require(len(words_) == 2*size*257, "hyperbolic grid length")
        for i in range(257):
            for j, fn in enumerate(functions):
                exact = enclose(lambda: fn(g.mpfr(i)/32))
                hi = words_[2*size*i+j]
                lo = words_[2*size*i+j+size]
                require(abs(lo) <= U*hi and distance(exact, hi+lo) <= 2*U**2*hi, name)
    # |coefficient| < 1 for the omitted tanh terms by the recurrence
    # y'=1-y^2. The smallest possible magnitude of a positive result
    # is handled by first cancelling |r| in the remainder estimates.
    omitted = r**14/(1-r*r) + 4*r**10/factorial(10)
    grid_bound = gamma(32)*r*r*Q(35, 100) + omitted + 512*U**2
    # A perturbation of u=expm1(x) is not amplified by the final
    # formula: u*f'(u)/f(u) is in [0,1] in each of the three cases.
    # For log(u) preserve the low word of u through the correction.
    # The two-word product, root and quotient each use fewer than
    # 32 rounded low-order terms. Allow 512 u^2 absolute at log(1+eps).
    budgets = power_bounds(src)
    delta = max(budgets[k][0] for k in ("log", "expm1")) * U
    floor = 512 * U**2
    first = delta*(1+gamma(32)) + floor*(1+2**29)
    second = budgets["refined"][0]*U + floor
    check_margins(header, {"hyperbolic": first})
    # The small argument switch uses t^2 <= 2^-56. The saturation
    # switch uses 1-tanh(20) < 2*exp(-40), inside the predecessor gap.
    require(Q(1, 2**56) < U/2 and 2*enclose(lambda: g.exp(-40))[1] < U/2,
            "hyperbolic switches")
    require(enclose(lambda: g.exp(-80))[1] < Q(1, 2**115), "sinh/cosh reciprocal")
    # The one-word scalar float path omits terms starting at r^8
    # relative to the result. In the first nonzero grid cell the
    # cancellation factor is largest. The centre is at most twice x,
    # and |r| <= x. Include rounding both interval endpoints.
    short = 4 * (gamma(32) + r**8/(1-r*r))
    # Binary32 squares are exact in binary64. Near x=1 so is x*x-1.
    # Allow six roundings in constructing the argument of log and
    # two more for propagating the perturbation through log. Here
    # acosh(1+2^-23) is the smallest positive result. asinh and atanh
    # use this path only for x >= 1/64.
    small = min(enclose(f)[0] for f in (lambda: g.acosh(1 + g.mpfr(2)**-23),
                                       lambda: g.asinh(g.mpfr(1)/64),
                                       lambda: g.atanh(g.mpfr(1)/64)))
    require(small > Q(1, 2049), "short inverse hyperbolic minimum")
    inverse = 2049*gamma(8) + delta + gamma(8)
    # In the packed Taylor sum, |f(n/32)|/f(x) < 2.01 and
    # |r*g(n/32)|/f(x) < 1.01. The maximum for sinh with negative r
    # occurs at the left end of cell 1, since coth(x) decreases. For
    # cell 0 use |r|/sinh(r) <= 1. The leading word differs from f(x)
    # by less than 0.001 relative. Each tail contribution goes through
    # at most 11 roundings, including forming r^2 and its powers.
    require(2*enclose(lambda: g.cosh(g.mpfr(r)))[1] < Q(201, 100) and
            enclose(lambda: g.cosh(2*g.mpfr(r)))[1] < Q(101, 100), "hyperbolic cell weights")
    tail = r*r*(Q(201, 100)*Q(501, 1000) + Q(101, 100)*Q(167, 1000))
    require(tail < Q(1, 1000), "hyperbolic head magnitude")
    packed = (tail*gamma(11) + 4*r**10/factorial(10) + 256*U**2)*Q(1000, 999)
    # Native binary32 reuses the three degree-nine series, retaining
    # only the high words. For tanh the centre value is at most twice
    # tanh(x) by concavity and |r|/tanh(x) < 1.001. For sinh and cosh
    # use the weights proved above. After factoring |r| from each
    # nonconstant term the sum of absolute weights is below four.
    # A path through the polynomial uses fewer than 20 roundings,
    # counting table errors, the two powers of r and the final FMAs.
    weight = Q(201, 100) + Q(101, 100)/(1-r)
    require(weight < 4, "narrow hyperbolic conditioning")
    narrow_series = 4 * (gamma(20) + r**9/(1-r))
    short_guard = constant(scalar, "short_hyperbolic_guard")
    inverse_guard = constant(native, "narrow_inverse_guard")
    # All accepted values are normal in binary32. In binary64
    # spacings the relative radius costs at most 2^53 times itself.
    # Allow a further factor of two for the candidate's own error.
    for radius in (short_guard, inverse_guard):
        window = radius * 2**54
        require(window.denominator == 1 and 1 <= window < 2**28, "hyperbolic midpoint window")
    results = {"float_hyperbolic": (max(series, rational), single),
               "short_hyperbolic": (short, short_guard),
               "narrow_hyperbolic": (narrow_series, short_guard),
               "short_inverse": (inverse, constant(scalar, "short_inverse_guard")),
               "native_tanh": (tangent_hyperbolic_bound(src), constant(native, "native_tanh_guard")),
               "narrow_inverse": (gamma(32), inverse_guard),
               "native_inverse": (inverse_hyperbolic_bound(src), constant(native, "native_inverse_guard")),
               "native_hyperbolic": (packed, constant(native, "native_hyperbolic_guard")),
               "hyperbolic_grid": (grid_bound, constant(grid, "hyperbolic_grid_guard")),
               "hyperbolic": (first, direct), "hyperbolic_refined": (second, refined),
               "hyperbolic_floor": (floor, absolute), **complex_pair_bounds(src)}
    for name, (error, margin) in results.items():
        require(error < margin, f"{name} endpoint guard")
    return results


def cube_bounds(src=SRC):
    """Absolute errors on the normalized cube-root interval [1, 2]."""
    kernel = src / "elementary/kernels"
    source = (kernel / "cube.hpp").read_text(encoding="utf-8")
    table = (kernel.parent / "tables/cube_table.hpp").read_text(encoding="utf-8")
    seed = constant(source, "cube_seed_guard")
    step = constant(source, "cube_step_guard")
    inv, base, terms = (array(table, "cube_" + s) for s in ("inverse", "base", "series"))
    require((len(inv), len(base), len(terms)) == (16, 48, 6), "cube table dimensions")
    require(all((e * 43691) >> 17 == e // 3 for e in range(2048)), "cube exponent reduction")
    for exponent in range(1,255):
        q, r = divmod(exponent+2,3)
        require(3*(q-43)+r == exponent-127 and -126 <= q-43 < 127, "binary32 cube power of two")
    for i, reciprocal in enumerate(inv):
        center = Q(33 + 2 * i, 32)
        require(abs(reciprocal * center - 1) <= U, "cube center reciprocal")
        for j in range(3):
            value = enclose(lambda: g.cbrt(g.mpfr(center) * 2**j))
            require(distance(value, base[i + 16 * j]) <= U * value[0], "cube base")
    coefficient = Q(1, 3)
    for k, term in enumerate(terms, 1):
        require(abs(term - coefficient) <= U * abs(coefficient), "cube coefficient")
        coefficient *= Q(1 - 3 * k, 3 * (k + 1))
    # The relative distance to a center is at most 1/33 and subtraction
    # is exact. Coefficients decrease in absolute value. Charge two
    # roundings per t, the table entries and non-fused Estrin path.
    # For the native binary32 path, write t = d * reciprocal * 2^-23,
    # where |d| <= 2^18. Squaring d is exact. Each term absorbs at
    # most six reciprocal errors and six multiplications at compile
    # time, plus the root, coefficient, product and six fused steps.
    offset = 2**23 // (2*len(inv))
    require(offset**2 < 2**53 and 3*len(terms)+3 <= 32, "cube mantissa offset")
    require((seed*2**53).denominator == 1 and 1 <= seed*2**53 < 2**28,
            "cube midpoint window")
    t = Q(1, 33)
    initial = 2 * (abs(coefficient) * t**7 + gamma(32)) / (1 - t)
    # If r is within seed of the root v, the exact Newton error is
    # (r-v)^2*(2*r+v)/(3*r^2). The split product is exact. m and
    # r^3 differ by <= 13*seed, so arithmetic on the residual, division
    # and endpoints costs <= gamma(16)*(13*seed+64u) in absolute units.
    require(seed < Q(1, 2**32), "cube Newton domain")
    refined = 3 * seed**2 + gamma(16) * (13 * seed + 64 * U)
    require(initial < seed and refined < step, "cube root endpoints")
    require(4 * seed < Q(1, 2**24) and 4 * step < U, "one cube midpoint per interval")
    return {"cube_seed": (initial, seed), "cube_step": (refined, step)}


def wide_constants(src=SRC):
    source = (src / "elementary/refinement/wide.cpp").read_text(encoding="utf-8")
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
    for name, (error, guard) in {**fused_bounds(), **scalar_bounds(), **float_small_bounds(), **cube_bounds(), **hyperbolic_bounds()}.items():
        print(f"{name:12} endpoint budget / guard <= {upper(error/guard)} < 1")
