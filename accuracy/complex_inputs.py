"""Reproducible complex inputs and independent MPC rounding references."""
import math

import gmpy2 as g
import numpy as np

from .extended import complex_cases, rounded_complex, rounded_components


def arithmetic_cases(dtype, count):
    """Exercise cancellation, subnormal results and finite overflow."""
    info = np.finfo(dtype)
    real = info.dtype.type
    rng = np.random.default_rng(539877)

    def pair(x, y):
        return np.column_stack((x, y)).astype(real).view(dtype).ravel()

    def wide():
        n = max(63, count // 8)
        exponents = rng.integers(info.minexp-info.nmant+1, info.maxexp, (2, n))
        magnitudes = np.ldexp(rng.uniform(.5, 1., (2, n)), exponents)
        return pair(*(magnitudes*rng.choice([-1., 1.], magnitudes.shape)))

    x, y = (pair(*rng.uniform(-2., 2., (2, count))) for _ in range(2))
    close = x[:max(1, count // 4)]
    adjacent = np.nextafter(close.real, real(0))
    a = np.r_[x, close, close]
    b = np.r_[y, pair(adjacent, close.imag), pair(close.imag, adjacent)]
    left, right = wide(), wide()
    # (1+eps)*1.5 is an exact midpoint. The product of the two
    # subnormal components decides the last bit even at this scale.
    eps, least = float(info.eps), float(info.smallest_subnormal)
    special = [
        (complex(1.+eps, least), complex(1.5, least)),
        (complex(1.+eps, -least), complex(1.5, least)),
        (complex(1.+eps, least), complex(least, 1.5)),
        (complex(1.+eps, 1.), complex(1.-eps, 1.)),
        (complex(least, least), .5+.5j), (complex(info.max, info.max), 2.+2j),
        (complex(1.+eps, 1.), 1.+1.j), (complex(-0., 0.), -1.-2.j),
        (complex(0., -0.), complex(-1., -0.)), (-1.-2.j, -1.-2.j),
        (complex(least, 0.), complex(-least, -0.)),
    ]
    p, q = np.asarray(special, dtype).T
    left, right = np.r_[left, p], np.r_[right, q]

    def targets(z, w, precision):
        with g.context(precision=precision):
            u, v = ([g.mpc(complex(t)) for t in data] for data in (z, w))
            return (rounded_complex((s*t for s, t in zip(u, v)), dtype),
                    rounded_complex((s/t for s, t in zip(u, v)), dtype))

    regular = targets(a, b, 320)
    extreme = targets(left, right, 4*info.maxexp + 320)
    order = rng.permutation(len(a) + len(left))
    args = np.r_[a, left][order], np.r_[b, right][order]
    for name, base, tail in zip(("multiply", "divide"), regular, extreme):
        yield name, args, np.r_[base, tail][order]


def power_cases(dtype, count):
    rng = np.random.default_rng(753)
    info = np.finfo(dtype)
    # Noninteger powers on both lips of the negative real axis, exact
    # midpoint powers, and a nearly cancelled phase of order t^4.
    t = 2.**-65
    cases = [
        (complex(-2., 0.), .5), (complex(-2., -0.), .5), (2j, .5),
        (1.25-1j, 9.), (-.625-1.5j, 15.), (3+8j, complex(8., t)),
        (8+3j, complex(8., t)), (8+3j, complex(8., info.tiny)),
        (-1.127076268196106-1.9535020589828491j, -9.),
        (-4.388491630554199-3.4591403007507324j, 6.487492561340332-9.09031867980957j),
        (1.418249487876892+1.0256242752075195j, 190.37860107421875+95.7329330444336j),
        (-.24929627776145935-.9684272408485413j, -255.9477081298828),
        (273712142090240.+5.700745187324149e-15j, .3749260902404785+.6142750382423401j),
        (complex(1., t), complex(t, -2.)), (1+1j, 1+1j),
        (complex(1., 3*info.smallest_subnormal), complex(-.5, 3*info.smallest_subnormal)),
        (complex(3., info.tiny), complex(.5, info.tiny)),
        (complex(-info.max, info.tiny), 8.), (complex(info.max, -info.tiny), 4.),
        (.4693126380443573-.8830320835113525j, 3111845632.-1.e-39j),
    ]
    if dtype == np.complex128:
        # The phase exceeds the range of a signed 32-bit quotient.
        cases.append((.42941585535844917-.9031068725055587j, 9154320676.448544+8.474669465846874e-249j))
    z, w = np.asarray(cases, dtype).T
    with g.context(precision=2*info.maxexp+256):
        edge = rounded_complex((g.mpc(complex(x))**g.mpc(complex(y)) for x, y in zip(z, w)), dtype)
    base, exponent = (rng.uniform(-2., 2., (count, 2)).view(np.complex128).ravel().astype(dtype)
                      for _ in range(2))
    with g.context(precision=320):
        random = rounded_complex((g.mpc(complex(x))**g.mpc(complex(y))
                                  for x, y in zip(base, exponent)), dtype)
    order = rng.permutation(len(edge)+len(random))
    z, w = np.r_[z, base][order], np.r_[w, exponent][order]
    return (z, w), np.r_[edge, random][order]


def wide_power_cases(dtype, count):
    """Keep phase precision even when the real exponential saturates."""
    info = np.finfo(dtype)
    rng = np.random.default_rng(508373)
    size = max(17, count // 64)
    huge = float(info.max)
    pairs = [(2., complex(0., huge)), (complex(1., info.smallest_subnormal), complex(huge, 1.)),
             (complex(-1., info.tiny), complex(-huge, 2.))]

    def exponent():
        return np.ldexp(rng.uniform(-1., 1., size), rng.integers(38, info.maxexp, size))

    x, y, b = rng.uniform(-2., 2., (3, size))
    tiny = np.ldexp(rng.choice([-1., 1.], size),
                    rng.integers(info.minexp-info.nmant, -20, size))
    pairs.extend(zip(x+1j*y, exponent()+1j*exponent()))
    pairs.extend(zip(x+1j*y, exponent()))
    pairs.extend(zip(2.+0.*x, b+1j*exponent()))
    pairs.extend(zip(rng.choice([-1., 1.], size)+1j*tiny, exponent()+1j*b))
    z, w = np.asarray(pairs, dtype).T.copy()

    def components(v, power):
        l, p = g.log(g.mpc(complex(v))), g.mpc(complex(power))
        scale = p.real*l.real - p.imag*l.imag
        phase = p.real*l.imag + p.imag*l.real
        # Keep a finite MPFR exponent for saturation. These samples
        # exclude exact quadrants. Verify that both scaled components
        # are outside the target range whenever the scale is clipped.
        amplitude = g.exp(min(max(scale, -4096), 4096))
        parts = amplitude*g.cos(phase), amplitude*g.sin(phase)
        if scale > 4096 and min(map(abs, parts)) <= 2**info.maxexp:
            raise ArithmeticError("ambiguous overflow after clamping a power")
        return parts

    with g.context(precision=4*info.maxexp + 320):
        return (z, w), rounded_components([components(v, p) for v, p in zip(z, w)], dtype)


ROTATIONS = ("exp", "exp2", "expm1", "sin", "cos", "sinh", "cosh", "tan", "tanh")


def rotation_cases(name, dtype, count):
    rng = np.random.default_rng(9257)
    info = np.finfo(dtype)
    least = float(info.smallest_subnormal)
    half_step = info.minexp - info.nmant - 1
    edge = [0., least, 3*least, info.tiny, 2.*info.tiny, info.eps/4, info.eps/2,
            info.eps, 2.**-25, .125, 1., np.pi/2, 8., 41., float(info.maxexp)]
    if dtype is np.complex64:
        edge.extend([2.**-76, 2.**-74])
    edge += [-x for x in edge]
    data = [complex(x, y) for x in edge for y in edge]
    data.extend([-.34997376799583435-.9367594718933105j,
                 -2.8698592549372254e-42-.000244140625j])

    # When the exact product x*y falls halfway to the least subnormal,
    # the relative sizes of x and y decide the sign of the correction
    # to sin(x)*sinh(y). Include both signs and both orderings.
    n = min(max(count, 65), 1024)
    k = rng.integers(half_step+1, 0, n)
    x = np.ldexp(rng.choice([-1., 1.], n), k)
    y = np.ldexp(rng.choice([-1., 1.], n), half_step-k)
    data.extend(x + 1j*y)
    z = np.asarray(data, dtype)
    rng.shuffle(z)

    def pair(v):
        a = g.mpc(complex(v))
        if name == "exp2":
            # Preserve exact powers of two, including halfway cases.
            f = g.exp2(a.real)
            t = a.imag * ln2
            return f * g.cos(t), f * g.sin(t)
        if name == "expm1":
            if v == 0:
                return a.real, a.imag
            w = g.exp(a)
            return w.real-1, w.imag
        w = getattr(g, name)(a)
        return w.real, w.imag

    with g.context(precision=2*info.maxexp + 320):
        ln2 = g.log(2)
        return z, rounded_components([pair(v) for v in z], dtype)


def root_cases(dtype, count):
    rng = np.random.default_rng(690341)
    info = np.finfo(dtype)
    real = info.dtype.type
    least = info.smallest_subnormal
    edge = [0., least, 3*least, info.tiny, .25, np.nextafter(real(1), real(0)),
            1., np.nextafter(real(1), real(2)), 4., info.max]
    edge += [-x for x in edge]
    points = [complex(x, y) for x in edge for y in edge]
    if dtype is np.complex64:
        points.extend([-.9999999403953552-1.8073308600761758e-38j,
                       8.375285680225756e22+4.589427501786618e-27j])
    else:
        points.extend([.9999999999999999+4.348964796522164e-308j,
                       -3.953915526469204e29-1.4996623731264634e-293j])
    grid = np.asarray(points, dtype)
    with g.context(precision=4*info.maxexp + 128):
        fixed = rounded_complex((g.sqrt(g.mpc(complex(v))) for v in grid), dtype)

    def components(x, y):
        return np.column_stack((x, y)).astype(real).view(dtype).ravel()

    exponents = rng.integers(info.minexp-info.nmant+2, info.maxexp+1, (2, count))
    pairs = np.ldexp(rng.uniform(-1., 1., (2, count)), exponents)
    with np.errstate(over="ignore"):
        z = components(*pairs)
    z = z[np.isfinite(z)]
    with g.context(precision=320):
        random = rounded_complex((g.sqrt(g.mpc(complex(v))) for v in z), dtype)

    # For x = 4^k and y = (2n+1) * 2^k * least, the first term
    # y/(2 sqrt(x)) is a subnormal midpoint. The y^2 term in hypot
    # strictly increases the denominator, so round the magnitude down.
    size = max(65, count // 8)
    k = rng.integers(0, info.maxexp // 2, size)
    n = rng.integers(0, 1 << (info.nmant-1), size)
    sign = rng.choice([-1., 1.], size)
    root = np.ldexp(1., k)
    major, minor = root, n.astype(real) * least
    ties = components(sign * root * root, np.ldexp(2.*n+1., k+info.minexp-info.nmant))
    exact = components(np.where(sign > 0, major, minor), np.where(sign > 0, minor, major))
    order = rng.permutation(len(grid)+len(z)+len(ties))
    return np.r_[grid, z, ties][order], np.r_[fixed, random, exact][order]


def inverse_cases(name, dtype, count):
    rng = np.random.default_rng(823255)
    info = np.finfo(dtype)
    real = info.dtype.type
    edge = [0., info.smallest_subnormal, 3 * info.smallest_subnormal, info.tiny,
            2.**-80, .75, np.nextafter(real(1), real(0)), 1., np.nextafter(real(1), real(2)),
            1.5, 8., info.max]
    if dtype is np.complex128:
        edge.extend([2.**-1000, 2.**-161, 2.**-160, 2.**160, 2.**161])
    edge += [-x for x in edge]
    data = [complex(x, y) for x in edge for y in edge]
    data.extend(rng.uniform(-12., 12., (count, 2)).view(np.complex128).ravel())
    phi = rng.uniform(-np.pi, np.pi, max(127, count // 8))
    data.extend(np.cos(phi) + 1j*np.sin(phi))
    z = np.asarray(data, dtype)
    rng.shuffle(z)

    def reference(v):
        x, y = (v.imag, v.real) if name == "atanh" else (v.real, v.imag)
        # At x = 1 the cubic correction to y/2 can decide which way to
        # round a subnormal half step, even below the 2000th bit.
        tiny = name in ("atan", "atanh") and abs(x) == 1 and 0 < abs(y) < 2.*info.tiny
        if tiny:
            with g.context(precision=2*info.maxexp + 128):
                w = getattr(g, name)(g.mpc(complex(v)))
                return w.real, w.imag
        w = getattr(g, name)(g.mpc(complex(v)))
        return w.real, w.imag

    with g.context(precision=384):
        pairs = list(map(reference, z))
    return z, rounded_components(pairs, dtype)


def log_cases(name, dtype, count):
    rng = np.random.default_rng(2842)
    info = np.finfo(dtype)
    edge = [0., -0., info.smallest_subnormal, 3*info.smallest_subnormal, -info.tiny,
            2.**-53, 2.**-24, .125, -.25, .5,
            np.nextafter(info.dtype.type(1), info.dtype.type(0)), 1., -1., -2., 2., 8., info.max]
    data = [complex(x, y) for x in edge for y in edge]
    data.extend([.125+.25j, 1.828492775214234-.8720612895625748j,
                 complex(2.**-53, info.tiny), .20919574797153473+.9778738021850586j,
                  complex(info.tiny, math.sqrt(info.smallest_subnormal))])
    theta = rng.uniform(-np.pi, np.pi, 257)
    data.extend(np.cos(theta) + 1j*np.sin(theta) - (name == "log1p"))
    small = np.exp2(-np.arange(4, 1-info.minexp//2, 5))
    data.extend(-.5*small*small + 1j*small if name == "log1p" else 1 + 1j*small)
    data.extend(rng.uniform(-2., 2., (min(count, 1027), 2)).view(np.complex128).ravel())
    z = np.asarray(data, dtype)
    rng.shuffle(z)
    with g.context(precision=2*info.maxexp + 320):
        divisor = g.log(int(name[3:])) if name in ("log2", "log10") else 1

        def reference(v):
            a = g.mpc(complex(v))
            if name == "log1p":
                a = g.mpc(1+a.real, a.imag)
            t = g.log(a)
            return g.mpc(t.real/divisor, t.imag/divisor)

        ref = rounded_complex(map(reference, z), dtype)
    return z, ref


def tangent_cases(name, dtype, count):
    rng = np.random.default_rng(1919)
    random = rng.uniform(-8., 8., (count, 2)).view(np.complex128).ravel()
    info = np.finfo(dtype)
    poles = np.pi * (np.arange(-16, 16) + .5)
    near = [complex(x, y) for x in np.r_[poles, np.nextafter(poles, 0.)]
            for y in (0., -0., info.smallest_subnormal, -info.tiny, 2.**-50, -.25)]
    tail = [complex(x, y) for x in (0., -0., info.smallest_subnormal, -.5, 2., 1e20)
            for y in (-375., -40., 8., 41., 53., 352., 371.)]
    z = np.asarray([*random, *near, *tail, -1.0533133192522093-.3483595772451191j,
                    1.1947611029628655+.46241086794370556j], dtype)
    if name == "tanh":
        z = np.asarray([complex(v.imag, v.real) for v in z], dtype)
    rng.shuffle(z)
    with g.context(precision=384):
        ref = rounded_complex((getattr(g, name)(g.mpc(complex(v))) for v in z), dtype)
    return z, ref


def increment_cases(dtype, count):
    """Approach exp(x)*cos(y) == 1 from both sides of the real root."""
    rng = np.random.default_rng(439)
    info = np.finfo(dtype)
    real = info.dtype.type
    n = min(count, 1024)
    small = np.geomspace(2.**(-64 if dtype is np.complex64 else -490), .5, n, dtype=real)
    exponents = np.arange(1, 74 if dtype is np.complex64 else 539, dtype=real)
    y = np.r_[small, np.exp2(-exponents), rng.uniform(.0, 1.55, n).astype(real)]
    with g.context(precision=512):
        x = np.array([float(-g.log(g.cos(g.mpfr(float(t))))) for t in y], real)
    data = [v + 1j*y for v in (np.nextafter(x, real(-np.inf)), x, np.nextafter(x, real(np.inf)))]
    z = np.concatenate(data)
    rng.shuffle(z)

    def components(value):
        w = g.exp(g.mpc(complex(value)))
        return w.real - 1, w.imag

    # For y^2/2 half the least subnormal, a term of order y^4
    # can still change which way to round the real component.
    with g.context(precision=2*info.maxexp+512):
        return z, rounded_components([components(v) for v in z], dtype)


def polar_cases(dtype, count):
    """Share MPFR results across the real and complex polar APIs."""
    rng = np.random.default_rng(155590)
    info = np.finfo(dtype)
    f = info.dtype.type

    def pair(x, y):
        return np.column_stack((x, y)).astype(f).view(dtype).ravel()

    def tiny():
        return np.ldexp(rng.uniform(-3, 3, count), info.minexp).astype(f)

    fixed = np.asarray([
        0., -0., 1., -1., .5, -.5, 5., -1.25, np.inf, -np.inf, np.nan,
        info.max, -info.max, info.tiny, -info.tiny, info.smallest_subnormal,
        -info.smallest_subnormal, np.nextafter(f(1), f(0)), np.nextafter(f(1), f(2)),
    ], f)
    with np.errstate(under="ignore", over="ignore"):
        x, y = np.ldexp(
            rng.uniform(-1., 1., (2, count)),
            rng.integers(info.minexp-info.nmant+1, info.maxexp+1, (2, count)),
        ).astype(f)
        z = pair(*rng.uniform(-2., 2., (2, count)))
        e = rng.integers(info.minexp-info.nmant, info.maxexp-1, count)
        u, v = rng.uniform(-np.pi, np.pi, (2, count))
        k = rng.integers(0, info.nmant+2, count)
        data = np.concatenate([
            pair(np.repeat(fixed, len(fixed)), np.tile(fixed, len(fixed))),
            z, pair(x, y), pair(x, np.nextafter(x, y)), pair(x, np.ldexp(x, -k)),
            pair(np.ldexp(np.cos(u), e), np.ldexp(np.sin(u), e)),
            pair(tiny(), tiny()), pair(np.cos(v), np.sin(v)),
            pair(x, rng.choice(fixed, count)), pair(rng.choice(fixed, count), y),
        ])
    a, b = np.ascontiguousarray(data.real), np.ascontiguousarray(data.imag)
    for name, component, mp, args in (("hypot", "abs", g.hypot, (a, b)),
                                       ("atan2", "angle", g.atan2, (b, a))):
        # MPFR can round these real operations directly, including at
        # subnormal boundaries where an intermediate double can mislead.
        with g.ieee(info.bits):
            target = np.array([float(mp(g.mpfr(float(x)), g.mpfr(float(y))))
                               for x, y in zip(*args)], dtype=f)
        yield component, (data,), target
        yield name, args, target


def cases(dtype, count, only=None):
    if only in (None, "polar"):
        for name, args, target in polar_cases(dtype, count):
            yield "polar", name, args, target
        if only:
            return
    if only in (None, "arithmetic"):
        for name, args, target in arithmetic_cases(dtype, count):
            yield "binary", name, args, target
        if only:
            return
    for name, _, args, target in complex_cases(dtype, count, components=True):
        yield "regular", name, args, target
    for name in ("asin", "acos", "atan", "asinh", "acosh", "atanh"):
        z, target = inverse_cases(name, dtype, count)
        yield "branch", name, (z,), target
    for name in ROTATIONS:
        z, target = rotation_cases(name, dtype, count)
        yield "rotation", name, (z,), target
    for name in ("log", "log1p", "log2", "log10"):
        z, target = log_cases(name, dtype, count)
        yield "circle", name, (z,), target
    for name in ("tan", "tanh"):
        z, target = tangent_cases(name, dtype, count)
        yield "pole", name, (z,), target
    z, target = increment_cases(dtype, count)
    yield "cancellation", "expm1", (z,), target
    z, target = root_cases(dtype, count)
    yield "scaled", "sqrt", (z,), target
    args, target = power_cases(dtype, count)
    yield "independent", "pow", args, target
    args, target = wide_power_cases(dtype, count)
    yield "wide", "pow", args, target
