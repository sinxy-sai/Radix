"""Reproducible QR, symmetric eigenvalue, SVD and least-squares stress tests."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from radix import core, linalg as la


def difficult(rng, full):
    heights = (2, 3, 5, 6, 8, 11, 14, 16, 25, 32, 47, 65, 123) if full else (3, 16, 31, 65)
    for m in heights:
        widths = (2, 3, 4, 7, 8, 15, 23, 31, 32, 48, 64) if full else (3, 12, 32)
        for n in sorted({*widths, m, max(m//2, 2), m//2+1}):
            a = rng.normal(size=(m,n))
            yield "identical-columns", np.tile(a[:,:1],(1,n))
            yield "identical-rows", np.tile(a[:1],(m,1))
            b = a.copy()
            b[:,:2] = 1
            yield "two-constant", b
            yield "constant", np.ones_like(a)
            yield "rank-two", rng.integers(-3,4,(m,2)).astype(float) @ rng.integers(-3,4,(2,n))
            yield "zero", np.zeros_like(a)
            b = a.copy()
            b[:,0] = np.nextafter(a[:,1],np.inf)
            yield "near-parallel", b
            yield "scaled", a * np.exp2(np.linspace(-550,550,n))
            b = a.copy()
            b[:,::3] = 0
            yield "zero-columns", b
            yield "dense", a


def spectra(rng, full):
    widths = (12, 13, 15, 16, 17, 23, 32, 33, 50, 65, 96, 128) if full else (12, 17, 32)
    powers = (0, 1, 8, 18, 30, 36, 48, 64, 500) if full else (0, 18, 48, 500)
    for n in widths:
        for m in (n, n+2, 2*n+3):
            left = np.linalg.qr(rng.normal(size=(m,n)))[0]
            right = np.linalg.qr(rng.normal(size=(n,n)))[0]
            for power in powers:
                s = np.exp2(np.linspace(0,-power,n))
                a = (left * s) @ right.T
                if n % 2:
                    a = a.T
                yield a, s, rng.normal(size=(a.shape[0],2))


def symmetric_cases(rng, full):
    widths = (2, 3, 4, 7, 8, 9, 15, 16, 17, 25, 32, 33, 48, 64, 97, 128, 193) if full else (3, 16, 41)
    for n in widths:
        a = rng.normal(size=(n,n))
        q = np.linalg.qr(a)[0]
        for d in (np.linspace(-1,1,n), np.geomspace(1,1e-280,n),
                  np.where(np.arange(n)%3, 1., -1.), 1.+1e-14*rng.normal(size=n)):
            b = (q*d)@q.T
            yield "prescribed_eigen", (b+b.T)*.5, np.sort(d)
        yield "tridiagonal", np.diag(np.ones(n-1),1)+np.diag(np.ones(n-1),-1), (
            -2*np.cos(np.pi*np.arange(1,n+1)/(n+1)))
        for exp in (-1000, 0, 1000):
            yield "dense_eigen", np.ldexp(a+a.T,exp), np.ldexp(np.linalg.eigvalsh(a+a.T),exp)


def verify(mode, seed, stress):
    counts, maxima, worst = Counter(), {}, {}

    def record(metric, value, limit):
        if not np.isfinite(value) or value > limit:
            raise AssertionError(f"{mode} {case} {metric} failed with {value}, limit {limit}")
        if value > maxima.get(metric,-1):
            maxima[metric] = float(value)
            worst[metric] = case

    def check(a):
        k = min(a.shape)
        eye = np.eye(k)
        scale = max(np.max(abs(a)),np.finfo(float).tiny)
        q,r = la.qr(a)
        u,s,v = la.svd(a)
        limit = 64*np.finfo(float).eps*max(a.shape)
        record("qr", np.max(abs(q@r-a))/scale, limit)
        record("q_orthogonality", np.max(abs(q.T@q-eye)), limit)
        record("svd", np.max(abs((u*s)@v-a))/scale, limit)
        record("u_orthogonality", np.max(abs(u.T@u-eye)), limit)
        record("v_orthogonality", np.max(abs(v@v.T-eye)), limit)
        if np.any(s[1:]>s[:-1]) or s[-1]<0:
            raise AssertionError(f"unordered spectrum for {case}")
        return u,s,v

    with core.execution(simd=mode):
        for family,a,expected in symmetric_cases(np.random.default_rng(seed+2),stress):
            case = f"{family} {a.shape} max {expected[-1]:.3g}"
            n = len(expected)
            d,q = la.eigh(a)
            if np.any(d[1:] < d[:-1]) or not np.array_equal(d,la.eigvalsh(a)):
                raise AssertionError(f"ordered eigenvalue consistency failed for {case}")
            scale = np.max(abs(expected))
            limit = 64*np.finfo(float).eps*np.sqrt(n)
            record("eigenvalues", np.max(abs((d-expected)/scale)),limit)
            record("eigenvectors", np.max(abs((a/scale)@q-q*(d/scale))),limit)
            record("eigen_orthogonality", np.max(abs(q.T@q-np.eye(n))),limit)
            counts[family] += 1
        for family,a in difficult(np.random.default_rng(seed),stress):
            case = f"{family} {a.shape}"
            check(a)
            counts[family] += 1
        for a,expected,b in spectra(np.random.default_rng(seed+1),stress):
            case = f"spectrum {a.shape} minimum {expected[-1]:.3g}"
            u,s,v = check(a)
            # The input is itself a rounded product. Compare singular
            # values in absolute error relative to the largest.
            record("prescribed_spectrum",np.max(abs(s-expected)),3e-13)
            cutoff = 1.e-4
            k = int(np.count_nonzero(s>s[0]*cutoff))
            ref = (v[:k].T/s[:k]) @ (u[:,:k].T@b)
            x,_,rank,sv = la.lstsq(a,b,rcond=cutoff)
            if k!=rank or not np.array_equal(s,sv):
                raise AssertionError(f"rank or spectrum mismatch for {case}")
            record("projected_solve",np.linalg.norm(x-ref)/max(1.,np.linalg.norm(ref)),1e-10)
            counts["spectrum"] += 1
    return {"mode":mode, "cases":sum(counts.values()), "counts":dict(counts), "max":maxima, "worst":worst}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=9217)
    p.add_argument("--stress",action="store_true")
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    results = [verify(mode,args.seed,args.stress) for mode in ("auto","scalar")]
    for result in results:
        print(result["mode"],result["cases"],result["max"])
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps({"seed":args.seed,"stress":args.stress,"results":results},indent=2)+"\n",
                             encoding="utf-8")


if __name__ == "__main__":
    main()
