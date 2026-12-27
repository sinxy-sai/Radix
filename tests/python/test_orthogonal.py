"""Real economy QR/SVD, relative rank and minimum-norm least squares."""

import inspect

import numpy as np
import pytest

from radix import core, linalg as la


def close(a, b, tol, scale=1.):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol*scale, equal_nan=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (3, 0), (1, 1), (5, 1), (1, 5), (3, 3),
                                   (11, 17), (16, 15), (67, 23), (23, 67), (129, 4), (65, 65)])
def test_orthogonal(dtype, shape):
    m,n = shape
    k = min(m,n)
    rng = np.random.default_rng(m*37+n)
    a = rng.standard_normal(shape).astype(dtype)[::-1, ::-1]
    original = a.copy()
    tol = 32*np.finfo(dtype).eps*np.sqrt(max(m,n,1))
    q, r = la.qr(a)
    u, s, vt = la.svd(a)
    assert q.shape == u.shape == (m,k)
    assert vt.shape == r.shape == (k,n)
    assert s.shape == (k,)
    for v in (q, r, u, s, vt):
        assert v.dtype == dtype and v.flags.c_contiguous
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(np.tril(r,-1), 0)
    close(q.T @ q, np.eye(k), tol)
    close(q @ r, a, tol)
    close(u.T @ u, np.eye(k), tol)
    close(vt @ vt.T, np.eye(k), tol)
    close((u*s) @ vt, a, tol)
    assert np.all(s[:-1] >= s[1:]) and np.all(s >= 0)
    np.testing.assert_array_equal(s, la.svdvals(a))
    close(s, np.linalg.svd(a, compute_uv=False), tol)
    assert la.matrix_rank(a) == k


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,rank", [((0,5), 0), ((5,0), 0), ((7,7), 0), ((3,5), 1), ((9,4), 3),
                                        ((47,6), 4), ((7,53), 7), ((17,9), 9), ((5,5), 5)])
def test_least_squares(dtype,shape,rank):
    rng = np.random.default_rng(7283)
    m,n = shape
    # Orthogonal row and column factors keep all retained singular values separated.
    l = np.linalg.qr(rng.normal(size=(m,rank)))[0]
    r = np.linalg.qr(rng.normal(size=(n,rank)))[0]
    a = ((l*np.arange(1,rank+1)) @ r.T).astype(dtype)
    b = rng.normal(size=(m,3)).astype(dtype)
    tol = 64*np.finfo(dtype).eps*np.sqrt(max(shape))
    u,s,vt = la.svd(a)
    close((u*s) @ vt, a, tol)
    close(u.T @ u, np.eye(min(shape)), tol)
    close(vt @ vt.T, np.eye(min(shape)), tol)
    assert la.matrix_rank(a) == rank
    inv = la.pinv(a)
    assert inv.shape == (n,m)
    close(a @ inv @ a,a,tol)
    close(inv @ a @ inv,inv,tol)
    close(a @ inv,(a @ inv).T,tol)
    close(inv @ a,(inv @ a).T,tol)
    for rhs in (b[:,0],b,b[:,:0]):
        x,err,actual_rank,values = la.lstsq(a,rhs)
        assert actual_rank == rank and x.shape == (n,*rhs.shape[1:])
        assert x.dtype == err.dtype == values.dtype == dtype
        close(x,inv @ rhs,tol)
        np.testing.assert_array_equal(values,s)
        if m > n and rank == n:
            actual = np.atleast_1d(np.sum((a.astype('f8') @ x - rhs)**2,axis=0))
            close(err, actual, tol)
        else:
            assert err.shape == (0,)


@pytest.mark.parametrize("scale", [-970, -480, 0, 480, 970])
@pytest.mark.parametrize("transpose", [False, True])
def test_scaled_columns(scale,transpose):
    rng = np.random.default_rng(7732)
    a = rng.normal(size=(81,9))
    if transpose:
        a = a.T
    b = rng.normal(size=a.shape[0])
    scaled = np.ldexp(a,scale)
    q,r = la.qr(scaled)
    u,s,vt = la.svd(scaled)
    close(q@np.ldexp(r,-scale),a,4e-14)
    close((u*np.ldexp(s,-scale))@vt,a,8e-14)
    close(np.ldexp(la.pinv(scaled),scale),np.linalg.pinv(a),6e-14)
    x,_,rank,_ = la.lstsq(scaled,np.ldexp(b,scale))
    close(x,np.linalg.lstsq(a,b,rcond=None)[0],8e-14)
    assert rank == min(a.shape)


def test_spectrum_limits_and_cutoff():
    f = np.finfo(float)
    m,u = f.max,f.smallest_subnormal
    a = np.diag([u,-m,-1.,0.])
    np.testing.assert_array_equal(la.svdvals(a), [m,1.,u,0.])
    assert la.matrix_rank(a) == 1
    assert la.matrix_rank(a,rcond=0) == 3
    np.testing.assert_array_equal(la.pinv(a,rcond=0), np.diag([np.inf,-1/m,-1,0]))
    a = np.array([[m,m],[m,-m]])
    assert la.matrix_rank(a) == 2
    assert np.all(la.svdvals(a) == np.inf)
    np.testing.assert_array_max_ulp(la.pinv(a),np.sign(a)*(.5/m),maxulp=1)
    close(la.lstsq(a,[m,0.])[0],np.array([.5,.5]),1e-14)
    a = np.diag([2.,.5,.25])
    for rcond,rank in ((0,3),(.125,2),(.25,1),(1,0)):
        assert la.matrix_rank(a,rcond=rcond) == rank
        x,e,k,s = la.lstsq(a,[2.,.5,.25],rcond=rcond)
        assert k == rank and not e.size
        np.testing.assert_array_equal(x,np.arange(3)<rank)
        np.testing.assert_array_equal(la.pinv(a,rcond=rcond)@a,np.diag(x))


def test_two_columns_with_tiny_minors():
    a = np.array([[7., 3.], [5., 15/7]])
    assert la.matrix_rank(a) == 1
    assert la.matrix_rank(a, rcond=0) == 2
    assert la.svdvals(a)[1] > 0
    np.testing.assert_array_equal(la.pinv(a, rcond=0), la.inv(a))
    x, _, rank, _ = la.lstsq(a, a[:, 0], rcond=0)
    assert rank == 2
    np.testing.assert_array_equal(x, [1., 0.])
    a = np.array([[1.e308, 1.e308], [1.e-308, -1.e-308]])
    u, s, vt = la.svd(a)
    assert la.matrix_rank(a, rcond=0) == 2
    np.testing.assert_array_max_ulp(s, np.array([1.e308, 1.e-308])*np.sqrt(2.), maxulp=2)
    np.testing.assert_array_max_ulp((u*s) @ vt, a, maxulp=4)
    for n in (3, 17, 64, 257):
        a = np.tile([7., 3.], (n, 1))
        assert la.matrix_rank(a, rcond=0) == 1
        a[-1] = [5., 15/7]
        for view in (a, a.T, a[::-1, ::-1]):
            assert la.matrix_rank(view, rcond=0) == 2
            u, s, vt = la.svd(view)
            np.testing.assert_allclose((u*s) @ vt, view, rtol=3e-14)
            np.testing.assert_allclose(u.T @ u, np.eye(2), rtol=0, atol=3e-14)
            np.testing.assert_allclose(vt @ vt.T, np.eye(2), rtol=0, atol=3e-14)


@pytest.mark.parametrize("mode", ["auto","scalar"])
def test_identical_columns(mode):
    rng = np.random.default_rng(723)
    with core.execution(simd=mode):
        for m,n in ((3,8),(8,3),(30,30),(100,8)):
            a = np.tile(rng.normal(size=(m,1)),(1,n))
            u,s,vt = la.svd(a)
            close(u.T @ u,np.eye(min(m,n)),6e-14)
            close(vt @ vt.T,np.eye(min(m,n)),6e-14)
            close((u*s)@vt,a,6e-14)
            close(la.lstsq(a,a[:,0])[0],np.full(n,1./n),6e-14)
            assert la.matrix_rank(a) == 1


@pytest.mark.parametrize("mode", ["auto", "scalar"])
def test_deflation_and_nearly_parallel_columns(mode):
    rng = np.random.default_rng(73511)
    with core.execution(simd=mode):
        for m,n in ((3,4),(7,12),(3,48),(25,64),(31,31),(65,31)):
            a = rng.integers(-3,4,(m,2)).astype(float) @ rng.integers(-3,4,(2,n))
            b = rng.normal(size=(m,n))
            b[:,::3] = 0
            for values in (a,b,np.ones((m,n))):
                u,s,vt = la.svd(values)
                close(u.T @ u,np.eye(min(m,n)),2e-13)
                close(vt @ vt.T,np.eye(min(m,n)),2e-13)
                close((u*s)@vt,values,2e-13)
                assert la.matrix_rank(values) == np.linalg.matrix_rank(values)
        a = np.ones((2,2))
        a[0,0] = np.nextafter(1.,2.)
        assert la.matrix_rank(a,rcond=0) == 2 and la.matrix_rank(a) == 1
        assert la.svdvals(a)[1] > 0


def test_decomposition_validation():
    for op in (la.qr,la.svd,la.svdvals,la.pinv,la.matrix_rank):
        assert op.__doc__ and inspect.signature(op)
        with pytest.raises(core.ShapeError):
            op([1.,2.])
        with pytest.raises(TypeError):
            op([[1j]])
        with pytest.raises(ValueError):
            op([[np.nan],[np.inf]])
    for cutoff in (-1.,np.nan,np.inf):
        with pytest.raises(ValueError):
            la.pinv([[1.]],rcond=cutoff)
        with pytest.raises(ValueError):
            la.matrix_rank([[1.]],rcond=cutoff)
        with pytest.raises(ValueError):
            la.lstsq([[1.]],[1.],rcond=cutoff)
    with pytest.raises(core.ShapeError):
        la.lstsq([[1.]],[1.,2.])
    with pytest.raises(core.ShapeError):
        la.lstsq([[1.]],np.ones((1,2,3)))
    with pytest.raises(ValueError):
        la.lstsq([[1.]],[np.inf])
    assert la.lstsq(np.eye(2,dtype='f4'),np.ones(2))[0].dtype == np.float64


@pytest.mark.parametrize("mode", ["auto","scalar"])
@pytest.mark.parametrize("shape", [(12,12),(15,17),(28,13),(13,28),(63,127),(128,47)])
def test_projected_solve(shape,mode):
    m,n = shape
    rng = np.random.default_rng(2023+m)
    a = rng.normal(size=shape)
    with core.execution(simd=mode):
        u,s,v = la.svd(a)
        np.testing.assert_array_equal(la.svdvals(a),s)
        for count in (1,4,11,16,17):
            b = rng.normal(size=(m,count))
            if count == 1:
                b = b[:,0]
            for rcond in (0.,.35,1.):
                x,e,rank,values = la.lstsq(a,b,rcond=rcond)
                np.testing.assert_array_equal(values,s)
                k = int(np.count_nonzero(s>s[0]*rcond))
                assert k == rank
                ref = (v[:k].T/s[:k]) @ (u[:,:k].T@b)
                close(x,ref,1.2e-12)
                if m>n and rank==n:
                    close(e,np.atleast_1d(np.sum((a@x-b)**2,axis=0)),2e-13)
                else:
                    assert not e.size
        b = np.ldexp(rng.normal(size=(m,3)),[800,-800,0])
        x = la.lstsq(a,b)[0]
        close(np.ldexp(x,[-800,800,0]), np.linalg.lstsq(a,np.ldexp(b,[-800,800,0]),rcond=None)[0],
              2e-12)
