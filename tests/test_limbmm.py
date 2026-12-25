import math
import threading
from fractions import Fraction

import numpy as np
import pytest
import torch
import limbmm

rng = np.random.default_rng(7)
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


# ---- A model of the kernel in exact Python integers. GPU results must match it bit for bit. ----
def scale(x, axis):
    """Each value as a 54-bit integer relative to the biggest exponent in its row (axis 2) or column (axis 1)."""
    u = np.ascontiguousarray(x).view(np.uint64)
    e = ((u >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    m = np.where(e > 0, ((u & np.uint64(2**52 - 1)) | np.uint64(2**52)) << np.uint64(1), np.uint64(0)).astype(np.int64)
    top = e.max(axis)
    d = np.minimum(np.expand_dims(top, axis) - e, 63)
    m = np.where(d > 60, 0, (m + ((np.int64(1) << np.minimum(d, 60)) >> 1)) >> np.minimum(d, 60))
    return np.where(u >> np.uint64(63), -m, m).astype(object), top


def rounded(v, ea, eb):
    if ea == 2047 or eb == 2047:
        return math.nan
    if v == 0:
        return 0.0
    if v.bit_length() + ea + eb - 1130 <= 0:  # below the normal range
        return -0.0 if v < 0 else 0.0
    try:
        f = Fraction(abs(v)) * Fraction(2) ** (ea + eb - 2152)
        r = f.numerator / f.denominator
    except OverflowError:
        r = math.inf
    return -r if v < 0 else r


def model(a, b, alpha=1.0, beta=0.0, c=None):
    B, M, K = a.shape
    N = b.shape[2]
    out = None if beta == 0 else c
    for k in range(0, K, 256):
        (sa, ea), (sb, eb) = scale(a[:, :, k:k + 256], 2), scale(b[:, k:k + 256], 1)
        s = np.matmul(sa, sb)
        new = np.empty((B, M, N))
        for i, j, l in np.ndindex(B, M, N):
            w = rounded(s[i, j, l], int(ea[i, j]), int(eb[i, l]))
            if out is not None and not math.isnan(w):
                w = float(Fraction(alpha) * Fraction(w) + (Fraction(beta) if k == 0 else 1) * Fraction(float(out[i, j, l])))
            elif alpha != 1:
                w *= alpha
            new[i, j, l] = w
        out = new
    return out


def same(got, want):
    assert np.array_equal(got.cpu().numpy(), want, equal_nan=True)


def nasty(b, r, c, axis, spread=20, reach=300):
    """Rows (axis 2) or columns (axis 1) of very different sizes, with zeros and a spread inside."""
    x = rng.standard_normal((b, r, c))
    e = rng.integers(-reach, reach, (b, r, 1) if axis == 2 else (b, 1, c)) + rng.integers(-spread, spread, (b, r, c))
    return np.where(rng.random((b, r, c)) < 0.1, 0.0, np.ldexp(x, e))


def test_model_against_exact_math():
    """The documented error bound, checked with fractions. Needs no GPU."""
    u = Fraction(1, 2**53)
    for K in (1, 5, 64, 256):
        for spread in (1, 20, 70):
            a, b = nasty(1, 6, K, 2, spread), nasty(1, K, 6, 1, spread)
            got = model(a, b)
            for i, j in np.ndindex(6, 6):
                exact = sum((Fraction(x) * Fraction(y) for x, y in zip(a[0, i].tolist(), b[0, :, j].tolist())), Fraction(0))
                bound = (1 + u) * K * u * Fraction(np.abs(a[0, i]).max()) * Fraction(np.abs(b[0, :, j]).max()) + u * abs(exact)
                assert abs(Fraction(got[0, i, j]) - exact) <= bound


def test_known_limits():
    """Things ordinary dgemm gets right and this method does not. The README lists them."""
    one = lambda a, b: model(np.array([[a]]), np.array([[[x] for x in b]]))[0, 0, 0]
    assert one([1e20, 1.0], [1e-20, 1.0]) == 0.0  # exact answer: 2
    assert one([1e-310], [1e308]) == 0.0  # subnormal input
    assert math.isnan(one([math.inf, 0.0], [1.0, 1.0]))  # exact answer: inf
    assert one([1e16] + [0.0] * 255 + [1.0, -1e16], [1.0] * 258) == 0.0  # K > 256 rounds between pieces, exact answer: 1


def lay(x, kind):
    """The same matrices in GPU memory with different layouts: rows, columns, padded, nothing contiguous."""
    t = torch.from_numpy(np.ascontiguousarray(x))
    if kind == "row":
        return t.cuda()
    if kind == "col":
        return t.cuda().transpose(1, 2).contiguous().transpose(1, 2)
    b, r, c = x.shape
    if kind == "pad":
        big = torch.full((b, r + 3, c + 5), float("nan"), dtype=torch.float64, device="cuda")
        big[:, 1:r + 1, 2:c + 2] = t.cuda()
        return big[:, 1:r + 1, 2:c + 2]
    big = torch.full((r, b, 2 * c), float("nan"), dtype=torch.float64, device="cuda")
    big[:, :, ::2] = t.cuda().transpose(0, 1)
    return big[:, :, ::2].transpose(0, 1)


LAYOUTS = ["row", "col", "pad", "odd"]
SIZES = [(1, 1, 1), (3, 5, 7), (16, 16, 16), (17, 9, 33), (32, 32, 32), (32, 64, 96), (48, 48, 48), (48, 96, 144), (50, 50, 50),
         (64, 64, 64), (64, 128, 256), (65, 65, 65), (96, 96, 96), (100, 30, 200), (127, 1, 255), (1, 127, 80), (128, 128, 128), (5, 200, 256)]


@gpu
@pytest.mark.parametrize("size", SIZES)
def test_sizes_and_layouts(size):
    M, N, K = size
    a, b = nasty(3, M, K, 2), nasty(3, K, N, 1)
    want = model(a, b)
    try:
        for force in (0, 1):
            limbmm._load().limbmm_force(force)
            for la in LAYOUTS:
                for lb in LAYOUTS:
                    same(limbmm.matmul(lay(a, la), lay(b, lb)), want)
    finally:
        limbmm._load().limbmm_force(0)


@gpu
def test_random_shapes():
    for _ in range(120):
        M, N, K = (int(x) for x in rng.integers(1, 100, 3))
        n = int(rng.integers(1, 6))
        a, b = nasty(n, M, K, 2), nasty(n, K, N, 1)
        same(limbmm.matmul(lay(a, rng.choice(LAYOUTS)), lay(b, rng.choice(LAYOUTS))), model(a, b))


@gpu
@pytest.mark.parametrize("n", [16, 33, 64, 96])
def test_extreme_values(n):
    a, b = nasty(2, n, n, 2, 60, 1000), nasty(2, n, n, 1, 60, 1000)  # overflow, underflow, subnormals
    same(limbmm.matmul(lay(a, "row"), lay(b, "row")), model(a, b))


@gpu
def test_biggest_totals():
    x = -(2.0 - 2.0**-26 + 2.0**-51)  # drives the 64-bit totals closest to their limit
    for v in (x, 2.0 - 2.0**-52, -(2.0 - 2.0**-52)):
        a, b = np.full((1, 64, 256), v), np.full((1, 256, 64), v)
        same(limbmm.matmul(lay(a, "row"), lay(b, "row")), model(a, b))


@gpu
@pytest.mark.parametrize("K", [257, 512, 700])
def test_long_k(K):
    a, b = nasty(2, 20, K, 2), nasty(2, K, 33, 1)
    same(limbmm.matmul(lay(a, "row"), lay(b, "row")), model(a, b))


@gpu
@pytest.mark.parametrize("n", [5, 16, 50, 64, 96])
@pytest.mark.parametrize("alpha,beta", [(1, 1), (-2.5, 0), (3, 0.5)])
def test_alpha_beta_out(n, alpha, beta):
    a, b, c = (rng.standard_normal((5, n, n)) for _ in range(3))
    out = lay(c, "pad") if beta else torch.full((5, n, n), float("nan"), dtype=torch.float64, device="cuda")
    assert limbmm.matmul(lay(a, "row"), lay(b, "row"), alpha=alpha, beta=beta, out=out) is out
    same(out, model(a, b, alpha, beta, c))


@gpu
def test_alpha_zero():
    a, c = rng.standard_normal((4, 9, 9)), rng.standard_normal((4, 9, 9))
    out = lay(c, "pad")
    same(limbmm.matmul(lay(a, "row"), lay(a, "row"), alpha=0, beta=2, out=out), 2 * c)
    out = torch.full((4, 9, 9), float("nan"), dtype=torch.float64, device="cuda")
    same(limbmm.matmul(lay(a, "row"), lay(a, "row"), alpha=0, out=out), 0 * c)


@gpu
def test_only_writes_its_own_cells():
    for n in (16, 33, 48, 64, 96):
        big = torch.full((3, n + 4, n + 6), 123.0, dtype=torch.float64, device="cuda")
        a, b = nasty(3, n, n, 2), nasty(3, n, n, 1)
        limbmm.matmul(lay(a, "row"), lay(b, "col"), out=big[:, 2:n + 2, 3:n + 3])
        same(big[:, 2:n + 2, 3:n + 3], model(a, b))
        big[:, 2:n + 2, 3:n + 3] = 123.0
        assert bool((big == 123.0).all())


@gpu
def test_broadcast_views_and_gaps():
    a, b = rng.standard_normal((1, 24, 24)), rng.standard_normal((6, 24, 24))
    want = model(np.repeat(a, 6, 0), b)
    b4 = lay(b, "row").reshape(2, 3, 24, 24)
    same(limbmm.matmul(lay(a, "row")[0], b4).reshape(6, 24, 24), want)
    big = torch.full((2, 6, 24, 24), 5.0, dtype=torch.float64, device="cuda")
    limbmm.matmul(lay(a, "row")[0], b4, out=big[:, ::2])  # gaps between the batches
    same(big[:, ::2].reshape(6, 24, 24), want)
    assert bool((big[:, 1::2] == 5.0).all())
    same(limbmm.matmul(lay(b, "row").mT, lay(b, "row")), model(b.transpose(0, 2, 1), b))


@gpu
def test_overlap_is_refused_but_blocks_of_one_matrix_work():
    x = rng.standard_normal((4, 80, 80))
    t = lay(x, "row")
    for bad in (t, t.mT):
        with pytest.raises(RuntimeError, match="overlap"):
            limbmm.matmul(t, t.clone(), out=bad)
    with pytest.raises(RuntimeError, match="overlap"):
        limbmm.matmul(t[:, 8:40, :32], t[:, :32, 40:72], out=t[:, 20:52, 20:52])
    with pytest.raises(ValueError, match="share memory"):
        limbmm.matmul(t, t, out=torch.zeros((1, 80, 80), dtype=torch.float64, device="cuda").expand(4, 80, 80))
    # the update step of a block factorization: three separate blocks of the same matrix
    limbmm.matmul(t[:, 32:, :32], t[:, :32, 32:], alpha=-1, beta=1, out=t[:, 32:, 32:])
    want = x.copy()
    want[:, 32:, 32:] = model(x[:, 32:, :32], x[:, :32, 32:], -1.0, 1.0, x[:, 32:, 32:])
    same(t, want)


@gpu
def test_threads():
    jobs = [(n, *(rng.standard_normal((2, n, n)) for _ in range(2))) for n in (50, 5, 60, 9)]
    want = {n: model(a, b) for n, a, b in jobs}
    bad = []

    def work(n, a, b):
        try:
            ta, tb = lay(a, "row"), lay(b, "row")
            for _ in range(200):
                same(limbmm.matmul(ta, tb), want[n])
        except BaseException as e:
            bad.append(e)

    ts = [threading.Thread(target=work, args=j) for j in jobs]
    [t.start() for t in ts], [t.join() for t in ts]
    assert not bad, bad[0]


@gpu
def test_special_values():
    for n in (16, 40, 64, 96):
        a, b = rng.standard_normal((2, n, n)), rng.standard_normal((2, n, n))
        a[0, 1, 2], b[1, 3, 4] = np.inf, np.nan
        same(limbmm.matmul(lay(a, "row"), lay(b, "row")), model(a, b))


@gpu
def test_cupy():
    cp = pytest.importorskip("cupy")
    a, b = nasty(6, 40, 30, 2), nasty(6, 30, 20, 1)
    want, ca, cb = model(a, b), cp.asarray(a), cp.asarray(b)
    get = lambda x: torch.from_numpy(cp.asnumpy(x))
    same(get(limbmm.matmul(ca, cb)), want)
    same(get(limbmm.matmul(cp.asfortranarray(ca), cb[:, ::-1][:, ::-1])), want)
    same(get(limbmm.matmul(ca[:, ::-1], cb)), want[:, ::-1])  # negative stride
    big = cp.zeros((2, 6, 40, 20))
    limbmm.matmul(ca.reshape(2, 3, 40, 30), cb.reshape(2, 3, 30, 20), out=big[:, ::2])
    same(get(big[:, ::2].reshape(6, 40, 20)), want)


@gpu
def test_empty_and_errors():
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device="cuda")
    assert limbmm.matmul(z(0, 4, 4), z(0, 4, 4)).shape == (0, 4, 4)
    assert bool((limbmm.matmul(z(2, 4, 0), z(2, 0, 5)) == 0).all())
    with pytest.raises(ValueError):
        limbmm.matmul(z(2, 4, 4), z(2, 5, 4))
    with pytest.raises(TypeError):
        limbmm.matmul(z(4, 4).float(), z(4, 4).float())
    with pytest.raises(RuntimeError):
        limbmm.matmul(z(4, 4).requires_grad_(), z(4, 4))
