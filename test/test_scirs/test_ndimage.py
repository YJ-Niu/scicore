"""scicore.ndimage — functional tests against analytical references."""
import math

import pytest
import rsarray as np

import scicore.ndimage as ndi

pytestmark = pytest.mark.filterwarnings("default")


# ---------------- working ----------------

def test_sum():
    assert np.isclose(ndi.sum(np.ones((2, 2))), 4.0)


# ---------------- not yet ported / broken ----------------

def test_gaussian_filter():
    out = ndi.gaussian_filter(np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), 1.0)
    # kernel mass concentrates at the center
    assert out[1, 1] == out.max()


def test_sobel():
    # constant image has zero Sobel response
    assert np.allclose(ndi.sobel(np.ones((3, 3))), 0.0)


def test_median_filter():
    # scicore requires size or footprint; majority-1s image has median 1.0
    img = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    assert ndi.median_filter(img, size=3)[1, 1] == 1.0


def test_uniform_filter():
    out = ndi.uniform_filter(np.ones((4, 4)), size=2)
    assert np.isclose(out[1, 1], 1.0)


def test_label():
    labels, n = ndi.label(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]]))
    assert n == 2
    assert labels[0, 0] == labels[1, 1]
    assert labels[0, 0] != labels[2, 2]


def test_center_of_mass():
    img = np.array([[0.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(ndi.center_of_mass(img), [1.0, 1.0])


def test_binary_erosion():
    # 3x3 ones eroded by 3x3 structure leaves the center 1
    assert ndi.binary_erosion(np.ones((3, 3), dtype=int))[1, 1] == 1


def test_binary_dilation():
    img = np.zeros((3, 3), dtype=int)
    img[1, 1] = 1
    assert np.all(ndi.binary_dilation(img, structure=np.ones((3, 3), dtype=int)))


def test_morphological_gradient():
    # scicore requires one of size/footprint/structure
    out = ndi.morphological_gradient(np.ones((3, 3), dtype=int), size=(3, 3))
    # interior of a uniform block has zero gradient
    assert out[1, 1] == 0


def test_zoom():
    out = ndi.zoom(np.array([[1.0]]), 2.0)
    assert out.shape == (2, 2)


def test_shift():
    out = ndi.shift(np.array([[1.0, 0.0]]), [0.0, 1.0])
    assert np.isclose(out[0, 1], 1.0)


def test_rotate():
    out = ndi.rotate(np.array([[1.0, 0.0], [0.0, 0.0]]), 90, order=0)
    assert out.shape == (2, 2)


def test_distance_transform_bf():
    mask = 1 - np.array([[1.0, 1.0], [1.0, 1.0]])  # all background
    out = ndi.distance_transform_bf(mask)
    assert out.shape == (2, 2)


def test_find_objects():
    # two isolated singletons with DIFFERENT labels -> two objects
    out = ndi.find_objects(np.array([[1, 0], [0, 2]]))
    assert len(out) == 2


# ---------------- fourier filters ----------------

def _freqs(n):
    return [float(t) for t in np.asarray(np.fft.fftfreq(n)).tolist()]


def _spec_1d(n, k0, re=2.0, im=1.0):
    # single unit component at bin k0
    X = [0.0 + 0.0j] * n
    X[k0] = re + 1j * im
    return np.array(X)


def test_fourier_gaussian_single_frequency():
    n = 16
    sigma = 1.5
    f = _freqs(n)
    for k0 in (0, 1, 4, 8, 13):  # DC, low, mid, Nyquist, negative freq
        Y = np.asarray(ndi.fourier_gaussian(_spec_1d(n, k0), sigma)).tolist()
        expected = (2.0 + 1j) * math.exp(-2.0 * math.pi**2 * sigma**2 * f[k0]**2)
        assert abs(Y[k0] - expected) < 1e-10
        assert all(abs(Y[j]) < 1e-14 for j in range(n) if j != k0)


def test_fourier_uniform_single_frequency():
    n = 16
    size = 2.0
    f = _freqs(n)
    for k0 in (0, 1, 5, 8):
        Y = np.asarray(ndi.fourier_uniform(_spec_1d(n, k0), size)).tolist()
        t = math.pi * size * f[k0]
        m = 1.0 if abs(t) < 1e-8 else math.sin(t) / t
        assert abs(Y[k0] - (2.0 + 1j) * m) < 1e-10


def test_fourier_ellipsoid_single_frequency():
    n = 16
    size = 1.0
    f = _freqs(n)
    for k0 in (0, 3, 8, 12):
        Y = np.asarray(ndi.fourier_ellipsoid(_spec_1d(n, k0), size)).tolist()
        m = math.exp(-(size * f[k0]) ** 2)
        assert abs(Y[k0] - (2.0 + 1j) * m) < 1e-10


def test_fourier_gaussian_2d_per_axis():
    n1, n2 = 8, 6
    X = [[0.0 + 0.0j] * n2 for _ in range(n1)]
    X[3][4] = 2.0 + 1.0j
    f1 = _freqs(n1)[3]
    f2 = _freqs(n2)[4]
    s1, s2 = 1.0, 2.0
    Y = np.asarray(ndi.fourier_gaussian(np.array(X), [s1, s2])).tolist()
    m = (math.exp(-2 * math.pi**2 * s1**2 * f1**2)
         * math.exp(-2 * math.pi**2 * s2**2 * f2**2))
    assert abs(Y[3][4] - (2.0 + 1j) * m) < 1e-10


def test_fourier_shift_roundtrip():
    # integer shift: ifft(fourier_shift(fft(x), s)) == circular roll by s
    xs = [1.0, 2.0, 1.5, 0.0, 3.0, 2.5, 0.0, 1.0, 0.5, 2.0, 1.0, 0.0]
    x = np.array(xs)
    y = np.asarray(np.fft.ifft(ndi.fourier_shift(np.fft.fft(x), 3))).tolist()
    for i in range(len(xs)):
        assert abs(y[i].real - xs[(i - 3) % len(xs)]) < 1e-10
        assert abs(y[i].imag) < 1e-10


def test_fourier_shift_2d_single_frequency():
    n1, n2 = 4, 6
    X = [[0.0 + 0.0j] * n2 for _ in range(n1)]
    X[2][3] = 1.0 + 0.0j
    f1 = _freqs(n1)[2]
    f2 = _freqs(n2)[3]
    s1, s2 = 1.5, -0.5
    Y = np.asarray(ndi.fourier_shift(np.array(X), [s1, s2])).tolist()
    ang = -2.0 * math.pi * (f1 * s1 + f2 * s2)
    expected = complex(math.cos(ang), math.sin(ang))
    assert abs(Y[2][3] - expected) < 1e-10
    for i in range(n1):
        for j in range(n2):
            if (i, j) != (2, 3):
                assert abs(Y[i][j]) < 1e-14


def test_fourier_gaussian_real_fft_path():
    # n >= 0: input is a real FFT along the axis; must agree with the
    # full-complex path and with the hand-built circular kernel
    N = 12
    xr = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]
    x = np.array(xr)
    sig = 1.0
    Yr = ndi.fourier_gaussian(np.fft.rfft(x, N), sig, n=N, axis=0)
    yr = np.asarray(np.fft.irfft(Yr, N)).tolist()
    Yc = ndi.fourier_gaussian(np.fft.fft(x), sig)
    yc = np.asarray(np.fft.ifft(Yc)).tolist()
    for i in range(N):
        assert abs(yr[i].real - yc[i].real) < 1e-10
        assert abs(yr[i].imag) < 1e-10
    # hand kernel: upper half uses the mirrored (rfftfreq) frequencies
    h = []
    for m in range(N):
        acc = 0.0 + 0.0j
        for k in range(N):
            f = (k / N) if k <= N // 2 else ((N - k) / N)
            g = math.exp(-2.0 * math.pi**2 * sig**2 * f * f)
            acc += g * complex(math.cos(2 * math.pi * m * k / N),
                               math.sin(2 * math.pi * m * k / N))
        h.append(acc / N)
    expected = [sum(h[(i - m) % N].real * xr[m] for m in range(N))
                for i in range(N)]
    for i in range(N):
        assert abs(yr[i].real - expected[i]) < 1e-9


# ---------------- generic filters ----------------

def test_boundary_index_modes():
    # scicore conventions — follow the C implementation (ni_support.c
    # NI_ExtendLine); the ASCII patterns in the scicore docs are swapped:
    # reflect (abcddcba|abcd|dcbaabcd, period 2*n, edge duplicated)
    # mirror  (cbabcdcb|abcd|cbabcdcb, period 2*(n-1), edge not duplicated)
    from scicore.ndimage._nd_image import _boundary_index
    assert [_boundary_index(i, 5, 2) for i in (-2, -1, 5, 6)] == [1, 0, 4, 3]
    assert [_boundary_index(i, 5, 3) for i in (-2, -1, 5, 6)] == [2, 1, 3, 2]
    assert [_boundary_index(i, 3, 2) for i in (-2, -1, 3, 4)] == [1, 0, 2, 1]
    assert [_boundary_index(i, 3, 3) for i in (-2, -1, 3, 4)] == [2, 1, 1, 0]
    assert [_boundary_index(i, 5, 0) for i in (-3, 7)] == [0, 4]
    assert [_boundary_index(i, 5, 1) for i in (-3, 7)] == [2, 2]


def _line_range(input_line, output_line):
    il = [float(t) for t in np.asarray(input_line).tolist()]
    L = len(output_line)
    fs = len(il) - L + 1
    for i in range(L):
        w = il[i:i + fs]
        output_line[i] = max(w) - min(w)


def _line_sum(input_line, output_line):
    il = [float(t) for t in np.asarray(input_line).tolist()]
    L = len(output_line)
    fs = len(il) - L + 1
    for i in range(L):
        output_line[i] = sum(il[i:i + fs])


def test_generic_filter1d_range():
    # docstring example: range in a sliding window of 3
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ndi.generic_filter1d(x, _line_range, filter_size=3)
    assert np.allclose(out, [1.0, 2.0, 2.0, 2.0, 1.0])


def test_generic_filter1d_origin_nearest():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ndi.generic_filter1d(x, _line_sum, filter_size=3,
                               mode='nearest', origin=1)
    assert np.allclose(out, [3.0, 4.0, 6.0, 9.0, 12.0])


def test_generic_filter1d_extra_arguments():
    def scale_mean(input_line, output_line, scale):
        il = [float(t) for t in np.asarray(input_line).tolist()]
        m = sum(il) / len(il) * scale
        for i in range(len(output_line)):
            output_line[i] = m
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ndi.generic_filter1d(x, scale_mean, filter_size=3,
                               mode='nearest', extra_arguments=(2.0,))
    assert np.allclose(out, [6.0] * 5)


def test_generic_filter1d_matrix_axes():
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = ndi.generic_filter1d(m, _line_sum, filter_size=2, axis=0,
                               mode='nearest')
    assert np.allclose(out, [[2.0, 4.0, 6.0], [5.0, 7.0, 9.0]])
    out = ndi.generic_filter1d(m, _line_sum, filter_size=2, mode='nearest')
    assert np.allclose(out, [[2.0, 3.0, 5.0], [8.0, 9.0, 11.0]])


def test_generic_filter_median():
    img = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    def med(b):
        v = sorted(float(t) for t in np.asarray(b).tolist())
        return v[len(v) // 2]

    out = ndi.generic_filter(img, med, size=3)
    assert out[1, 1] == 5.0
    # scicore reflect (edge duplicated) at the corner: window is
    # {1, 1, 2, 1, 1, 2, 4, 4, 5}; along the top edge:
    # {1, 2, 3, 1, 2, 3, 4, 5, 6}
    assert out[0, 0] == 2.0
    assert out[0, 1] == 3.0


def test_generic_filter_constant_cval():
    # 1x3 image, 3x3 footprint, cval=10: p0 sees 7 cvals + {1,2},
    # p1 sees 6 cvals + {1,2,3}, p2 sees 7 cvals + {2,3}
    img = np.array([[1.0, 2.0, 3.0]])
    out = ndi.generic_filter(img, lambda b: float(np.sum(b)), size=3,
                             mode='constant', cval=10.0)
    assert np.allclose(out, [73.0, 66.0, 75.0])


def test_generic_filter_cross_footprint():
    img = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    fp = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    out = ndi.generic_filter(img, lambda b: float(np.sum(b)), footprint=fp)
    assert out[1, 1] == 25.0
    # (0,1): cross with scicore reflect (edge duplicated) extension
    # {2, 1, 2, 3, 5}
    assert out[0, 1] == 13.0


# ---------------- watershed_ift ----------------

def test_watershed_ift_1d():
    inp = np.array([3, 1, 2, 10, 1, 4], dtype=np.uint8)
    mk = np.array([1, 0, 0, 0, 0, 2])
    out = ndi.watershed_ift(inp, mk)
    assert np.asarray(out).tolist() == [1, 1, 1, 2, 2, 2]


def test_watershed_ift_negative_marker():
    # negative markers are grown after the positive ones
    inp = np.array([1, 2, 9, 1, 1], dtype=np.uint8)
    mk = np.array([1, 0, 0, 0, -1])
    out = ndi.watershed_ift(inp, mk)
    assert np.asarray(out).tolist() == [1, 1, -1, -1, -1]


def test_watershed_ift_2d_ridge():
    inp = np.array([[1, 1, 1, 10], [1, 1, 1, 10],
                    [1, 1, 1, 10], [10, 10, 10, 1]], dtype=np.uint8)
    mk = np.array([[1, 0, 0, 0], [0, 0, 0, 0],
                   [0, 0, 0, 0], [0, 0, 0, 2]])
    out = ndi.watershed_ift(inp, mk)
    assert np.asarray(out).tolist() == [[1, 1, 1, 1], [1, 1, 1, 1],
                                        [1, 1, 1, 2], [1, 1, 2, 2]]


def test_watershed_ift_single_marker():
    inp = np.array([[1, 1], [1, 1]], dtype=np.uint8)
    mk = np.array([[5, 0], [0, 0]])
    out = ndi.watershed_ift(inp, mk)
    assert np.asarray(out).tolist() == [[5, 5], [5, 5]]


def test_watershed_ift_structure():
    inp = np.array([[1, 10, 1], [10, 1, 10], [1, 10, 1]], dtype=np.uint8)
    mk = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 2]])
    # 8-connectivity: (2,0) reached via the (1,1) diagonal at cost 2
    out = ndi.watershed_ift(inp, mk, structure=np.ones((3, 3), dtype=bool))
    assert np.asarray(out).tolist() == [[1, 1, 1], [1, 1, 2], [1, 2, 2]]
    # default 4-connectivity: (2,0) is a 11/11 tie -> first marker wins
    out = ndi.watershed_ift(inp, mk)
    assert np.asarray(out).tolist() == [[1, 1, 1], [1, 1, 2], [1, 2, 2]]
    # diagonal-only structure: only same-parity pixels are reachable,
    # the other parity class stays 0
    diag = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=bool)
    out = ndi.watershed_ift(inp, mk, structure=diag)
    assert np.asarray(out).tolist() == [[1, 0, 1], [0, 1, 0], [1, 0, 2]]


def test_watershed_ift_dtype_checks():
    with pytest.raises(TypeError):
        ndi.watershed_ift(np.array([1.0, 2.0]), np.array([1, 2]))
    with pytest.raises(RuntimeError):
        ndi.watershed_ift(np.array([1, 2], dtype=np.uint8),
                          np.array([1.5, 2.0]))
