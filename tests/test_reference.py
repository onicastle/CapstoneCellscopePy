"""Reference tests ported from the original Tests/OpenCVWrapperSmokeTests.mm."""
import numpy as np
import pytest

from cellscope import reference as ref


def img(w, h, values):
    g = np.array(values, np.uint8).reshape(h, w)
    rgba = np.stack([g, g, g, np.full_like(g, 255)], axis=-1)
    return rgba


def px(a):
    return a.flatten().tolist()


def test_brightfield_saturates():
    m = img(2, 2, [150] * 4)
    assert px(ref.brightfield(m, m)) == [255] * 4


def test_dpc_cases():
    dark, white, mid = img(2, 2, [0] * 4), img(2, 2, [255] * 4), img(2, 2, [150] * 4)
    assert px(ref.dpc(dark, white)) == [0] * 4
    assert px(ref.dpc(white, dark)) == [255] * 4
    assert px(ref.dpc(dark, dark)) == [128] * 4
    assert px(ref.dpc(mid, mid)) == [128] * 4


def test_thresholds_fixed():
    ramp = img(4, 1, [0, 64, 128, 255])
    expected = [[0, 0, 255, 255], [255, 255, 0, 0], [0, 64, 127, 127], [0, 0, 128, 255], [0, 64, 0, 0]]
    for t in range(5):
        assert px(ref.thresholding(ramp, t, 127)) == expected[t]
        assert ref.thresholding(ramp, t) is not None


def test_otsu_bimodal():
    assert px(ref.thresholding(img(4, 1, [20, 20, 220, 220]), 0)) == [0, 0, 255, 255]


def test_invalid_threshold_type():
    with pytest.raises(ValueError):
        ref.thresholding(img(2, 2, [0] * 4), 99, 127)


def test_sharpen():
    assert px(ref.convolution(img(3, 3, [100] * 9))[..., 0]) == [100] * 9
    imp = ref.convolution(img(3, 3, [0, 0, 0, 0, 100, 0, 0, 0, 0]))
    assert px(imp[..., 0]) == [0, 0, 0, 0, 255, 0, 0, 0, 0]
    assert (imp[..., 3] == 255).all()


def test_center_crop():
    out = ref.brightfield(img(7, 5, [10] * 35), img(4, 6, [20] * 24))
    assert out.shape == (4, 4) and (out == 30).all()


def test_fourier_shapes_and_dc():
    assert ref.fourier(img(7, 5, [100] * 35)).shape == (4, 8)
    s = ref.fourier(img(4, 4, [100] * 16))
    assert s[2, 2] == 255 and s[0, 0] == 0
    assert ref.fourier(img(1, 1, [0])).shape == (2, 2)


def test_gray_matches_opencv_fixed_point():
    """The WASM/WGSL gray uses OpenCV 4.12's RGBA2GRAY fixed point (shift 15)."""
    import cv2
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, (300, 300, 4), dtype=np.uint8)
    r, g, b = (a[..., i].astype(np.uint32) for i in range(3))
    assert (ref.gray(a) == ((9798 * r + 19235 * g + 3735 * b + 16384) >> 15)).all()
    assert cv2.__version__.startswith("4.12"), "pin opencv-python-headless==4.12.0.88 (version used by the app)"
