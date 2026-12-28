"""NumPy/OpenCV reference implementation.

One-to-one port of OpenCVWrapper.mm (Swift app: CapstoneCellscope). The browser
WebGPU/WASM pipeline is validated against these functions.

Images are uint8 arrays: RGBA (H, W, 4) for colour input, (H, W) for gray output.
"""
from __future__ import annotations

import cv2
import numpy as np

THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV = range(5)

SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


def to_rgba(image: np.ndarray) -> np.ndarray:
    """RGBA(): normalise any decoded image to 4-channel RGBA uint8."""
    if image is None or image.size == 0:
        raise ValueError("The selected image is empty.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGBA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)
    return image


def gray(image: np.ndarray) -> np.ndarray:
    """toGray: cvtColor RGBA2GRAY."""
    return cv2.cvtColor(to_rgba(image), cv2.COLOR_RGBA2GRAY)


def aligned_pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AlignedPair: gray both, center-crop to the largest common square."""
    a, b = gray(left), gray(right)
    side = min(a.shape[1], a.shape[0], b.shape[1], b.shape[0])

    def crop(m: np.ndarray) -> np.ndarray:
        h, w = m.shape
        x0, y0 = w // 2 - side // 2, h // 2 - side // 2
        return m[y0:y0 + side, x0:x0 + side]

    return crop(a), crop(b)


def brightfield(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a, b = aligned_pair(left, right)
    return cv2.add(a, b)  # saturated 8-bit sum


def dpc(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a, b = aligned_pair(left, right)
    a, b = a.astype(np.float32), b.astype(np.float32)
    numerator = cv2.subtract(a, b)
    denominator = cv2.max(cv2.add(a, b), 1.0)  # black/black -> neutral gray
    result = cv2.divide(numerator, denominator)
    return _convert_to_u8(result, 127.5, 127.5)


def _convert_to_u8(src: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    # cv::Mat::convertTo(CV_8U, alpha, beta): saturate_cast<uchar>(round-half-even(src*alpha+beta))
    v = np.rint(src.astype(np.float32) * np.float32(alpha) + np.float32(beta))
    return np.clip(v, 0, 255).astype(np.uint8)


def darkfield(image: np.ndarray) -> np.ndarray:
    """Darkfield is the identity: the app saves the picked image as is."""
    return to_rgba(image)


def otsu_threshold(image: np.ndarray) -> float:
    g = gray(image)
    value, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return value


def thresholding(image: np.ndarray, type: int = THRESH_BINARY, threshold: int | None = None) -> np.ndarray:
    """threshold=None selects Otsu automatically (Swift default)."""
    if not THRESH_BINARY <= type <= THRESH_TOZERO_INV:
        raise ValueError("Unsupported threshold type.")
    g = gray(image)
    value = float(threshold) if threshold is not None else cv2.threshold(
        g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    return cv2.threshold(g, value, 255, type)[1]


def convolution(image: np.ndarray) -> np.ndarray:
    rgba = to_rgba(image)
    result = cv2.filter2D(rgba, -1, SHARPEN_KERNEL, anchor=(-1, -1), delta=0, borderType=cv2.BORDER_REFLECT_101)
    result[..., 3] = rgba[..., 3]  # sharpening must not alter transparency
    return result


def fourier(image: np.ndarray) -> np.ndarray:
    g = gray(image)
    rows = cv2.getOptimalDFTSize(max(2, g.shape[0]))
    cols = cv2.getOptimalDFTSize(max(2, g.shape[1]))
    padded = cv2.copyMakeBorder(g, 0, rows - g.shape[0], 0, cols - g.shape[1], cv2.BORDER_CONSTANT, value=0)
    spectrum = cv2.dft(padded.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    mag = cv2.magnitude(spectrum[..., 0], spectrum[..., 1]) + np.float32(1)
    mag = np.log(mag)
    h, w = mag.shape[0] & -2, mag.shape[1] & -2
    mag = mag[:h, :w]
    cx, cy = w // 2, h // 2
    out = np.empty_like(mag)
    out[:cy, :cx], out[cy:, cx:] = mag[cy:, cx:], mag[:cy, :cx]  # q0 <-> q3
    out[:cy, cx:], out[cy:, :cx] = mag[cy:, :cx], mag[:cy, cx:]  # q1 <-> q2
    return cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def optimal_dft_size(n: int) -> int:
    return cv2.getOptimalDFTSize(n)


PAIR_OPS = {"brightfield": brightfield, "dpc": dpc}
SINGLE_OPS = {
    "gray": gray,
    "darkfield": darkfield,
    "thresholding": thresholding,
    "convolution": convolution,
    "fourier": fourier,
}


def process(op: str, images: list[np.ndarray], **params) -> np.ndarray:
    if op in PAIR_OPS:
        if len(images) != 2:
            raise ValueError(f"{op} needs two images")
        return PAIR_OPS[op](images[0], images[1])
    if op in SINGLE_OPS:
        if len(images) != 1:
            raise ValueError(f"{op} needs one image")
        return SINGLE_OPS[op](images[0], **params)
    raise ValueError(f"Unknown operation: {op}")
