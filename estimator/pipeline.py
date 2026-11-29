"""Public input and fitting functions for the 4× reference estimator."""
from operator import index

import numpy as np
from PIL import Image

from .jpeg import BLOCK, codec, perimeter_fits
from .projection import luminance, project
from .rigid import fit_rigid
from .verification import verify

LR_SIDE = 128
HR_SIDE = 512
Y_SHAPE = (LR_SIDE // BLOCK, LR_SIDE // BLOCK, BLOCK, BLOCK)


def _luma(image, side, name):
    array = np.asarray(image)
    if array.shape not in ((side, side), (side, side, 3)):
        raise ValueError(f"{name} must be {side} × {side} grayscale or RGB")
    if array.dtype.kind not in "uif" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real pixel values")
    return luminance(array)


def _check_quality(quality):
    if isinstance(quality, bool) or not 1 <= index(quality) <= 100:
        raise ValueError("JPEG quality must be an integer between 1 and 100")
    return int(quality)


def read_pixels(path):
    """Open an RGB image, or an .npy array whose pixel scale is 0 to 255."""
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_bitstream(path, expected_quality=None):
    """Return decoded RGB, signed luminance indices, and the luminance quantization table."""
    import jpeglib

    with Image.open(path, formats=("JPEG",)) as image:
        if image.size != (LR_SIDE, LR_SIDE):
            raise ValueError(f"LR JPEG must be {LR_SIDE} × {LR_SIDE}")
        rgb = np.asarray(image.convert("RGB"))
        table = np.asarray(image.quantization[0], dtype=np.float32).reshape(BLOCK, BLOCK)
    jpeglib.version.set("6b")
    encoded = jpeglib.read_dct(str(path))
    quantized = encoded.Y
    steps = encoded.get_component_qt(0).astype(np.float32)
    if quantized.shape != Y_SHAPE or quantized.dtype.kind != "i":
        raise ValueError("Unexpected signed JPEG luminance coefficient grid")
    if not np.array_equal(steps, table):
        raise ValueError("The JPEG luminance quantization table differs between decoders")
    if expected_quality is not None and not np.array_equal(steps, codec(_check_quality(expected_quality))[1]):
        raise ValueError("The JPEG luminance table differs from the specified encoder quality")
    return rgb, quantized, steps


def estimate(lr, hr, *, quality=40, quantized_y=None, quantization=None):
    """Return the three candidate fits and executable reference actions in HR (x, y) pixels.

    In RGB mode, quality identifies the encoder's luminance table. Supply both
    quantized_y and quantization from read_bitstream for direct coefficient mode.
    """
    quality = _check_quality(quality)
    if (quantized_y is None) != (quantization is None):
        raise ValueError("Direct coefficient mode requires both Y indices and quantization steps")
    if quantized_y is not None:
        quantized_y = np.asarray(quantized_y)
        quantization = np.asarray(quantization, dtype=np.float32)
        if quantized_y.shape != Y_SHAPE or quantized_y.dtype.kind != "i":
            raise ValueError("Y indices must be a signed integer array of shape (16, 16, 8, 8)")
        if quantization.shape != (BLOCK, BLOCK) or not np.isfinite(quantization).all() or (quantization <= 0).any():
            raise ValueError("Quantization steps must be a finite positive 8 × 8 table")
    anchor, reference = _luma(lr, LR_SIDE, "LR anchor"), _luma(hr, HR_SIDE, "HR reference")
    projected = project(reference)
    fits = perimeter_fits(anchor, reference, quality=quality, quantization=quantization, quantized=quantized_y)
    fits["robust_rigid"] = fit_rigid(anchor, projected)
    return verify(anchor, reference, projected, fits)
