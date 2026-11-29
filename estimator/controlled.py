"""Recover the frozen LR and controlled HR cases from a 560-pixel RGB render."""
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .projection import project

GRID_Y, GRID_X = np.indices((512, 512), dtype=np.float32)


def profile(center, diameter):
    radius = np.hypot(GRID_X - center[0], GRID_Y - center[1]) / (diameter / 2)
    ramp = np.clip((radius - .6) / .4, 0, 1)
    weight = .5 + .5 * np.cos(np.pi * ramp)
    weight[radius >= 1] = 0
    return weight


def inject(background, shift):
    dx, dy = shift
    height, width = background.shape[:2]
    moved = np.zeros_like(background)
    a, b = max(0, dx), min(width, width + dx)
    c, d = max(0, dy), min(height, height + dy)
    moved[c:d, a:b] = background[c - dy:d - dy, a - dx:b - dx]
    return moved


def sample_cubic(background, map_x, map_y, *, require_interior=False):
    # Fixed-point maps select OpenCV's 1/32 px sampling phases explicitly.
    coordinates, phases = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    if require_interior:
        height, width = background.shape[:2]
        # Scoring maps are monotone translations of the rectangular crop.
        if np.any(coordinates[0, 0] < 1) or np.any(coordinates[-1, -1] >= (width - 2, height - 2)):
            raise ValueError('Cubic reference support leaves the background')
    return cv2.remap(background, coordinates, phases, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def score_reference(background, grid, shift):
    x, y = grid
    dx, dy = np.float32(shift)
    return sample_cubic(background, x - dx, y - dy, require_interior=True)


def quantize(pixels):
    return np.rint(pixels).clip(0, 255).astype(np.uint8)


def backgrounds_for(hr, inputs, assignment):
    native = hr.astype(np.float32)
    weight = profile(assignment['center_xy_hr'], inputs['local_diameter_hr'])
    dx, dy = (axis * inputs['local_peak_hr'] for axis in inputs['directions_xy'][assignment['direction']])
    return dict(native=native, deformed=sample_cubic(native, GRID_X - dx * weight, GRID_Y - dy * weight))


def render_inputs(render, scene, quality=40):
    """Return decoded LR RGB, the native 512px HR crop, and the encoded LR bytes."""
    if render.shape != (560, 560, 3) or render.dtype != np.uint8:
        raise ValueError("Expected the frozen 560 by 560 uint8 RGB render")
    pixels = project(render, 2.4)[6:134, 6:134]
    seed = int.from_bytes(sha256((scene + "|strong|20261122").encode()).digest()[:8], "little")
    pixels = pixels + np.random.default_rng(seed).normal(0, 2, pixels.shape)
    stream = BytesIO()
    Image.fromarray(quantize(pixels)).save(stream, format="JPEG", quality=quality, subsampling=2, optimize=False)
    with Image.open(stream) as encoded:
        decoded = np.asarray(encoded.convert("RGB"))
    return decoded, render[24:536, 24:536].copy(), stream.getvalue()
