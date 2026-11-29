"""Deterministic synthetic example that needs neither source images nor model weights."""
import cv2
import numpy as np
from PIL import Image

from .controlled import backgrounds_for, inject, quantize, render_inputs
from .pipeline import estimate, read_bitstream


def run(output):
    random = np.random.default_rng(20261128)
    texture = random.normal(0, 40, (560, 560)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (13, 13), 2.0)
    y, x = np.indices(texture.shape, dtype=np.float32)
    texture = 128 + 6 * texture + 22 * np.sin(x / 12) * np.cos(y / 17)
    render = quantize(np.stack((texture + 13, texture, texture - 13), axis=-1))
    scene = "synthetic_example"
    lr, hr, stream = render_inputs(render, scene)
    inputs = {"directions_xy": {"right": [1, 0]}, "local_diameter_hr": 384, "local_peak_hr": 4}
    assignment = {"center_xy_hr": [160, 352], "direction": "right"}
    background = backgrounds_for(hr, inputs, assignment)["deformed"]
    moved = inject(background, (2, 0))

    output.mkdir(parents=True, exist_ok=True)
    bitstream = output / "lr_q40.jpg"
    bitstream.write_bytes(stream)
    Image.fromarray(lr).save(output / "lr_rgb.png")
    np.save(output / "hr_deformed_shifted.npy", moved, allow_pickle=False)

    decoded, indices, steps = read_bitstream(bitstream, expected_quality=40)
    np.testing.assert_array_equal(decoded, lr)
    reports = {
        "known_global_shift_xy_hr": [2, 0],
        "rgb": estimate(lr, moved),
        "bitstream": estimate(decoded, moved, quantized_y=indices, quantization=steps),
    }
    for mode in ("rgb", "bitstream"):
        interval = reports[mode]["jpeg_perimeter"]
        if interval["reason"] != "executed" or np.max(np.abs(np.asarray(interval["action_xy_hr"]) + (2, 0))) > .25:
            raise RuntimeError(f"The synthetic interval estimate failed its recovery check in {mode} mode")
    return reports
