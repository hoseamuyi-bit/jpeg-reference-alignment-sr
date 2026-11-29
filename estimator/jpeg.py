"""Fit a translation to LR-anchored luminance JPEG measurements."""

from copy import copy
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

from .projection import GRID_HALO, SCALE, SEARCH_HR, cubic, cubic_derivative, projection_field


BLOCK = 8
PATCH = 16
FREQUENCIES = 6
NOISE_SCALE = 1.5
PATCH_LOSS_SCALE = 6.
MIN_STD = .75
MIN_CURVATURE = .02
EXTENT = SEARCH_HR + GRID_HALO
OFFSETS = np.arange(-EXTENT, EXTENT + 1)
SEARCH = slice(GRID_HALO, -GRID_HALO)
KERNEL_OFFSETS = np.arange(-2, 3)


@lru_cache(maxsize=100)
def codec(quality=40):
    positions = np.arange(BLOCK) + .5
    frequencies = np.arange(FREQUENCIES)[:, None]
    basis = np.cos(np.pi / BLOCK * frequencies * positions) * np.sqrt(2 / BLOCK)
    basis[0] /= np.sqrt(2)
    encoded = BytesIO()
    Image.new('L', (BLOCK, BLOCK)).save(encoded, format='JPEG', quality=quality)
    with Image.open(encoded) as image:
        steps = np.asarray(image.quantization[0], dtype=np.float32).reshape(BLOCK, BLOCK)
    return basis.astype(np.float32), steps


@lru_cache(maxsize=1)
def positions():
    axis = np.arange(BLOCK, 128 - PATCH + 1, PATCH)
    row, col = np.indices((len(axis), len(axis))).reshape(2, -1)
    yx = np.column_stack((axis[row], axis[col]))
    depth = np.minimum.reduce((row, col, len(axis) - 1 - row, len(axis) - 1 - col))
    return yx, depth, (row >= len(axis) // 2) * 2 + (col >= len(axis) // 2)


def coefficients(pixels, basis):
    return (basis @ (pixels - 128.)) @ basis.T


def patch_grid(anchor, reference, *, quality, quantization, quantized):
    basis, default_steps = codec(quality)
    table = default_steps if quantization is None else quantization
    steps = table[:FREQUENCIES, :FREQUENCIES]
    yx, depth, regions = positions()
    block_y, block_x = np.indices((2, 2)).reshape(2, -1) * BLOCK
    yy, xx = np.indices((BLOCK, BLOCK))
    y = yx[:, 0, None] + block_y
    x = yx[:, 1, None] + block_x
    target = anchor[y[:, :, None, None] + yy, x[:, :, None, None] + xx]
    texture = target.std(axis=(1, 2, 3))
    usable = texture >= MIN_STD
    target = target[usable]
    if quantized is None:
        observed = np.round(coefficients(target, basis) / steps) * steps
    else:
        centers = quantized[..., :FREQUENCIES, :FREQUENCIES].astype(np.float32) * steps
        observed = centers[y[usable] // BLOCK, x[usable] // BLOCK]
    field = projection_field(reference, 2.4)
    reach = SCALE * (BLOCK - 1) + 1
    windows = np.lib.stride_tricks.sliding_window_view(field, (reach, reach))[..., ::SCALE, ::SCALE]
    sampled = windows[y[usable, None, None] * SCALE + OFFSETS[None, :, None, None],
                      x[usable, None, None] * SCALE + OFFSETS[None, None, :, None]]
    grid = coefficients(sampled, basis).reshape(len(target), len(OFFSETS), len(OFFSETS),
                                                4 * FREQUENCIES ** 2)
    return (grid, observed.reshape(len(target), 4 * FREQUENCIES ** 2), np.tile(steps.ravel() / 2, 4),
            yx[usable], depth[usable], regions[usable], texture[usable])


def bin_loss(delta, halfwidth):
    """Negative log bin probability up to a coefficient-wise constant."""
    a, b = (delta - halfwidth) / NOISE_SCALE, (-delta - halfwidth) / NOISE_SCALE
    return np.logaddexp(0., a) + np.logaddexp(0., b)


def peak_statistics(loss):
    search = loss[:, SEARCH, SEARCH]
    side = search.shape[1]
    y, x = np.unravel_index(search.reshape(len(loss), -1).argmin(axis=1), (side, side))
    y, x = y + GRID_HALO, x + GRID_HALO
    p = np.arange(len(loss))
    center, ym, yp, xm, xp = (loss[p, a, b] for a, b in
                               ((y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
    cross = (loss[p, y + 1, x + 1] + loss[p, y - 1, x - 1]
             - loss[p, y + 1, x - 1] - loss[p, y - 1, x + 1]) / 4
    hessian = np.stack((ym + yp - 2 * center, cross, cross, xm + xp - 2 * center), axis=-1)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian.reshape(-1, 2, 2))
    gradient = np.column_stack((yp - ym, xp - xm)) / 2
    directions = np.einsum('pi,pij->pj', gradient, eigenvectors)
    step = -np.einsum('pij,pj->pi', eigenvectors, directions / eigenvalues.clip(.02)).clip(-.75, .75)
    gain = np.maximum(np.einsum('pi,pi->p', -gradient, step) / 2, 0.)
    return center - gain, np.column_stack((y, x)) + step - EXTENT, eigenvalues


def robust_loss(delta, scale):
    positive = np.maximum(delta, 0.) / scale
    return delta / (1 + positive), 1 / (1 + positive) ** 2


class PatchLoss:
    def __init__(self, anchor, reference, *, quality, quantization, quantized):
        (self.grid, self.observed, self.halfwidth, self.yx, self.depth, self.regions,
         self.texture) = patch_grid(anchor, reference, quality=quality, quantization=quantization,
                                    quantized=quantized)
        self.losses = bin_loss(self.grid - self.observed[:, None, None, :], self.halfwidth).sum(axis=-1)
        if len(self.losses):
            self.floor, self.peaks, self.curvature = peak_statistics(self.losses)

    def local_loss(self, yx):
        """Interpolate each projected DCT coefficient in HR space."""
        integer = np.rint(yx).astype(int).clip(-SEARCH_HR, SEARCH_HR) + EXTENT
        y, x = integer
        neighbors = self.grid[:, y - 2:y + 3, x - 2:x + 3, :]
        neighbors = np.ascontiguousarray(neighbors.transpose(1, 2, 0, 3)).reshape(25, -1)

        def objective(point):
            dy, dx = point - (integer - EXTENT)
            ty, tx = dy - KERNEL_OFFSETS, dx - KERNEL_OFFSETS
            wy, wx = cubic(ty), cubic(tx)
            kernel = np.stack((np.outer(wy, wx), np.outer(cubic_derivative(ty), wx),
                               np.outer(wy, cubic_derivative(tx)))).astype(np.float32)
            predicted, gy, gx = (kernel.reshape(3, 25) @ neighbors).reshape(3, *self.observed.shape)
            delta = predicted - self.observed
            a, b = (delta - self.halfwidth) / NOISE_SCALE, (-delta - self.halfwidth) / NOISE_SCALE
            derivative = (expit(a) - expit(b)) / NOISE_SCALE
            return (np.sum(np.logaddexp(0., a) + np.logaddexp(0., b), axis=-1, dtype=np.float64),
                    np.column_stack(((derivative * gy).sum(axis=1), (derivative * gx).sum(axis=1))))

        return objective

    def fit(self, weights, robust=True):
        if len(self.grid) < 4:
            return invalid('too_few_textured_patches'), None
        delta = self.losses - self.floor[:, None, None]
        surface = robust_loss(delta, PATCH_LOSS_SCALE)[0] if robust else delta
        pooled = np.einsum('p,pij->ij', weights, surface)
        best = np.array(np.unravel_index(pooled[SEARCH, SEARCH].argmin(), (2 * SEARCH_HR + 1,) * 2))
        best = best.astype(np.float64) - SEARCH_HR
        local = self.local_loss(best)

        def objective(point):
            loss, gradient = local(point)
            delta = loss - self.floor
            if robust:
                delta, factor = robust_loss(delta, PATCH_LOSS_SCALE)
                gradient = gradient * factor[:, None]
            return float(weights @ delta), weights @ gradient

        bounds = np.column_stack((np.maximum(-SEARCH_HR, best - 1), np.minimum(SEARCH_HR, best + 1)))
        result = minimize(objective, best, jac=True, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': 20, 'ftol': 1e-9, 'gtol': 1e-5})
        point = result.x
        unit = np.eye(2) * .01
        hessian = np.column_stack([(objective(point + v)[1] - objective(point - v)[1]) / .02
                                   for v in unit])
        curvature = np.linalg.eigvalsh((hessian + hessian.T) * .5)
        fit = dict(action=np.round(-point[::-1], 6).tolist(), valid=True, angle_deg=0.,
                   quality=int(np.sum((local(point)[0] - self.floor < PATCH_LOSS_SCALE) & (weights > 0))),
                   fit_status='converged', curvature=curvature.tolist(),
                   improvement_at_zero=float(pooled[EXTENT, EXTENT] - result.fun))
        if curvature[0] < MIN_CURVATURE or fit['quality'] < 4:
            return dict(fit, **invalid('ambiguous_shared_peak')), point
        return fit, point


def invalid(reason):
    return dict(action=[0., 0.], valid=False, angle_deg=0., quality=0, fit_status=reason)


JPEG_ARMS = ('jpeg_perimeter', 'dct_point_perimeter')


def perimeter_fits(anchor, reference, *, quality, quantization, quantized):
    bins = PatchLoss(anchor, reference, quality=quality, quantization=quantization, quantized=quantized)
    keep = bins.depth == 0
    count = int(keep.sum())
    if count < 4:
        return {arm: dict(invalid('too_few_weighted_patches'), weighted_patches=count)
                for arm in JPEG_ARMS}

    # Hold the projected coefficients, observed centers and patch selection fixed.
    point = copy(bins)
    point.halfwidth = np.zeros_like(bins.halfwidth)
    point.losses = bin_loss(point.grid - point.observed[:, None, None, :], point.halfwidth).sum(axis=-1)
    point.floor, point.peaks, point.curvature = peak_statistics(point.losses)
    weights = keep.astype(np.float64) / count
    fits = {}
    for arm, loss in zip(JPEG_ARMS, (bins, point), strict=True):
        fit, _ = loss.fit(weights, robust=True)
        fits[arm] = dict(fit, weighted_patches=count)
    return fits
