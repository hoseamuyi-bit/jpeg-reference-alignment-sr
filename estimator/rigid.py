"""Robust rigid Lucas–Kanade baseline from the frozen comparison."""
from collections import Counter

import cv2
import numpy as np

from .projection import SCALE

LK_GUARD = 12
TRACK_LIMIT = 96
GRID_SIZE = 4
CELL_WIDTH = (128 - 2 * LK_GUARD) // GRID_SIZE
QUOTA = TRACK_LIMIT // GRID_SIZE ** 2
CORNER_MASK = np.zeros((128, 128), dtype=np.uint8)
CORNER_MASK[LK_GUARD:-LK_GUARD, LK_GUARD:-LK_GUARD] = 255
GAUSS = dict(winSize=(9, 9), maxLevel=1,
             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
CENTER_LR = (np.asarray((255.5, 255.5)) + .5) / SCALE - .5
RADIUS_LR = 2
INLIER_RADIUS_LR = .25
HUBER_LR = INLIER_RADIUS_LR
MIN_TRACKS = 8
MAX_ITERATIONS = 128
FIT_TOL_LR = 1e-8


def linf(vector):
    return float(np.max(np.abs(vector)))


def gray8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def to_action(vector):
    rounded = np.rint(4 * np.asarray(vector)) / 4
    return rounded.tolist() if linf(rounded) > .25 else [0., 0.]


def estimate(displacement, quality=None, available=True):
    vector = np.asarray(displacement, dtype=float)
    valid = bool(available and np.isfinite(vector).all() and linf(vector) <= RADIUS_LR)
    return dict(valid=valid, action=to_action(-4 * vector) if valid else [0., 0.],
                displacement_lr=vector.tolist() if np.isfinite(vector).all() else None,
                quality=quality if quality is None or np.isfinite(quality) else None)


def grid_points(fixed):
    """Resample one strength-ranked corner pool with six slots per grid cell."""
    points = cv2.goodFeaturesToTrack(fixed, 0, .01, 6, mask=CORNER_MASK, blockSize=5)
    if points is None:
        points = np.empty((0, 1, 2), dtype=np.float32)
    xy = ((points[:, 0, :] - LK_GUARD) // CELL_WIDTH).astype(int)
    cells = (GRID_SIZE * xy[:, 1] + xy[:, 0]).tolist()
    quota_fill = Counter()
    quota_picks, remainder = [], []
    for index, cell in enumerate(cells):
        if quota_fill[cell] < QUOTA:
            quota_picks.append(index)
            quota_fill[cell] += 1
        else:
            remainder.append(index)
    grid_indices = sorted(quota_picks + remainder[:TRACK_LIMIT - len(quota_picks)])
    return points[grid_indices]


def accepted_tracks(fixed, moving, points, minimum):
    """Return anchor coordinates and the original float32 forward displacements."""
    if points is None or len(points) < minimum:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    forward, matched, _ = cv2.calcOpticalFlowPyrLK(fixed, moving, points, None, **GAUSS)
    reverse, returned, _ = cv2.calcOpticalFlowPyrLK(moving, fixed, forward, None, **GAUSS)
    displacement = (forward - points)[:, 0, :]
    fb_error = np.linalg.norm((reverse - points)[:, 0, :], axis=1)
    good = ((matched[:, 0] > 0) & (returned[:, 0] > 0) & (fb_error <= .5)
            & (np.max(np.abs(displacement), axis=1) <= RADIUS_LR))
    return points[good, 0, :], displacement[good]


def weighted_fit(x, y, weights, rigid):
    x_bar = np.average(x, axis=0, weights=weights)
    y_bar = np.average(y, axis=0, weights=weights)
    angle = 0.
    if rigid:
        u, v = x - x_bar, y - y_bar
        dot = np.sum(weights * (u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]))
        cross = np.sum(weights * (u[:, 1] * v[:, 0] - u[:, 0] * v[:, 1]))
        if np.hypot(dot, cross) <= 1e-12 * weights.sum():
            return None
        angle = float(np.arctan2(cross, dot))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])  # Row-vector form of the OpenCV rotation.
    translation = y_bar - x_bar @ rotation
    return angle, translation, x @ rotation + translation


def robust_fit(points, displacement, model):
    """Minimize isotropic Huber loss by iteratively reweighted least squares."""
    n = len(points)
    reason = 'too_few_tracks'
    angle = translation = loss = None
    iterations = inliers = 0
    if n >= MIN_TRACKS:
        x = np.asarray(points, dtype=np.float64) - CENTER_LR
        y = x + displacement
        previous = None
        weights = np.ones(n)
        reason = 'iteration_limit'
        for iterations in range(1, MAX_ITERATIONS + 1):
            fitted = weighted_fit(x, y, weights, rigid=model == 'rigid')
            if fitted is None:
                reason = 'degenerate_rotation'
                break
            angle, translation, predicted = fitted
            errors = np.linalg.norm(predicted - y, axis=1)
            inliers = int((errors <= INLIER_RADIUS_LR).sum())
            core = np.minimum(errors, HUBER_LR)
            loss = float(np.mean(.5 * core ** 2 + HUBER_LR * (errors - core)))
            if previous is not None and np.max(np.abs(predicted - previous)) <= FIT_TOL_LR:
                reason = 'converged' if inliers >= MIN_TRACKS else 'too_few_inliers'
                break
            previous = predicted
            weights = HUBER_LR / np.maximum(errors, HUBER_LR)

    available = reason == 'converged'
    fit = estimate([0., 0.] if translation is None else translation, inliers, available=available)
    if available and not fit['valid']:
        reason = 'center_shift_out_of_range'
    if translation is None:
        fit['displacement_lr'] = None
    return dict(fit, track_count=n, angle_deg=None if angle is None else float(np.rad2deg(angle)),
                iterations=iterations, mean_huber_loss_lr2=loss, fit_status=reason)


def fit_rigid(anchor, projected):
    fixed, moving = gray8(anchor), gray8(projected)
    source, displacement = accepted_tracks(fixed, moving, grid_points(fixed), MIN_TRACKS)
    return robust_fit(source, displacement, "rigid")
